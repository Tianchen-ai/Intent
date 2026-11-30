// Host worksharing for a formed multi-output tile plan. P supplies the typed
// score expressions, contractions and final casts from the two members.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
using half = _Float16;
#if defined(__AVX512F__) && defined(FOLD_SLEEF)
using v16f = float __attribute__((vector_size(64)));
extern "C" v16f Sleef_exp2f16_u10avx512f(v16f);
#endif
static void exp2_row(float *row, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(FOLD_SLEEF)
  for (; i + 16 <= n; i += 16) {
    v16f x;
    std::memcpy(&x, row + i, sizeof(x));
    x = Sleef_exp2f16_u10avx512f(x);
    std::memcpy(row + i, &x, sizeof(x));
  }
#endif
  for (; i < n; ++i)
    row[i] = std::exp2(row[i]);
}
extern "C" int MKL_Set_Num_Threads_Local(int);
extern "C" int omp_get_thread_num();
extern "C" void cblas_gemm_f16f16f32(int, int, int, int, int, int, float,
                                     const half *, int, const half *, int,
                                     float, float *, int);

static float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static void gemm(bool ta, bool tb, int m, int n, int k, const half *a, int lda,
                 const half *b, int ldb, float *c, int ldc, bool add) {
  cblas_gemm_f16f16f32(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1.f, a,
                       lda, b, ldb, add ? 1.f : 0.f, c, ldc);
}

// Masked terms cannot be converted to 0 * NaN or 0 * infinity.
template <bool transposed>
static void update(int q, int k, int m, int n, int d, bool diagonal,
                   const half *w, const half *b, float *c) {
  const int rows = transposed ? n : m, steps = transposed ? m : n;
  if (diagonal) {
    unsigned exceptional = 0;
#pragma omp simd reduction(| : exceptional)
    for (int j = 0; j < steps * d; ++j) {
      uint16_t u;
      std::memcpy(&u, b + j, 2);
      exceptional |= (u & 0x7c00) == 0x7c00;
    }
    if (exceptional) {
      for (int i = 0; i < rows; ++i)
        for (int j = 0; j < steps; ++j) {
          if (transposed ? k + i > q + j : k + j > q + i)
            continue;
          float x = transposed ? w[j * n + i] : w[i * n + j];
#pragma omp simd
          for (int t = 0; t < d; ++t)
            c[i * d + t] += x * float(b[j * d + t]);
        }
      return;
    }
  }
  gemm(transposed, false, rows, d, steps, w, n, b, d, c, d, true);
}

template <class P> static int run_fold(const P &p) {
  constexpr int R = P::outputs;
  // A split key domain owns disjoint column gradients. For row gradients it
  // either retains one FP32 plane per partition or commits each tile
  // atomically.
  constexpr bool split = P::parts > 1;
  struct Scratch {
    std::unique_ptr<float[]> accum[R], scores;
    std::unique_ptr<half[]> weights;
  };
  std::vector<Scratch> scratch(P::workers);
  for (auto &s : scratch) {
    s.scores.reset(new float[size_t(P::m) * P::n * P::dots]);
    s.weights.reset(new half[size_t(P::m) * P::n * P::weights]);
    for (int u = 0; u < R; ++u)
      if (!split || (P::atomic && P::rows[u]))
        s.accum[u].reset(
            new float[size_t(split ? P::m : P::extent[u]) * P::depth]);
  }
  std::vector<float> shared[R];
  if constexpr (split)
    for (int u = 0; u < R; ++u)
      shared[u].resize(size_t(P::planes) * P::extent[u] * P::depth *
                       (P::rows[u] && !P::atomic ? P::parts : 1));
#pragma omp parallel num_threads(P::workers)
  {
    int previous = MKL_Set_Num_Threads_Local(1);
    auto &s = scratch[omp_get_thread_num()];
#pragma omp for schedule(static)
    for (int job = 0; job < P::planes * P::parts; ++job) {
      int h = job / P::parts, part = job % P::parts;
      float *planes[R];
      for (int u = 0; u < R; ++u) {
        size_t plane = size_t(P::extent[u]) * P::depth;
        if constexpr (!split) {
          planes[u] = s.accum[u].get();
          std::fill_n(planes[u], plane, 0.f);
        } else {
          size_t slot = P::rows[u] && !P::atomic ? job : h;
          planes[u] = shared[u].data() + slot * plane;
        }
      }
      auto tile = [&](int q, int k) {
        int m = std::min(P::m, P::qsize - q), n = std::min(P::n, P::ksize - k);
        if (P::causal && k >= q + m)
          return;
        float *dst[R];
        for (int u = 0; u < R; ++u) {
          dst[u] = planes[u] + size_t(P::rows[u] ? q : k) * P::depth;
          if constexpr (split && P::atomic)
            if (P::rows[u]) {
              dst[u] = s.accum[u].get();
              std::fill_n(dst[u], m * P::depth, 0.f);
            }
        }
        p.tile(h, q, k, m, n, s.scores.get(), s.weights.get(), dst);
        if constexpr (split && P::atomic)
          for (int u = 0; u < R; ++u)
            if (P::rows[u])
              for (int i = 0; i < m * P::depth; ++i) {
#pragma omp atomic update
                planes[u][size_t(q) * P::depth + i] += dst[u][i];
              }
      };
      if constexpr (P::qouter) {
        for (int q = 0; q < P::qsize; q += P::m)
          for (int k = 0;
               k < (P::causal ? std::min(P::ksize, q + P::m) : P::ksize);
               k += P::n)
            tile(q, k);
      } else {
        for (int k = part * P::n; k < P::ksize; k += P::parts * P::n)
          for (int q = P::causal ? (k / P::m) * P::m : 0; q < P::qsize;
               q += P::m)
            tile(q, k);
      }
      if constexpr (!split)
        p.finish(h, planes);
    }
    if constexpr (split) {
#pragma omp for
      for (int h = 0; h < P::planes; ++h) {
        float *dst[R];
        for (int u = 0; u < R; ++u) {
          size_t count = size_t(P::extent[u]) * P::depth;
          bool partial = P::rows[u] && !P::atomic;
          dst[u] =
              shared[u].data() + size_t(h) * (partial ? P::parts : 1) * count;
          if (partial)
            for (int j = 1; j < P::parts; ++j)
              for (size_t i = 0; i < count; ++i)
                dst[u][i] += dst[u][j * count + i];
        }
        p.finish(h, dst);
      }
    }
    MKL_Set_Num_Threads_Local(previous);
  }
  return 0;
}
