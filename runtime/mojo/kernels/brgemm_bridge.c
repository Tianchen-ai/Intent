#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#ifdef __F16C__
#include <immintrin.h>
#endif
#include "oneapi/dnnl/dnnl_ukernel.h"

#ifndef DNNL_EXPERIMENTAL_UKERNEL
#error "oneDNN ukernel support (DNNL_EXPERIMENTAL_UKERNEL) is required"
#endif

// oneDNN's BF16 BRGeMM B operand stores pairs of reduction elements
// together, with columns contiguous between pairs. Source and destination
// are disjoint, and stride is measured in BF16 elements.
int32_t intent_pack_bf16_rows_bounded(const uint16_t *restrict src,
                                      uint16_t *restrict dst, int64_t rows,
                                      int64_t cols, int64_t stride,
                                      uint16_t limit) {
  int nonfinite = 0;
  for (int64_t p = 0; p < rows / 2; ++p) {
    const uint16_t *first = src + 2 * p * stride;
    const uint16_t *second = first + stride;
    for (int64_t j = 0; j < cols; ++j) {
      dst[2 * j] = first[j];
      dst[2 * j + 1] = second[j];
      nonfinite |=
          ((first[j] & 0x7fffu) >= limit) | ((second[j] & 0x7fffu) >= limit);
    }
    dst += 2 * cols;
  }
  if (rows % 2) {
    const uint16_t *last = src + (rows - 1) * stride;
    for (int64_t j = 0; j < cols; ++j) {
      dst[2 * j] = last[j];
      dst[2 * j + 1] = 0;
      nonfinite |= (last[j] & 0x7fffu) >= limit;
    }
  }
  return nonfinite;
}

int32_t intent_pack_bf16_rows(const uint16_t *restrict src,
                              uint16_t *restrict dst, int64_t rows,
                              int64_t cols, int64_t stride) {
  return intent_pack_bf16_rows_bounded(src, dst, rows, cols, stride, 0x7f80u);
}

// Transpose BF16 payloads without converting or rounding. Blocking by columns
// keeps a small number of destination lines live even for page-sized pitches.
void intent_transpose_bf16(const uint16_t *restrict src, uint16_t *restrict dst,
                           int64_t rows, int64_t cols, int64_t src_stride,
                           int64_t dst_stride) {
  int64_t j = 0;
#ifdef __SSE2__
  for (; j + 8 <= cols; j += 8) {
    int64_t i = 0;
    for (; i + 8 <= rows; i += 8) {
      __m128i pairs[8], quads[8];
      for (int p = 0; p < 4; ++p) {
        const uint16_t *row = src + (i + 2 * p) * src_stride + j;
        __m128i a = _mm_loadu_si128((const __m128i *)row);
        __m128i b = _mm_loadu_si128((const __m128i *)(row + src_stride));
        pairs[2*p] = _mm_unpacklo_epi16(a, b);
        pairs[2*p+1] = _mm_unpackhi_epi16(a, b);
      }
      for (int g = 0; g < 2; ++g) {
        for (int h = 0; h < 2; ++h) {
          __m128i a = pairs[4*g+h], b = pairs[4*g+2+h];
          quads[4*g+2*h] = _mm_unpacklo_epi32(a, b);
          quads[4*g+2*h+1] = _mm_unpackhi_epi32(a, b);
        }
      }
      for (int p = 0; p < 4; ++p) {
        uint16_t *row = dst + (j + 2*p) * dst_stride + i;
        _mm_storeu_si128((__m128i *)row, _mm_unpacklo_epi64(quads[p], quads[p+4]));
        _mm_storeu_si128((__m128i *)(row + dst_stride),
                         _mm_unpackhi_epi64(quads[p], quads[p+4]));
      }
    }
    for (; i < rows; ++i)
      for (int p = 0; p < 8; ++p)
        dst[(j+p)*dst_stride+i] = src[i*src_stride+j+p];
  }
#endif
  for (; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      dst[j*dst_stride+i] = src[i*src_stride+j];
}

typedef struct IntentBrgemmKey {
  int64_t M, N, K, lda, ldb, ldc;
  int32_t a_dt, b_dt, c_dt, add_c;
} IntentBrgemmKey;

typedef struct IntentBrgemmEntry {
  IntentBrgemmKey key;
  dnnl_brgemm_t brg, accumulate;
  int64_t block_rows;
  size_t scratch_bytes;
  struct IntentBrgemmEntry *next;
} IntentBrgemmEntry;

#define INTENT_BRGEMM_BUCKETS 256
static IntentBrgemmEntry *g_buckets[INTENT_BRGEMM_BUCKETS];
static pthread_rwlock_t g_lock = PTHREAD_RWLOCK_INITIALIZER;
static uint64_t g_epoch = 1;

static dnnl_data_type_t map_dtype(int32_t code) {
  switch (code) {
  case 0:
    return dnnl_f32;
  case 1:
    return dnnl_bf16;
  case 2:
    return dnnl_f16;
  case 3:
    return dnnl_s8;
  case 4:
    return dnnl_u8;
  case 5:
    return dnnl_s32;
  default:
    return dnnl_data_type_undef;
  }
}

static uint64_t hash_key(const IntentBrgemmKey *k) {
  uint64_t h = 1469598103934665603ULL;
  const uint64_t *words = (const uint64_t *)k;
  for (size_t i = 0; i < 6; ++i)
    h = (h ^ words[i]) * 1099511628211ULL;
  h = (h ^ (uint64_t)(uint32_t)k->a_dt) * 1099511628211ULL;
  h = (h ^ (uint64_t)(uint32_t)k->b_dt) * 1099511628211ULL;
  h = (h ^ (uint64_t)(uint32_t)k->c_dt) * 1099511628211ULL;
  h = (h ^ (uint64_t)(uint32_t)k->add_c) * 1099511628211ULL;
  return h;
}

static int same_key(const IntentBrgemmKey *a, const IntentBrgemmKey *b) {
  return a->M == b->M && a->N == b->N && a->K == b->K && a->lda == b->lda &&
         a->ldb == b->ldb && a->ldc == b->ldc && a->a_dt == b->a_dt &&
         a->b_dt == b->b_dt && a->c_dt == b->c_dt && a->add_c == b->add_c;
}

static void transpose_f32(const float *restrict src, float *restrict dst,
                          int64_t rows, int64_t cols, int64_t lds, int64_t ldd) {
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      dst[j * ldd + i] = src[i * lds + j];
}

// Keep adjacent F32 microtiles in the private cache while the engine
// advances through K. Both kernels write into the same row-major tile.
enum { f32_columns = 32, f32_depth = 512 };

static dnnl_brgemm_t build_brgemm(const IntentBrgemmKey *key, int accumulate,
                                   size_t *scratch) {
  dnnl_brgemm_t brg = NULL;
  size_t bytes;
  if (dnnl_brgemm_create(&brg, key->M, key->N, key->K, 1, key->lda, key->ldb,
                         key->ldc, map_dtype(key->a_dt), map_dtype(key->b_dt),
                         map_dtype(key->c_dt)) != dnnl_success ||
      (accumulate && dnnl_brgemm_set_add_C(brg, 1) != dnnl_success) ||
      dnnl_brgemm_finalize(brg) != dnnl_success ||
      dnnl_brgemm_generate(brg) != dnnl_success ||
      dnnl_brgemm_get_scratchpad_size(brg, &bytes) != dnnl_success ||
      bytes > (size_t)INT64_MAX - 64u) {
    if (brg)
      dnnl_brgemm_destroy(brg);
    return NULL;
  }
  if (bytes > *scratch)
    *scratch = (bytes + 63u) & ~(size_t)63u;
  return brg;
}

const void *intent_brgemm_get_ex(int64_t M, int64_t N, int64_t K, int64_t lda,
                                 int64_t ldb, int64_t ldc, int32_t a_dt,
                                 int32_t b_dt, int32_t c_dt, int32_t add_c) {
  static __thread const IntentBrgemmEntry *tls_cache[8];
  static __thread unsigned tls_slot;
  static __thread uint64_t tls_epoch;
  if (M <= 0 || N <= 0 || K <= 0)
    return NULL;
  add_c = add_c ? 1 : 0;
  IntentBrgemmKey key = {M, N, K, lda, ldb, ldc, a_dt, b_dt, c_dt, add_c};
  uint64_t cur_epoch = __atomic_load_n(&g_epoch, __ATOMIC_ACQUIRE);
  if (tls_epoch != cur_epoch) {
    for (unsigned i = 0; i < 8; ++i)
      tls_cache[i] = NULL;
    tls_epoch = cur_epoch;
  } else {
    for (unsigned i = 0; i < 8; ++i) {
      const IntentBrgemmEntry *ce = tls_cache[i];
      if (ce && same_key(&ce->key, &key))
        return ce;
    }
  }
  size_t idx = (size_t)(hash_key(&key) & (INTENT_BRGEMM_BUCKETS - 1));
  pthread_rwlock_rdlock(&g_lock);
  cur_epoch = g_epoch;
  for (IntentBrgemmEntry *e = g_buckets[idx]; e; e = e->next) {
    if (same_key(&e->key, &key)) {
      pthread_rwlock_unlock(&g_lock);
      tls_epoch = cur_epoch;
      tls_cache[tls_slot++ & 7u] = e;
      return e;
    }
  }
  pthread_rwlock_unlock(&g_lock);

  pthread_rwlock_wrlock(&g_lock);
  cur_epoch = g_epoch;
  for (IntentBrgemmEntry *e = g_buckets[idx]; e; e = e->next) {
    if (same_key(&e->key, &key)) {
      pthread_rwlock_unlock(&g_lock);
      tls_epoch = cur_epoch;
      tls_cache[tls_slot++ & 7u] = e;
      return e;
    }
  }
  IntentBrgemmEntry *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_rwlock_unlock(&g_lock);
    return NULL;
  }
  entry->key = key;
  entry->scratch_bytes = 64;
  // Consecutive B panels have layout [N / ldb, K, ldb]. Each
  // oneDNN kernel sees exactly one panel with its native row pitch.
  int blocked = a_dt == 0 && b_dt == 0 && c_dt == 0 && !add_c &&
                ldb == f32_columns && N % f32_columns == 0 &&
                K > f32_depth && K % f32_depth == 0;
  if (blocked) {
    entry->block_rows = M % 14 == 0 ? 14 : M;
    key.M = entry->block_rows;
    key.N = f32_columns;
    key.K = f32_depth;
  }
  entry->brg = build_brgemm(&key, add_c, &entry->scratch_bytes);
  if (blocked && entry->brg)
    entry->accumulate = build_brgemm(&key, 1, &entry->scratch_bytes);
  if (!entry->brg || (blocked && !entry->accumulate)) {
    if (entry->brg)
      dnnl_brgemm_destroy(entry->brg);
    free(entry);
    pthread_rwlock_unlock(&g_lock);
    return NULL;
  }
  entry->next = g_buckets[idx];
  g_buckets[idx] = entry;
  pthread_rwlock_unlock(&g_lock);
  tls_epoch = cur_epoch;
  tls_cache[tls_slot++ & 7u] = entry;
  return entry;
}

const void *intent_brgemm_get(int64_t M, int64_t N, int64_t K, int64_t lda,
                              int64_t ldb, int64_t ldc, int32_t a_dt,
                              int32_t b_dt, int32_t c_dt) {
  return intent_brgemm_get_ex(M, N, K, lda, ldb, ldc, a_dt, b_dt, c_dt, 0);
}

void intent_brgemm_cache_clear(void) {
  pthread_rwlock_wrlock(&g_lock);
  __atomic_add_fetch(&g_epoch, 1, __ATOMIC_RELEASE);
  for (size_t i = 0; i < INTENT_BRGEMM_BUCKETS; ++i) {
    IntentBrgemmEntry *e = g_buckets[i];
    g_buckets[i] = NULL;
    while (e) {
      IntentBrgemmEntry *next = e->next;
      if (e->brg)
        dnnl_brgemm_destroy(e->brg);
      if (e->accumulate)
        dnnl_brgemm_destroy(e->accumulate);
      free(e);
      e = next;
    }
  }
  pthread_rwlock_unlock(&g_lock);
}

static void __attribute__((destructor)) intent_brgemm_fini(void) {
  intent_brgemm_cache_clear();
}

int64_t intent_brgemm_scratch_bytes(const void *handle) {
  if (!handle)
    return -1;
  return (int64_t)((const IntentBrgemmEntry *)handle)->scratch_bytes;
}

int32_t intent_brgemm_thread_enter(const void *handle) {
  if (!handle)
    return 3;
  return dnnl_brgemm_set_hw_context(((const IntentBrgemmEntry *)handle)->brg) ==
                 dnnl_success
             ? 0
             : 3;
}

void intent_brgemm_thread_leave(void) { dnnl_brgemm_release_hw_context(); }

int32_t intent_brgemm_tile(const void *handle, const void *A, const void *B,
                           void *C, void *scratch) {
  if (!handle || !A || !B || !C || !scratch)
    return 4;
  const dnnl_dim_t offs[2] = {0, 0};
  const IntentBrgemmEntry *entry = handle;
  if (!entry->accumulate)
    return dnnl_brgemm_execute(entry->brg, A, B, offs, C, scratch) == dnnl_success
               ? 0 : 4;
  const IntentBrgemmKey *key = &entry->key;
  for (int64_t k = 0; k < key->K; k += f32_depth)
    for (int64_t j = 0; j < key->N; j += f32_columns)
      for (int64_t i = 0; i < key->M; i += entry->block_rows)
        if (dnnl_brgemm_execute(k ? entry->accumulate : entry->brg,
                                (const float *)A + i * key->lda + k,
                                (const float *)B + k * key->ldb + j * key->K, offs,
                                (float *)C + i * key->ldc + j, scratch) != dnnl_success)
          return 4;
  return 0;
}

static float widen_f16(uint16_t h) {
#ifdef __F16C__
  return _cvtsh_ss(h);
#else
  int exp = (h >> 10) & 31, frac = h & 1023;
  float value = exp == 31
                    ? (frac ? NAN : INFINITY)
                    : ldexpf(exp ? frac + 1024 : frac, exp ? exp - 25 : -24);
  return h >> 15 ? -value : value;
#endif
}

// Narrow score panels transpose raw 16-bit words; weighted updates use the
// source row layout and add to the live F32 accumulator. All callers supply
// disjoint compiler-owned scratch and the worker's configured BRGEMM handle.
int32_t intent_fold_brgemm(const void *primary, void *scratch,
                           const uint16_t *a, const uint16_t *b, float *c,
                           int64_t m, int64_t n, int64_t k, int64_t lda,
                           int64_t ldb, int32_t add_c) {
  int dtype = ((const IntentBrgemmEntry *)primary)->key.a_dt;
  const IntentBrgemmEntry *base = primary;
  if (!add_c && m == 0)
    return 0;
  if (m <= 0 || (!add_c && m > base->key.M))
    return 1;
  // A packed F16 ukernel consumes pairs. The physical strides of both
  // inputs still include the real final element of an odd-depth score.
  if (!add_c && dtype == 2 && (k & 1) && k > 1) {
    const void *pairs =
        intent_brgemm_get(m, n, k - 1, lda, n, n, dtype, dtype, 0);
    if (!pairs)
      return 1;
    void *own = NULL;
    int64_t bytes = intent_brgemm_scratch_bytes(pairs);
    if (bytes > intent_brgemm_scratch_bytes(primary) &&
        posix_memalign(&own, 64, bytes))
      return 2;
    int32_t rc = intent_brgemm_thread_enter(pairs);
    if (!rc)
      rc = intent_fold_brgemm(pairs, own ? own : scratch, a, b, c, m, n, k - 1,
                              lda, ldb, 0);
    free(own);
    rc |= intent_brgemm_thread_enter(primary);
    if (rc)
      return rc;
    for (int64_t i = 0; i < m; ++i) {
      float x = widen_f16(a[i * lda + k - 1]);
      for (int64_t j = 0; j < n; ++j) {
        c[i * n + j] += x * widen_f16(b[j * ldb + k - 1]);
      }
    }
    return 0;
  }
  if (!add_c && m != base->key.M) {
    const void *sub = intent_brgemm_get(m, n, k, lda, n, n, dtype, dtype, 0);
    if (!sub)
      return 1;
    void *own = NULL;
    int64_t bytes = intent_brgemm_scratch_bytes(sub);
    if (bytes > intent_brgemm_scratch_bytes(primary) && posix_memalign(&own, 64, bytes))
      return 2;
    int32_t status = intent_brgemm_thread_enter(sub);
    if (!status)
      status = intent_fold_brgemm(sub, own ? own : scratch, a, b, c, m, n, k, lda, ldb, 0);
    free(own);
    return status | intent_brgemm_thread_enter(primary);
  }
  dnnl_pack_type_t layout;
  if (dnnl_brgemm_get_B_pack_type(&layout, map_dtype(dtype),
                                  map_dtype(dtype)) != dnnl_success)
    return 1;
  if (layout != dnnl_pack_type_no_trans && layout != dnnl_pack_type_pack32)
    return 1;
  if (dtype == 0 && !add_c) {
    if (layout != dnnl_pack_type_no_trans)
      return 1;
    float packed[k * n] __attribute__((aligned(64)));
    transpose_f32((const float *)b, packed, n, k, ldb, n);
    return intent_brgemm_tile(primary, a, packed, c, scratch);
  }
  uint16_t packed[(!add_c || layout == dnnl_pack_type_pack32) ? k * n : 1]
      __attribute__((aligned(64)));
  if (layout == dnnl_pack_type_pack32) {
    if (k % 2)
      return 1;
    if (add_c)
      intent_pack_bf16_rows(b, packed, k, n, ldb);
    else {
      for (int64_t t = 0; t < k; t += 2)
        for (int64_t j = 0; j < n; ++j)
          memcpy(packed + t * n + 2 * j, b + j * ldb + t, 2 * sizeof(uint16_t));
    }
    b = packed;
  } else if (!add_c) {
    intent_transpose_bf16(b, packed, n, k, ldb, n);
    b = packed;
  }
  if (!add_c)
    return intent_brgemm_tile(primary, a, b, c, scratch);
  const void *plan =
      intent_brgemm_get_ex(m, n, k, lda, n, n, dtype, dtype, 0, 1);
  if (!plan)
    return 1;
  int64_t bytes = intent_brgemm_scratch_bytes(plan);
  void *own = NULL;
  if (bytes > intent_brgemm_scratch_bytes(primary)) {
    own = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
    if (!own)
      return 2;
  }
  int rc = intent_brgemm_thread_enter(plan);
  if (!rc)
    rc = intent_brgemm_tile(plan, a, b, c, own ? own : scratch);
  free(own);
  int restore = intent_brgemm_thread_enter(primary);
  return rc ? rc : restore;
}

static float widen_bf16_ftz(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  if (!(bits & 0x7f800000u))
    bits &= 0x80000000u;
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

// Multiply an M x K BF16 view by a pair-interleaved B panel, then restore
// the caller's BRGeMM context before returning to its next contraction.
int32_t intent_brgemm_bf16_prefix(const uint16_t *a, const uint16_t *b,
                                 float *c, int64_t m, int64_t n, int64_t k,
                                 int64_t lda, int64_t ldc, const void *restore,
                                 void *caller_scratch) {
  if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0 || lda < k || ldc < n)
    return 4;
  const int64_t pairs = k & ~(int64_t)1;
  if (pairs) {
    const void *handle = intent_brgemm_get(m, n, pairs, lda, n, ldc, 1, 1, 0);
    if (!handle)
      return 1;
    void *scratch = caller_scratch, *owned = NULL;
    int64_t size = intent_brgemm_scratch_bytes(handle);
    if (!scratch || size > intent_brgemm_scratch_bytes(restore)) {
      if (posix_memalign(&owned, 64, (size_t)size) != 0)
        return 2;
      scratch = owned;
    }
    int32_t status = intent_brgemm_thread_enter(handle);
    if (!status)
      status = intent_brgemm_tile(handle, a, b, c, scratch);
    if (restore)
      status |= intent_brgemm_thread_enter(restore);
    else
      intent_brgemm_thread_leave();
    free(owned);
    if (status)
      return status;
  }

  // oneDNN's BF16 B layout reduces pairs. Consume a real odd final term
  // without speculatively reading masked or out-of-domain input values.
  if (pairs < k) {
    const uint16_t *last = b + pairs * n;
    for (int64_t i = 0; i < m; ++i) {
      float lhs = widen_bf16_ftz(a[i * lda + pairs]);
      for (int64_t j = 0; j < n; ++j) {
        float acc = pairs ? c[i * ldc + j] : 0.0f;
        c[i * ldc + j] = acc + lhs * widen_bf16_ftz(last[2 * j]);
      }
    }
  }
  return 0;
}

// Weights arrive in token order, as produced by the SIMD replay loop.
// Convert their layout without changing precision. F16 B may be either
// ordinary rows or VNNI pairs, depending on the ukernel on this host.
int32_t intent_brgemm_value_panel(const void *weights, const void *values,
                                  float *out, int64_t m, int64_t n, int64_t k,
                                  int64_t capacity, int64_t ldc,
                                  const void *restore, void *scratch) {
  if (!weights || !values || !out || !restore || k <= 0 || k > capacity ||
      m <= 0 || n <= 0 || ldc < n)
    return 4;
  int dtype = ((const IntentBrgemmEntry *)restore)->key.a_dt;
  dnnl_pack_type_t layout;
  if ((dtype != 0 && dtype != 2) ||
      dnnl_brgemm_get_B_pack_type(&layout, map_dtype(dtype), map_dtype(dtype)) != dnnl_success ||
      (layout != dnnl_pack_type_no_trans && !(dtype == 2 && layout == dnnl_pack_type_pack32)))
    return 1;
  int pack = layout == dnnl_pack_type_pack32;
  int64_t depth = k + (pack && (k & 1));
  const void *plan = intent_brgemm_get(m, n, depth, depth, n, ldc, dtype, dtype, 0);
  if (!plan)
    return 1;
  int64_t bytes = intent_brgemm_scratch_bytes(plan);
  void *own = NULL, *lhs = NULL, *rhs = NULL;
  size_t elem = dtype == 2 ? sizeof(uint16_t) : sizeof(float);
  int32_t status = 2;
  if (posix_memalign(&lhs, 64, elem * m * depth) ||
      (pack && posix_memalign(&rhs, 64, elem * depth * n)) ||
      (bytes > intent_brgemm_scratch_bytes(restore) && posix_memalign(&own, 64, bytes)))
    goto done;
  if (dtype == 0)
    transpose_f32(weights, lhs, k, m, m, depth);
  else {
    intent_transpose_bf16(weights, lhs, k, m, m, depth);
    if (depth != k)
      for (int64_t i = 0; i < m; ++i)
        ((uint16_t *)lhs)[i * depth + k] = 0;
    if (pack)
      intent_pack_bf16_rows(values, rhs, k, n, n);
  }
  status = intent_brgemm_thread_enter(plan);
  if (!status)
    status = intent_brgemm_tile(plan, lhs, pack ? rhs : values, out, own ? own : scratch);
  status |= intent_brgemm_thread_enter(restore);
done:
  free(own);
  free(rhs);
  free(lhs);
  return status;
}
