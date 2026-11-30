"""CPU external GEMM implementation of a selected sibling fold schedule."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
from runtime.cpu.binding.frame import Frame, NativeBinding
from runtime.cpu.cache.files import build_directory


@lru_cache(maxsize=4)
def _provider(torch_lib):
    # GCC 12 added x86 _Float16. Probe the actual predefines since system
    # defaults can still point to an older compiler.
    cxx = None
    for name in (os.environ.get("CXX"), "g++", "g++-12"):
        path = shutil.which(name) if name else None
        if not path:
            continue
        probe = subprocess.run(
            [path, "-march=native", "-dM", "-E", "-x", "c++", "-"],
            input="",
            capture_output=True,
            text=True,
        )
        if "__FLT16_MANT_DIG__" in probe.stdout and "__clang__" not in probe.stdout:
            cxx = path
            break
    if not cxx:
        return None
    for path in (torch_lib, find_library("mkl_rt")):
        if path:
            lib = ct.CDLL(path)
            if hasattr(lib, "cblas_gemm_f16f16f32") and hasattr(
                lib, "MKL_Set_Num_Threads_Local"
            ):
                return path, cxx, lib
    return None


def provider():
    torch = sys.modules.get("torch")
    path = Path(torch.__file__).parent / "lib/libtorch_cpu.so" if torch else None
    return _provider(str(path.resolve()) if path and path.is_file() else None)


def render(nodes, outputs, p, views):
    # All slot and instruction indices originate in the bound plan. These lists
    # have fixed topological order, including explicit f16 rounding points.
    dots = [i for i, e in enumerate(nodes) if e[0] == "dot"]
    weights = list(dict.fromkeys(o[3] for o in outputs))
    size = (p["q"], p["k"])
    members = []
    for i, v in enumerate(views):
        if v is None:
            members.append(f"float a{i};")
        else:
            members.append(f"{'half' if v.dtype=='f16' else 'float'}* a{i};")

    def addr(node):
        _, s, axis = node
        offset = "q" if axis == 0 else "k"
        return f"a{s}+(size_t(h)*{size[axis]}+{offset})*depth"

    calls = []
    for j, i in enumerate(dots):
        a, b = (nodes[k] for k in nodes[i][1:])
        calls.append(
            f"gemm(false,true,m,n,depth,{addr(a)},depth,{addr(b)},depth,S+{j}*m*n,n,false);"
        )
    pointwise = []
    pre_exp = []
    scratch = []
    # Evaluate each exponential on a contiguous row. The final SIMD loop
    # consumes that row for every output using this expression.
    dependencies = {}
    statements = {}
    for i, (op, *args) in enumerate(nodes):
        if op == "row":
            continue
        if op == "dot":
            value = f"S[{dots.index(i)}*m*n+i*n+j]"
        elif op == "bits":
            value = f"from_bits({args[0]}u)"
        elif op == "scalar":
            value = f"a{args[0]}"
        elif op == "load":
            s, axis = args
            value = f"a{s}[size_t(h)*{size[axis]}+{('q+i','k+j')[axis]}]"
        elif op == "exp2":
            mode, arg = args
            scratch.append(f"float e{i}[Plan::n];")
            body = [statements[k] for k in sorted(dependencies[arg] | {arg})]
            pre_exp.append(
                f"for(int j=0;j<n;++j) {{ {''.join(body)} e{i}[j]=v{arg}; }} exp2_row(e{i},n);"
            )
            value = f"e{i}[j]"
        elif op in ("truncf", "extf"):
            value = f"{'half' if op=='truncf' else 'float'}(v{args[0]})"
        else:
            symbol = {"addf": "+", "mulf": "*", "subf": "-"}[op]
            value = f"v{args[0]} {symbol} v{args[1]}"
        pointwise.append(f"const auto v{i}={value};")
        if op == "exp2" and mode.split(",")[0] in ("preserve-sign", "positive-zero"):
            pointwise[-1] = f"float v{i}={value}; if(v{i}<0x1p-126f) v{i}=0.f;"
        statements[i] = pointwise[-1]
        deps = set(args) if op in ("mulf", "addf", "subf", "truncf", "extf") else set()
        dependencies[i] = deps.union(*(dependencies[k] for k in deps))
    needed = set(weights).union(*(dependencies[k] for k in weights))
    pointwise = [statements[k] for k in sorted(needed)]
    for j, i in enumerate(weights):
        pointwise.append(f"W[{j}*m*n+i*n+j]=(!causal || q+i>=k+j)?v{i}:half(0);")
    updates = []
    stores = []
    for u, (axis, dst, row, weight, scale) in enumerate(outputs):
        w = weights.index(weight)
        updates.append(
            f"update<{str(bool(axis)).lower()}>(q,k,m,n,depth,causal && k+n>q+1,W+{w}*m*n,{addr(nodes[row])},dst[{u}]);"
        )
        factor = ""
        if scale is not None:
            kind, s = nodes[scale]
            factor = f"*a{s}" if kind == "scalar" else f"*from_bits({s}u)"
        stores.append(
            f"for(size_t i=0;i<size_t({size[axis]})*depth;++i) a{dst}[size_t(h)*{size[axis]}*depth+i]=half(dst[{u}][i]{factor});"
        )
    count = len(outputs)
    params = ", ".join(s[:-1] for s in members)
    join = "\n".join
    return f"""
#include "fold_tiles.h"
struct Plan {{
  {join(members)}
  static constexpr int planes={p['planes']}, qsize={size[0]}, ksize={size[1]}, depth={p['d']},
      m={p['m']}, n={p['n']}, parts={p['parts']}, workers={p['workers']}, outputs={count},
      dots={len(dots)}, weights={len(weights)};
  static constexpr bool causal={int(p['causal'])}, atomic={int(p['order']=='kv_atomic')},
      qouter={int(p['order']=='q_outer')};
  static constexpr int extent[]={{{','.join(str(size[o[0]]) for o in outputs)}}};
  static constexpr bool rows[]={{{','.join(str(int(o[0]==0)) for o in outputs)}}};
  void tile(int h,int q,int k,int m,int n,float* S,half* W,float** dst) const {{
    {join(calls)}
    for(int i=0;i<m;++i) {{
      {join(scratch)}
      {join(pre_exp)}
      #pragma omp simd
      for(int j=0;j<n;++j) {{ {join(pointwise)} }}
    }}
    {join(updates)}
  }}
  void finish(int h,float** dst) const {{ {join(stores)} }}
}};
extern "C" int invoke({params}) {{
  try {{ return run_fold(Plan{{{','.join('a'+str(i) for i in range(len(views)))}}}); }}
  catch(const std::bad_alloc&) {{ return 1; }}
}}
"""


class SiblingCall:
    def __init__(self, calls, slots, views, nodes, outputs, plan, lib):
        self.calls, self.plan, self.provider = calls, plan, lib
        self.source = render(nodes, outputs, plan, views)
        self.frame = Frame(
            tuple(slots),
            tuple(
                ct.c_float(x) if v is None else ct.c_void_p(v.address)
                for x, v in zip(slots, views)
            ),
            (),
        )
        self.binding = None

    def validate(self):
        for call in self.calls:
            call.artifact.validate(call.scope)

    def compile(self):
        if self.binding is not None:
            return
        path, cxx, lib = self.provider
        header = Path(__file__).resolve().parents[1] / "kernels/fold_tiles.h"
        flags = ["-DFOLD_SLEEF"] if hasattr(lib, "Sleef_exp2f16_u10avx512f") else []

        def build(out):
            src = out / "plan.cpp"
            src.write_text(self.source)
            resolved = Path(path)
            link = (
                [path, "-Wl,-rpath," + str(resolved.parent)]
                if resolved.is_absolute()
                else ["-l:" + path]
            )
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-O3",
                    "-march=native",
                    "-ffp-contract=off",
                    "-fno-math-errno",
                    "-fopenmp",
                    "-I",
                    str(header.parent),
                    *flags,
                    str(src),
                    *link,
                    "-lstdc++",
                    "-lm",
                    "-o",
                    str(out / "host.so"),
                ],
                check=True,
            )

        # Native ISA enters the code key, including when the cache is shared
        # between unlike hosts.
        isa = subprocess.check_output(
            [cxx, "-march=native", "-Q", "--help=target"], text=True
        )
        identity = [self.source, header.read_text(), path, cxx, isa, flags]
        out, _ = build_directory("cpu-siblings", identity, build)
        self.library = ct.CDLL(str(out / "host.so"))
        self.binding = NativeBinding(
            self.library.invoke, self.frame, (), self.validate, ct.c_int
        )

    def enqueue(self):
        self.compile()
        self.binding.launch()

    def native_call(self):
        self.compile()
        return self.binding

    def compilation_report(self):
        return {"implementation": "MKL cblas_gemm_f16f16f32", "schedule": self.plan}

    tuning_report = compilation_report
