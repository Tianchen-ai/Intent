#!/usr/bin/env bash
# Run with the hardware job's venv active. CI_ROOT survives job cleanup.
set -euo pipefail
src=$(realpath "$1")
[[ $(git -C "$src" rev-parse HEAD) == "${WEFT_SHA:?}" ]]
python="${VIRTUAL_ENV:?}/bin/python"
arch=$(uname -m)
abi=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')
cache="${CI_ROOT:?}/weft/$arch"
dest="$cache/$abi/$WEFT_SHA"
mkdir -p "$(dirname "$dest")"
(
  # Different candidate wheels also share the oneDNN external project's tree.
  flock -x 9
  if [[ -d "$dest" ]]; then
    echo "Weft wheel cache hit: $WEFT_SHA $abi"
    exit 0
  fi
  tmp=$(mktemp -d "$(dirname "$dest")/.build.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  case "$arch" in
    x86_64) llvm=${LLVM_SYSPATH:-${TRITON_HOME:-$HOME/.triton}/llvm/llvm-ubuntu-x64} ;;
    riscv64)
      llvm=${LLVM_SYSPATH:-}
      if [[ -z "$llvm" ]]; then
        # A native release SDK can coexist with Intent's older system MLIR.
        # Prefer PATH, then look for native installs under the runner account.
        while IFS= read -r config; do
          prefix=$("$config" --prefix)
          if [[ -f "$prefix/LICENSE.TXT" && -f "$prefix/lib/cmake/mlir/MLIRConfig.cmake" &&
                $("$config" --version) == 23.* ]]; then
            llvm=$prefix
            break
          fi
        done < <(command -v llvm-config-23 || command -v llvm-config || :
                 find "$HOME" -maxdepth 6 -type d ! -readable -prune -o \
                   -path '*/bin/llvm-config' -executable -print)
      fi
      : "${llvm:?Set LLVM_SYSPATH to the native LLVM/MLIR SDK}"
      export LDFLAGS="${LDFLAGS:-} -Wl,--no-relax"
      ;;
    *) echo "Unsupported Weft hardware architecture: $arch" >&2; exit 1 ;;
  esac
  llvm=$(realpath -e "$llvm")
  omp="$llvm"
  if [[ ! -e "$llvm/lib/libomp.so" && -d "$llvm/../openmp" ]]; then
    omp=$(realpath "$llvm/../openmp")
  fi
  omp_lib=${TRITON_WEFT_OPENMP_LIBRARY:-$(find "$omp/lib" -name libomp.so -print -quit)}
  omp_header=$(find "$omp/include" "$omp/lib" -name omp.h -print -quit)
  omp_inc=${TRITON_WEFT_OPENMP_INCLUDE_DIR:-${omp_header%/*}}
  [[ -f "$omp_lib" && -f "$omp_inc/omp.h" ]] || { echo "Missing LLVM OpenMP library or header" >&2; exit 1; }
  export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
  export CMAKE_ARGS="-DLLVM_DIR=$llvm/lib/cmake/llvm -DMLIR_DIR=$llvm/lib/cmake/mlir -DWEFT_CLANG_ROOT=$llvm -DWEFT_OPENMP_LIBRARY=$omp_lib -DWEFT_OPENMP_INCLUDE_DIR=$omp_inc -DWEFT_ONEDNN_CACHE_DIR=$cache/onednn"
  "$python" -m pip wheel --no-deps --no-cache-dir -w "$tmp/raw" "$src/third_party/weft"
  if [[ "$arch" == riscv64 ]]; then
    "$python" -m pip install auditwheel patchelf
    "$python" -m auditwheel repair --only-plat --plat manylinux_2_38_riscv64 \
      --exclude libweft_compiler.so --exclude libweft_runtime.so --exclude libomp.so \
      -w "$tmp/repaired" "$tmp"/raw/weft_core-*.whl
    mv "$tmp/repaired" "$dest"
  else
    mv "$tmp/raw" "$dest"
  fi
) 9>"$cache/build.lock"

"$python" -m pip install --no-deps --force-reinstall "$dest"/weft_core-*.whl
"$python" - <<'PY'
import os
import sys
from pathlib import Path
import weft_core
from weft_core.target import native_capabilities

location = Path(weft_core.__file__).resolve()
assert location.is_relative_to(Path(sys.prefix).resolve()), location
caps = native_capabilities()
assert caps["cpus"], caps
print(os.environ["WEFT_SHA"], location, caps)
PY
