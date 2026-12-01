#!/usr/bin/env bash
# cibuildwheel before-all hook for IntentDSL manylinux_2_28 builds.
# Single source of truth for both unmounted GitHub Actions Release CI and cached
# local wheelhouse builds: resolves/installs modern cmake + ninja, builds (or
# reuses/populates) static PIC LLVM/MLIR 20.1.8, and builds static CompilerInfra SDK.

set -euo pipefail

PROJECT_DIR="${1:-/project}"
COMPILERINFRA_SRC="${CIBW_COMPILERINFRA_SRC:-/compilerinfra}"
if [ ! -f "$COMPILERINFRA_SRC/CMakeLists.txt" ] && [ -f "$PROJECT_DIR/../../CMakeLists.txt" ]; then
  COMPILERINFRA_SRC="$(cd "$PROJECT_DIR/../.." && pwd)"
fi
if [ ! -f "$COMPILERINFRA_SRC/CMakeLists.txt" ]; then
  echo "ERROR: CompilerInfra source tree not found at $COMPILERINFRA_SRC" >&2
  exit 1
fi

if command -v git >/dev/null 2>&1; then
  git config --global --add safe.directory '*' || true
fi

PY="${CIBW_BUILD_PYTHON:-}"
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  for cand in \
    /opt/python/cp310-cp310/bin/python \
    /opt/python/cp311-cp311/bin/python \
    /opt/python/cp312-cp312/bin/python \
    /opt/python/cp313-cp313/bin/python \
    "$(command -v python3 || true)" \
    "$(command -v python || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PY="$cand"
      break
    fi
  done
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  echo "ERROR: No usable Python interpreter found in build container" >&2
  exit 1
fi
export PATH="$(dirname "$PY"):$PATH"

has_modern_cmake() {
  command -v cmake >/dev/null 2>&1 || return 1
  "$PY" - <<'PYEOF' >/dev/null 2>&1
import subprocess
import sys

line = subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0]
parts = [int(p) for p in line.split()[-1].split(".")[:2] if p.isdigit()]
sys.exit(0 if tuple(parts) >= (3, 22) else 1)
PYEOF
}

MISSING_TOOLS=()
if ! has_modern_cmake; then
  MISSING_TOOLS+=(cmake)
fi
if ! command -v ninja >/dev/null 2>&1; then
  MISSING_TOOLS+=(ninja)
fi
if [ "${#MISSING_TOOLS[@]}" -gt 0 ]; then
  "$PY" -m pip install -q --root-user-action=ignore "${MISSING_TOOLS[@]}"
fi

CMAKE_BIN="$(command -v cmake)"
NINJA_BIN="$(command -v ninja)"
PARALLEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc 2>/dev/null || echo 4)}"
echo "=== Toolchain: python=$PY cmake=$CMAKE_BIN ninja=$NINJA_BIN parallel=$PARALLEL ==="

LLVM_PREFIX="${CIBW_LLVM20_PREFIX:-}"
if [ -n "$LLVM_PREFIX" ] && [ -f "$LLVM_PREFIX/lib/cmake/mlir/MLIRConfig.cmake" ]; then
  echo "=== Reusing prebuilt static PIC LLVM/MLIR 20.1.8 from $LLVM_PREFIX ==="
  if [ "$LLVM_PREFIX" != "/tmp/cibw-llvm" ]; then
    ln -sfn "$LLVM_PREFIX" /tmp/cibw-llvm
  fi
else
  LLVM_INSTALL_DIR="/tmp/cibw-llvm"
  OWNER_UG=""
  if [ -n "$LLVM_PREFIX" ] && mkdir -p "$LLVM_PREFIX" 2>/dev/null && [ -w "$LLVM_PREFIX" ]; then
    LLVM_INSTALL_DIR="$LLVM_PREFIX"
    if [ "$(id -u)" -eq 0 ]; then
      OWNER_UG="$(stat -c '%u:%g' "$LLVM_INSTALL_DIR" 2>/dev/null || true)"
    fi
  fi

  LLVM_SRC_MOUNT="${CIBW_LLVM20_SRC:-}"
  CLEAN_LLVM_SRC=0
  if [ -n "$LLVM_SRC_MOUNT" ] && [ -f "$LLVM_SRC_MOUNT/llvm/CMakeLists.txt" ]; then
    echo "=== Building static PIC LLVM/MLIR 20.1.8 from mounted source $LLVM_SRC_MOUNT into $LLVM_INSTALL_DIR ==="
    LLVM_SRC_DIR="$LLVM_SRC_MOUNT"
  else
    echo "=== Downloading & building static PIC LLVM/MLIR 20.1.8 into $LLVM_INSTALL_DIR ==="
    rm -rf /tmp/cibw-llvm-src
    mkdir -p /tmp/cibw-llvm-src
    curl -fL --retry 3 -o /tmp/llvm-20.1.8.tar.xz \
      https://github.com/llvm/llvm-project/releases/download/llvmorg-20.1.8/llvm-project-20.1.8.src.tar.xz
    tar -xJf /tmp/llvm-20.1.8.tar.xz -C /tmp/cibw-llvm-src --strip-components=1
    rm -f /tmp/llvm-20.1.8.tar.xz
    LLVM_SRC_DIR="/tmp/cibw-llvm-src"
    CLEAN_LLVM_SRC=1
  fi

  rm -rf /tmp/cibw-llvm-build
  "$CMAKE_BIN" -S "$LLVM_SRC_DIR/llvm" -B /tmp/cibw-llvm-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$LLVM_INSTALL_DIR" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DLLVM_TARGETS_TO_BUILD="" \
    -DLLVM_ENABLE_PROJECTS="mlir" \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLVM_LINK_LLVM_DYLIB=OFF \
    -DMLIR_LINK_MLIR_DYLIB=OFF \
    -DMLIR_BUILD_MLIR_C_DYLIB=OFF \
    -DMLIR_ENABLE_EXECUTION_ENGINE=OFF \
    -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_ENABLE_ZLIB=OFF \
    -DLLVM_ENABLE_TERMINFO=OFF \
    -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_ENABLE_LIBEDIT=OFF \
    -DLLVM_ENABLE_BACKTRACES=OFF \
    -DLLVM_INCLUDE_TESTS=OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_DOCS=OFF \
    -DMLIR_INCLUDE_TESTS=OFF \
    -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_MAKE_PROGRAM="$NINJA_BIN"
  "$CMAKE_BIN" --build /tmp/cibw-llvm-build --parallel "$PARALLEL"
  "$CMAKE_BIN" --install /tmp/cibw-llvm-build
  rm -rf /tmp/cibw-llvm-build
  if [ "$CLEAN_LLVM_SRC" -eq 1 ]; then
    rm -rf /tmp/cibw-llvm-src
  fi
  if [ -n "$OWNER_UG" ] && [ "$OWNER_UG" != "0:0" ]; then
    chown -R "$OWNER_UG" "$LLVM_INSTALL_DIR" || true
  fi
  if [ "$LLVM_INSTALL_DIR" != "/tmp/cibw-llvm" ]; then
    ln -sfn "$LLVM_INSTALL_DIR" /tmp/cibw-llvm
  fi
fi

echo "=== Building static CompilerInfra SDK into /tmp/cibw-sdk ==="
rm -rf /tmp/cibw-sdk-build /tmp/cibw-sdk
"$CMAKE_BIN" -S "$COMPILERINFRA_SRC" -B /tmp/cibw-sdk-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/tmp/cibw-sdk \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCOMPILERINFRA_LINK_MLIR_DYLIB=OFF \
  -DLLVM_DIR=/tmp/cibw-llvm/lib/cmake/llvm \
  -DMLIR_DIR=/tmp/cibw-llvm/lib/cmake/mlir \
  -DPython3_EXECUTABLE="$PY" \
  -DCMAKE_MAKE_PROGRAM="$NINJA_BIN"
"$CMAKE_BIN" --build /tmp/cibw-sdk-build --parallel "$PARALLEL"
"$CMAKE_BIN" --install /tmp/cibw-sdk-build
rm -rf /tmp/cibw-sdk-build
