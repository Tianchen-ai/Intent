#!/usr/bin/env bash
# cibuildwheel before-all hook for IntentDSL manylinux_2_28 builds.
# Builds (or reuses a pre-mounted) static PIC LLVM/MLIR 20.1.8 prefix and builds
# the matching static CompilerInfra SDK into /tmp/cibw-sdk.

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

PY=/opt/python/cp310-cp310/bin/python
"$PY" -m pip install -q --upgrade pip ninja

LLVM_PREFIX="${CIBW_LLVM20_PREFIX:-}"
if [ -n "$LLVM_PREFIX" ] && [ -f "$LLVM_PREFIX/lib/cmake/mlir/MLIRConfig.cmake" ]; then
  ln -sfn "$LLVM_PREFIX" /tmp/cibw-llvm
else
  echo "=== Building static PIC LLVM/MLIR 20.1.8 for cibuildwheel ==="
  mkdir -p /tmp/cibw-llvm-src
  curl -fL --retry 3 -o /tmp/llvm-20.1.8.tar.xz \
    https://github.com/llvm/llvm-project/releases/download/llvmorg-20.1.8/llvm-project-20.1.8.src.tar.xz
  tar -xJf /tmp/llvm-20.1.8.tar.xz -C /tmp/cibw-llvm-src --strip-components=1
  rm -f /tmp/llvm-20.1.8.tar.xz

  "/opt/python/cp310-cp310/bin/cmake" -S /tmp/cibw-llvm-src/llvm -B /tmp/cibw-llvm-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/tmp/cibw-llvm \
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
    -DCMAKE_MAKE_PROGRAM=/opt/python/cp310-cp310/bin/ninja
  cmake --build /tmp/cibw-llvm-build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
  cmake --install /tmp/cibw-llvm-build
  rm -rf /tmp/cibw-llvm-build /tmp/cibw-llvm-src
fi

echo "=== Building static CompilerInfra SDK into /tmp/cibw-sdk ==="
rm -rf /tmp/cibw-sdk-build /tmp/cibw-sdk
cmake -S "$COMPILERINFRA_SRC" -B /tmp/cibw-sdk-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/tmp/cibw-sdk \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCOMPILERINFRA_LINK_MLIR_DYLIB=OFF \
  -DLLVM_DIR=/tmp/cibw-llvm/lib/cmake/llvm \
  -DMLIR_DIR=/tmp/cibw-llvm/lib/cmake/mlir \
  -DPython3_EXECUTABLE="$PY" \
  -DCMAKE_MAKE_PROGRAM=/opt/python/cp310-cp310/bin/ninja
cmake --build /tmp/cibw-sdk-build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cmake --install /tmp/cibw-sdk-build
rm -rf /tmp/cibw-sdk-build
