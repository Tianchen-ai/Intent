cmake_minimum_required(VERSION 3.22)
option(INTENTDSL_PORTABLE_BINARY "Hide static LLVM/MLIR symbols and avoid build-host paths" OFF)
option(INTENTDSL_WHEEL_BUILD "Install layout for scikit-build-core wheel (CMAKE_INSTALL_PREFIX=intentdsl/_bundled)" OFF)
if(INTENTDSL_PORTABLE_BINARY)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()
if(INTENTDSL_WHEEL_BUILD)
  set(CMAKE_INSTALL_LIBDIR "lib" CACHE STRING "Wheel bundled libdir" FORCE)
  set(CMAKE_INSTALL_BINDIR "bin" CACHE STRING "Wheel bundled bindir" FORCE)
  set(CMAKE_INSTALL_INCLUDEDIR "include" CACHE STRING "Wheel bundled includedir" FORCE)
  set(CMAKE_INSTALL_DATAROOTDIR "share" CACHE STRING "Wheel bundled datadir" FORCE)
  install(CODE [=[set(ENV{CI_PRIVATE_INSTALL} "1")]=])
endif()
find_package(CompilerInfra 0.6.0 EXACT REQUIRED CONFIG COMPONENTS Project)
compilerinfra_project_name(product_name)
project(${product_name} LANGUAGES C CXX)
find_package(CompilerInfra 0.6.0 EXACT REQUIRED CONFIG)
compilerinfra_product()
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/licenses/${product_name}")
if(INTENTDSL_PORTABLE_BINARY AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(${product_name} PRIVATE
    "-Wl,--exclude-libs,ALL"
    "-Wl,--as-needed"
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
  set_target_properties(${product_name} PROPERTIES INSTALL_RPATH "" INSTALL_RPATH_USE_LINK_PATH OFF)
endif()
if((NOT DEFINED INTENTDSL_BUILD_ID OR INTENTDSL_BUILD_ID STREQUAL "") AND DEFINED ENV{INTENTDSL_BUILD_ID} AND NOT "$ENV{INTENTDSL_BUILD_ID}" STREQUAL "")
  set(INTENTDSL_BUILD_ID "$ENV{INTENTDSL_BUILD_ID}")
endif()
if(NOT DEFINED INTENTDSL_BUILD_ID OR INTENTDSL_BUILD_ID STREQUAL "")
  execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=8 HEAD
    OUTPUT_VARIABLE _intentdsl_git_sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/product.json" _intentdsl_product_json)
  string(JSON _intentdsl_ver GET "${_intentdsl_product_json}" version)
  if(_intentdsl_git_sha)
    set(INTENTDSL_BUILD_ID "${_intentdsl_ver}+git${_intentdsl_git_sha}")
  else()
    set(INTENTDSL_BUILD_ID "${_intentdsl_ver}")
  endif()
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_build_id.py"
     "BUILD_ID = \"${INTENTDSL_BUILD_ID}\"\n")
if(INTENTDSL_WHEEL_BUILD)
  set(_intentdsl_pkg_dest "${SKBUILD_PLATLIB_DIR}/${product_name}")
  if(NOT SKBUILD_PLATLIB_DIR)
    set(_intentdsl_pkg_dest "..")
  endif()
  install(FILES product.json DESTINATION ".")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_id.py"
          DESTINATION "${_intentdsl_pkg_dest}")
  install(FILES doc/manual.zh.md doc/manual.en.md doc/index.md doc/index.en.md
                doc/install.md doc/install.en.md
                doc/first-route.md doc/architecture.md doc/paper-results.md doc/softmax.py
          DESTINATION "${_intentdsl_pkg_dest}/_manual")
  install(DIRECTORY doc/images examples
          DESTINATION "${_intentdsl_pkg_dest}/_manual"
          PATTERN "__pycache__" EXCLUDE
          PATTERN "*.pyc" EXCLUDE)
else()
  install(DIRECTORY frontend/python/intentdsl
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
          FILES_MATCHING PATTERN "*.py" PATTERN "*.def")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_id.py"
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl")
  install(FILES doc/manual.zh.md doc/manual.en.md doc/index.md doc/index.en.md
                doc/install.md doc/install.en.md
                doc/first-route.md doc/architecture.md doc/paper-results.md doc/softmax.py
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl/_manual")
  install(DIRECTORY doc/images examples
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl/_manual"
          PATTERN "__pycache__" EXCLUDE
          PATTERN "*.pyc" EXCLUDE)
endif()
