cmake_minimum_required(VERSION 3.22)
option(INTENTDSL_PORTABLE_BINARY "Hide static LLVM/MLIR symbols and avoid build-host paths" OFF)
find_package(CompilerInfra 0.6.0 EXACT REQUIRED CONFIG COMPONENTS Project)
compilerinfra_project_name(product_name)
project(${product_name} LANGUAGES C CXX)
find_package(CompilerInfra 0.6.0 EXACT REQUIRED CONFIG)
compilerinfra_product()
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/licenses/${product_name}")
if(INTENTDSL_PORTABLE_BINARY AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(${product_name} PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,--as-needed")
  set_target_properties(${product_name} PROPERTIES INSTALL_RPATH "" INSTALL_RPATH_USE_LINK_PATH OFF)
endif()
if(NOT DEFINED INTENTDSL_BUILD_ID OR INTENTDSL_BUILD_ID STREQUAL "")
  execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=12 HEAD
    OUTPUT_VARIABLE _intentdsl_git_sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/product.json" _intentdsl_product_json)
  string(JSON _intentdsl_ver GET "${_intentdsl_product_json}" version)
  if(_intentdsl_git_sha)
    set(INTENTDSL_BUILD_ID "${_intentdsl_ver}+g${_intentdsl_git_sha}")
  else()
    set(INTENTDSL_BUILD_ID "${_intentdsl_ver}")
  endif()
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_build_id.py"
     "BUILD_ID = \"${INTENTDSL_BUILD_ID}\"\n")
install(DIRECTORY frontend/python/intentdsl
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
        FILES_MATCHING PATTERN "*.py")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_id.py"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl")
install(FILES doc/manual.zh.md doc/manual.en.md doc/index.md doc/index.en.md
              doc/first-route.md doc/architecture.md doc/paper-results.md doc/softmax.py
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl/_manual")
install(DIRECTORY doc/images examples
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/intentdsl/_manual"
        PATTERN "__pycache__" EXCLUDE)
