set(ANN_CUVS_RABITQ_ROOT "" CACHE PATH
  "Path to the cuVS RaBitQ checkout pinned by dependencies.lock.yaml")
if(NOT ANN_CUVS_RABITQ_ROOT)
  message(FATAL_ERROR
    "ANN_CUVS_RABITQ_ROOT is required when ANN_BUILD_CUVS_RABITQ=ON")
endif()
get_filename_component(ANN_CUVS_RABITQ_ROOT
  "${ANN_CUVS_RABITQ_ROOT}" REALPATH)
if(NOT EXISTS "${ANN_CUVS_RABITQ_ROOT}/cpp/include/cuvs/neighbors/ivf_rabitq.hpp")
  message(FATAL_ERROR
    "ANN_CUVS_RABITQ_ROOT does not contain the IVF-RaBitQ cuVS branch")
endif()

set(ANN_CUVS_RABITQ_EXPECTED_COMMIT
  "90eaea0c7991f31b6130e28fe824e78b410e44fc")
find_package(Git REQUIRED)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${ANN_CUVS_RABITQ_ROOT}" rev-parse HEAD
  RESULT_VARIABLE ANN_CUVS_RABITQ_GIT_RESULT
  OUTPUT_VARIABLE ANN_CUVS_RABITQ_ACTUAL_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT ANN_CUVS_RABITQ_GIT_RESULT EQUAL 0 OR
   NOT ANN_CUVS_RABITQ_ACTUAL_COMMIT STREQUAL
       ANN_CUVS_RABITQ_EXPECTED_COMMIT)
  message(FATAL_ERROR
    "cuVS RaBitQ checkout must be pinned to "
    "${ANN_CUVS_RABITQ_EXPECTED_COMMIT}; found "
    "'${ANN_CUVS_RABITQ_ACTUAL_COMMIT}'")
endif()

set(ANN_CUVS_RABITQ_INSTALL_PREFIX "" CACHE PATH
  "Installed prefix of the pinned cuVS RaBitQ build")
if(NOT ANN_CUVS_RABITQ_INSTALL_PREFIX)
  set(ANN_CUVS_RABITQ_INSTALL_PREFIX
    "${ANN_CUVS_RABITQ_ROOT}/cpp/build/install")
endif()
get_filename_component(ANN_CUVS_RABITQ_INSTALL_PREFIX
  "${ANN_CUVS_RABITQ_INSTALL_PREFIX}" REALPATH)
if(NOT EXISTS "${ANN_CUVS_RABITQ_INSTALL_PREFIX}/lib/cmake/cuvs/cuvs-config.cmake")
  message(FATAL_ERROR
    "ANN_CUVS_RABITQ_INSTALL_PREFIX does not contain an installed cuVS package")
endif()

# The fork installs cuVS itself, but its exported package still references the
# header-only RAFT build package (and RAFT's already-fetched CPM dependencies).
# Keep that build tree explicit rather than allowing CMake to download a
# different dependency revision while configuring the middleware.
set(ANN_CUVS_RABITQ_BUILD_DIR "" CACHE PATH
  "Build directory used to install the pinned cuVS RaBitQ package")
if(NOT ANN_CUVS_RABITQ_BUILD_DIR)
  get_filename_component(ANN_CUVS_RABITQ_BUILD_DIR
    "${ANN_CUVS_RABITQ_INSTALL_PREFIX}" DIRECTORY)
endif()
get_filename_component(ANN_CUVS_RABITQ_BUILD_DIR
  "${ANN_CUVS_RABITQ_BUILD_DIR}" REALPATH)
if(NOT EXISTS "${ANN_CUVS_RABITQ_BUILD_DIR}/_deps/raft-build/raft-config.cmake")
  message(FATAL_ERROR
    "ANN_CUVS_RABITQ_BUILD_DIR does not contain the RAFT build package")
endif()
if(NOT EXISTS "${ANN_CUVS_RABITQ_BUILD_DIR}/cmake/CPM_0.42.0.cmake")
  message(FATAL_ERROR
    "ANN_CUVS_RABITQ_BUILD_DIR does not contain the pinned CPM module")
endif()

# RAPIDS_BRANCH is "main" in the experimental checkout, so lock the two git
# dependencies that would otherwise drift independently of the cuVS commit.
foreach(_ann_dependency IN ITEMS raft rmm)
  if(_ann_dependency STREQUAL "raft")
    set(_ann_expected_commit "fb888ca36a13159955e27e5bf8b15718a831611e")
  else()
    set(_ann_expected_commit "f2a7674d2dbde5a1886183a98623e3fb0930b36b")
  endif()
  set(_ann_source_dir
    "${ANN_CUVS_RABITQ_BUILD_DIR}/_deps/${_ann_dependency}-src")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${_ann_source_dir}" rev-parse HEAD
    RESULT_VARIABLE _ann_git_result
    OUTPUT_VARIABLE _ann_actual_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _ann_git_result EQUAL 0 OR
     NOT _ann_actual_commit STREQUAL _ann_expected_commit)
    message(FATAL_ERROR
      "cuVS RaBitQ ${_ann_dependency} dependency must be pinned to "
      "${_ann_expected_commit}; found '${_ann_actual_commit}'")
  endif()
endforeach()
unset(_ann_dependency)
unset(_ann_expected_commit)
unset(_ann_source_dir)
unset(_ann_git_result)
unset(_ann_actual_commit)

enable_language(CUDA)
find_package(CUDAToolkit 13.0 REQUIRED)
list(PREPEND CMAKE_PREFIX_PATH "${ANN_CUVS_RABITQ_INSTALL_PREFIX}")
set(CPM_DOWNLOAD_LOCATION
  "${ANN_CUVS_RABITQ_BUILD_DIR}/cmake/CPM_0.42.0.cmake")

# This experimental branch asks for RAFT 26.08 in the installed cuVS config,
# while the pinned checkout builds its RAFT dependency from 26.10.  The cuVS
# build is internally consistent, so provide a tiny version shim which routes
# package discovery back to that exact RAFT build tree.  Without it CMake
# rejects the already-built dependency and may attempt a network download.
set(_ann_cuvs_rabitq_raft_compat
  "${CMAKE_CURRENT_BINARY_DIR}/raft-compat")
file(MAKE_DIRECTORY "${_ann_cuvs_rabitq_raft_compat}")
file(WRITE "${_ann_cuvs_rabitq_raft_compat}/raft-config.cmake"
  "include(\"${ANN_CUVS_RABITQ_BUILD_DIR}/_deps/raft-build/raft-config.cmake\")\n")
file(WRITE "${_ann_cuvs_rabitq_raft_compat}/raft-config-version.cmake"
  "set(PACKAGE_VERSION \"26.08.0\")\n"
  "set(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
  "if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)\n"
  "  set(PACKAGE_VERSION_EXACT TRUE)\n"
  "endif()\n")
set(raft_DIR "${_ann_cuvs_rabitq_raft_compat}")
find_package(cuvs 26.08.00 CONFIG REQUIRED
  PATHS "${ANN_CUVS_RABITQ_INSTALL_PREFIX}"
  NO_DEFAULT_PATH)

add_executable(ann_cuvs_rabitq_worker worker.cu)
set_target_properties(ann_cuvs_rabitq_worker PROPERTIES
  OUTPUT_NAME ann-cuvs-rabitq-worker
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON
  CUDA_EXTENSIONS OFF
  BUILD_RPATH
    "${ANN_CUVS_RABITQ_INSTALL_PREFIX}/lib;${ANN_CUVS_RABITQ_BUILD_DIR}/_deps/rapids_logger-build;${ANN_CUVS_RABITQ_BUILD_DIR}/_deps/rmm-build")
target_link_libraries(ann_cuvs_rabitq_worker PRIVATE cuvs::cuvs)
target_link_options(ann_cuvs_rabitq_worker PRIVATE
  "LINKER:--disable-new-dtags"
  "LINKER:--no-as-needed")
target_compile_options(ann_cuvs_rabitq_worker PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)

add_library(ann_cuvs_rabitq_backend STATIC cuvs_rabitq_index.cpp)
add_dependencies(ann_cuvs_rabitq_backend ann_cuvs_rabitq_worker)
target_include_directories(ann_cuvs_rabitq_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_cuvs_rabitq_backend PUBLIC ann::core)
target_compile_definitions(ann_cuvs_rabitq_backend PRIVATE
  ANN_CUVS_RABITQ_WORKER_EXECUTABLE="$<TARGET_FILE:ann_cuvs_rabitq_worker>")
target_compile_options(ann_cuvs_rabitq_backend PRIVATE
  -Wall -Wextra -Wpedantic)

add_library(ann_plugin_cuvs_rabitq SHARED plugin.cpp)
set_target_properties(ann_plugin_cuvs_rabitq PROPERTIES
  OUTPUT_NAME ann_cuvs_rabitq
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_cuvs_rabitq
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_cuvs_rabitq
  PRIVATE ann_cuvs_rabitq_backend ann::core)

if(ANN_BUILD_TESTS)
  add_executable(ann_cuvs_rabitq_contract_test
    ${PROJECT_SOURCE_DIR}/tests/cuvs_rabitq_contract_test.cpp)
  target_link_libraries(ann_cuvs_rabitq_contract_test PRIVATE ann::core)
  target_compile_options(ann_cuvs_rabitq_contract_test PRIVATE
    -Wall -Wextra -Wpedantic)
  add_test(NAME cuvs_rabitq_plugin_contract
    COMMAND ann_cuvs_rabitq_contract_test
            $<TARGET_FILE:ann_plugin_cuvs_rabitq>)
  set_tests_properties(cuvs_rabitq_plugin_contract PROPERTIES
    LABELS "gpu;cuda")
endif()
