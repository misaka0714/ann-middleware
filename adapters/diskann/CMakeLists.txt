set(ANN_DISKANN_ROOT "" CACHE PATH
  "Path to microsoft/DiskANN at the commit pinned by dependencies.lock.yaml")
if(NOT ANN_DISKANN_ROOT)
  message(FATAL_ERROR "ANN_DISKANN_ROOT is required when ANN_BUILD_DISKANN=ON")
endif()
get_filename_component(ANN_DISKANN_ROOT "${ANN_DISKANN_ROOT}" REALPATH)
if(NOT EXISTS "${ANN_DISKANN_ROOT}/diskann/Cargo.toml" OR
   NOT EXISTS "${ANN_DISKANN_ROOT}/diskann-inmem/Cargo.toml")
  message(FATAL_ERROR
    "ANN_DISKANN_ROOT does not contain the DiskANN3 Rust workspace")
endif()

set(ANN_DISKANN_EXPECTED_COMMIT
  "2bb3a533e41e409c23694502b8d7198e58d088ed")
find_package(Git REQUIRED)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${ANN_DISKANN_ROOT}" rev-parse HEAD
  RESULT_VARIABLE ANN_DISKANN_GIT_RESULT
  OUTPUT_VARIABLE ANN_DISKANN_ACTUAL_COMMIT
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT ANN_DISKANN_GIT_RESULT EQUAL 0 OR
   NOT ANN_DISKANN_ACTUAL_COMMIT STREQUAL ANN_DISKANN_EXPECTED_COMMIT)
  message(FATAL_ERROR
    "DiskANN3 checkout must be pinned to ${ANN_DISKANN_EXPECTED_COMMIT}; "
    "found '${ANN_DISKANN_ACTUAL_COMMIT}'")
endif()

set(ANN_DISKANN_CARGO_EXECUTABLE "" CACHE FILEPATH
  "Cargo executable used to build the DiskANN3 worker")
if(NOT ANN_DISKANN_CARGO_EXECUTABLE)
  find_program(ANN_DISKANN_CARGO_EXECUTABLE cargo REQUIRED)
endif()

set(ANN_DISKANN_WORKER_MANIFEST_DIR
  "${CMAKE_CURRENT_BINARY_DIR}/worker-manifest")
file(MAKE_DIRECTORY "${ANN_DISKANN_WORKER_MANIFEST_DIR}")
set(ANN_DISKANN_WORKER_SOURCE
  "${CMAKE_CURRENT_SOURCE_DIR}/worker/src/main.rs")
configure_file(worker/Cargo.toml.in
  "${ANN_DISKANN_WORKER_MANIFEST_DIR}/Cargo.toml" @ONLY)
configure_file(worker/Cargo.lock
  "${ANN_DISKANN_WORKER_MANIFEST_DIR}/Cargo.lock" COPYONLY)

set(ANN_DISKANN_CARGO_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
set(ANN_DISKANN_WORKER_EXECUTABLE
  "${ANN_DISKANN_CARGO_TARGET_DIR}/release/ann-diskann-worker")
add_custom_command(
  OUTPUT "${ANN_DISKANN_WORKER_EXECUTABLE}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "CARGO_TARGET_DIR=${ANN_DISKANN_CARGO_TARGET_DIR}"
          "${ANN_DISKANN_CARGO_EXECUTABLE}" build --release --locked
          --manifest-path "${ANN_DISKANN_WORKER_MANIFEST_DIR}/Cargo.toml"
  DEPENDS
    "${ANN_DISKANN_WORKER_SOURCE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/worker/Cargo.toml.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/worker/Cargo.lock"
  VERBATIM)
add_custom_target(ann_diskann_worker
  DEPENDS "${ANN_DISKANN_WORKER_EXECUTABLE}")

add_library(ann_diskann_backend STATIC diskann_index.cpp)
add_dependencies(ann_diskann_backend ann_diskann_worker)
target_include_directories(ann_diskann_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_diskann_backend PUBLIC ann::core)
target_compile_definitions(ann_diskann_backend PRIVATE
  ANN_DISKANN_WORKER_EXECUTABLE="${ANN_DISKANN_WORKER_EXECUTABLE}")
target_compile_options(ann_diskann_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_diskann SHARED plugin.cpp)
set_target_properties(ann_plugin_diskann PROPERTIES
  OUTPUT_NAME ann_diskann
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_diskann
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_diskann
  PRIVATE ann_diskann_backend ann::core)

if(ANN_BUILD_TESTS)
  add_executable(ann_diskann_contract_test
    ${PROJECT_SOURCE_DIR}/tests/diskann_contract_test.cpp)
  target_link_libraries(ann_diskann_contract_test PRIVATE ann::core)
  add_test(NAME diskann_plugin_contract
           COMMAND ann_diskann_contract_test $<TARGET_FILE:ann_plugin_diskann>)
endif()
