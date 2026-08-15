cmake_minimum_required(VERSION 3.20)

project(ann_middleware VERSION 0.1.0 LANGUAGES CXX)

find_package(Threads REQUIRED)

option(ANN_BUILD_TESTS "Build contract tests" ON)
option(ANN_BUILD_EXAMPLES "Build examples" ON)
option(ANN_BUILD_TOOLS "Build command-line tools" ON)
option(ANN_BUILD_HNSWLIB "Build the hnswlib plugin" OFF)
option(ANN_BUILD_FAISS "Build the Faiss plugin" OFF)
option(ANN_BUILD_NMSLIB "Build the NMSLIB NSW plugin" OFF)
option(ANN_BUILD_NSG "Build the ZJULearning NSG plugin" OFF)
option(ANN_BUILD_FALCONN "Build the FALCONN LSH plugin" OFF)
option(ANN_BUILD_PYNNDESCENT "Build the PyNNDescent worker plugin" OFF)
option(ANN_BUILD_DISKANN "Build the DiskANN3 Rust worker plugin" OFF)
option(ANN_BUILD_CUVS_RABITQ "Build the cuVS IVF-RaBitQ CUDA worker plugin" OFF)

if(ANN_BUILD_TESTS)
  enable_testing()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(ann_core
  src/benchmark.cpp
  src/dataset.cpp
  src/index.cpp
  src/index_manager.cpp
  src/plugin_registry.cpp
  src/worker_process.cpp
)
add_library(ann::core ALIAS ann_core)
target_include_directories(ann_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(ann_core PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
target_compile_options(ann_core PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_exact_backend STATIC adapters/exact/exact_index.cpp)
target_include_directories(ann_exact_backend
  PUBLIC include adapters/exact
)
target_link_libraries(ann_exact_backend PUBLIC ann::core)
target_compile_options(ann_exact_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_exact SHARED adapters/exact/plugin.cpp)
set_target_properties(ann_plugin_exact PROPERTIES
  OUTPUT_NAME ann_exact
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
)
target_include_directories(ann_plugin_exact PRIVATE include adapters/exact)
target_link_libraries(ann_plugin_exact PRIVATE ann_exact_backend ann::core)
target_compile_options(ann_plugin_exact PRIVATE -Wall -Wextra -Wpedantic)

if(ANN_BUILD_HNSWLIB)
  add_subdirectory(adapters/hnswlib)
endif()

if(ANN_BUILD_FAISS)
  add_subdirectory(adapters/faiss)
endif()

if(ANN_BUILD_NMSLIB)
  add_subdirectory(adapters/nmslib)
endif()

if(ANN_BUILD_NSG)
  add_subdirectory(adapters/nsg)
endif()

if(ANN_BUILD_FALCONN)
  add_subdirectory(adapters/falconn)
endif()

if(ANN_BUILD_PYNNDESCENT)
  add_subdirectory(adapters/pynndescent)
endif()

if(ANN_BUILD_DISKANN)
  add_subdirectory(adapters/diskann)
endif()

if(ANN_BUILD_CUVS_RABITQ)
  add_subdirectory(adapters/cuvs_rabitq)
endif()

if(ANN_BUILD_EXAMPLES)
  add_executable(ann_quickstart examples/quickstart.cpp)
  target_link_libraries(ann_quickstart PRIVATE ann::core)
endif()

if(ANN_BUILD_TOOLS)
  add_executable(ann_benchmark tools/benchmark.cpp)
  target_link_libraries(ann_benchmark PRIVATE ann::core)
  target_compile_options(ann_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ANN_BUILD_TESTS)
  add_executable(ann_contract_test tests/contract_test.cpp)
  target_link_libraries(ann_contract_test PRIVATE ann::core)
  add_test(NAME exact_plugin_contract
           COMMAND ann_contract_test $<TARGET_FILE:ann_plugin_exact>)

  add_executable(ann_worker_process_test tests/worker_process_test.cpp)
  target_link_libraries(ann_worker_process_test PRIVATE ann::core)
  add_test(NAME worker_process_contract COMMAND ann_worker_process_test)

  add_executable(ann_dataset_test tests/dataset_test.cpp)
  target_link_libraries(ann_dataset_test PRIVATE ann::core)
  add_test(NAME dataset_formats_and_recall COMMAND ann_dataset_test)

  if(ANN_BUILD_TOOLS)
    add_executable(ann_benchmark_cli_test tests/benchmark_cli_test.cpp)
    target_compile_options(ann_benchmark_cli_test PRIVATE
                           -Wall -Wextra -Wpedantic)
    add_test(NAME benchmark_cli_end_to_end
             COMMAND ann_benchmark_cli_test
                     $<TARGET_FILE:ann_benchmark>
                     $<TARGET_FILE:ann_plugin_exact>)
  endif()
endif()
