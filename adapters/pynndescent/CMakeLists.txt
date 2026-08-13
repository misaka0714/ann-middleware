set(ANN_PYNNDESCENT_PYTHON_EXECUTABLE "" CACHE FILEPATH
  "Python interpreter containing the pinned PyNNDescent environment")
if(NOT ANN_PYNNDESCENT_PYTHON_EXECUTABLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(ANN_PYNNDESCENT_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
endif()
execute_process(
  COMMAND "${ANN_PYNNDESCENT_PYTHON_EXECUTABLE}" -c
          "import pynndescent,sys; sys.exit(0 if pynndescent.__version__ == '0.5.13' else 1)"
  RESULT_VARIABLE ANN_PYNNDESCENT_IMPORT_RESULT
  ERROR_VARIABLE ANN_PYNNDESCENT_IMPORT_ERROR)
if(NOT ANN_PYNNDESCENT_IMPORT_RESULT EQUAL 0)
  message(FATAL_ERROR
    "ANN_PYNNDESCENT_PYTHON_EXECUTABLE must provide pynndescent==0.5.13: ${ANN_PYNNDESCENT_IMPORT_ERROR}")
endif()
set(ANN_PYNNDESCENT_WORKER_SCRIPT
  "${CMAKE_CURRENT_SOURCE_DIR}/worker.py" CACHE FILEPATH
  "Path to the PyNNDescent worker entry point")
if(NOT EXISTS "${ANN_PYNNDESCENT_WORKER_SCRIPT}")
  message(FATAL_ERROR "PyNNDescent worker script was not found")
endif()

add_library(ann_pynndescent_backend STATIC pynndescent_index.cpp)
target_include_directories(ann_pynndescent_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_pynndescent_backend PUBLIC ann::core)
target_compile_definitions(ann_pynndescent_backend PRIVATE
  ANN_PYNNDESCENT_PYTHON_EXECUTABLE="${ANN_PYNNDESCENT_PYTHON_EXECUTABLE}"
  ANN_PYNNDESCENT_WORKER_SCRIPT="${ANN_PYNNDESCENT_WORKER_SCRIPT}")
target_compile_options(ann_pynndescent_backend
  PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_pynndescent SHARED plugin.cpp)
set_target_properties(ann_plugin_pynndescent PROPERTIES
  OUTPUT_NAME ann_pynndescent
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_pynndescent
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_pynndescent
  PRIVATE ann_pynndescent_backend ann::core)

if(ANN_BUILD_TESTS)
  add_executable(ann_pynndescent_contract_test
    ${PROJECT_SOURCE_DIR}/tests/pynndescent_contract_test.cpp)
  target_link_libraries(ann_pynndescent_contract_test PRIVATE ann::core)
  add_test(NAME pynndescent_plugin_contract
           COMMAND ann_pynndescent_contract_test
                   $<TARGET_FILE:ann_plugin_pynndescent>)
endif()
