set(ANN_HNSWLIB_ROOT "" CACHE PATH "Root of a local hnswlib checkout")
find_path(ANN_HNSWLIB_INCLUDE_DIR hnswlib/hnswlib.h
  HINTS "${ANN_HNSWLIB_ROOT}"
  PATH_SUFFIXES . include)
if(NOT ANN_HNSWLIB_INCLUDE_DIR)
  message(FATAL_ERROR "hnswlib headers not found; set ANN_HNSWLIB_ROOT")
endif()

add_library(ann_hnswlib_backend STATIC hnswlib_index.cpp)
target_include_directories(ann_hnswlib_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(ann_hnswlib_backend SYSTEM
  PUBLIC ${ANN_HNSWLIB_INCLUDE_DIR})
target_link_libraries(ann_hnswlib_backend PUBLIC ann::core)
target_compile_options(ann_hnswlib_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_hnswlib SHARED plugin.cpp)
set_target_properties(ann_plugin_hnswlib PROPERTIES
  OUTPUT_NAME ann_hnswlib
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_hnswlib
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_hnswlib PRIVATE ann_hnswlib_backend ann::core)

if(ANN_BUILD_TESTS)
  add_executable(ann_hnswlib_contract_test ${PROJECT_SOURCE_DIR}/tests/hnswlib_contract_test.cpp)
  target_link_libraries(ann_hnswlib_contract_test PRIVATE ann::core)
  add_test(NAME hnswlib_plugin_contract
           COMMAND ann_hnswlib_contract_test $<TARGET_FILE:ann_plugin_hnswlib>)
endif()
