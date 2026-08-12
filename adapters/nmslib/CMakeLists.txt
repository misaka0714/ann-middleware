set(ANN_NMSLIB_ROOT "" CACHE PATH "Prefix of a local NMSLIB installation or checkout")
find_path(ANN_NMSLIB_INCLUDE_DIR init.h
  HINTS "${ANN_NMSLIB_ROOT}"
  PATH_SUFFIXES include similarity_search/include)
find_library(ANN_NMSLIB_LIBRARY NonMetricSpaceLib
  HINTS "${ANN_NMSLIB_ROOT}"
  PATH_SUFFIXES lib similarity_search/release similarity_search/debug)
if(NOT ANN_NMSLIB_INCLUDE_DIR OR NOT ANN_NMSLIB_LIBRARY)
  message(FATAL_ERROR
    "NMSLIB headers or library not found; set ANN_NMSLIB_ROOT to an installed prefix or checkout")
endif()

find_package(Threads REQUIRED)

add_library(ann_nmslib_backend STATIC nsw_index.cpp)
target_include_directories(ann_nmslib_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(ann_nmslib_backend SYSTEM
  PRIVATE ${ANN_NMSLIB_INCLUDE_DIR})
target_link_libraries(ann_nmslib_backend
  PUBLIC ann::core
  PRIVATE ${ANN_NMSLIB_LIBRARY} Threads::Threads)
target_compile_options(ann_nmslib_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_nmslib SHARED plugin.cpp)
set_target_properties(ann_plugin_nmslib PROPERTIES
  OUTPUT_NAME ann_nmslib
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_nmslib
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_nmslib
  PRIVATE ann_nmslib_backend ann::core ${ANN_NMSLIB_LIBRARY} Threads::Threads)

if(ANN_BUILD_TESTS)
  add_executable(ann_nmslib_contract_test
    ${PROJECT_SOURCE_DIR}/tests/nmslib_contract_test.cpp)
  target_link_libraries(ann_nmslib_contract_test PRIVATE ann::core)
  add_test(NAME nmslib_plugin_contract
           COMMAND ann_nmslib_contract_test $<TARGET_FILE:ann_plugin_nmslib>)
endif()
