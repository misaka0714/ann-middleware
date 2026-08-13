set(ANN_FALCONN_ROOT "" CACHE PATH "Root of the pinned FALCONN checkout")
find_path(ANN_FALCONN_INCLUDE_DIR falconn/lsh_nn_table.h
  HINTS "${ANN_FALCONN_ROOT}"
  PATH_SUFFIXES include src/include)
find_path(ANN_FALCONN_EIGEN_INCLUDE_DIR Eigen/Dense
  HINTS "${ANN_FALCONN_ROOT}"
  PATH_SUFFIXES include external/eigen)
find_path(ANN_FALCONN_SERIALIZER_INCLUDE_DIR serialize.h
  HINTS "${ANN_FALCONN_ROOT}"
  PATH_SUFFIXES include external/simple-serializer)
if(NOT ANN_FALCONN_INCLUDE_DIR OR NOT ANN_FALCONN_EIGEN_INCLUDE_DIR OR
   NOT ANN_FALCONN_SERIALIZER_INCLUDE_DIR)
  message(FATAL_ERROR
    "FALCONN or Eigen headers not found; set ANN_FALCONN_ROOT to the pinned checkout")
endif()

find_package(Threads REQUIRED)

add_library(ann_falconn_backend STATIC falconn_index.cpp)
target_include_directories(ann_falconn_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(ann_falconn_backend SYSTEM
  PRIVATE ${ANN_FALCONN_INCLUDE_DIR} ${ANN_FALCONN_EIGEN_INCLUDE_DIR}
          ${ANN_FALCONN_SERIALIZER_INCLUDE_DIR})
target_link_libraries(ann_falconn_backend PUBLIC ann::core Threads::Threads)
target_compile_options(ann_falconn_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_falconn SHARED plugin.cpp)
set_target_properties(ann_plugin_falconn PROPERTIES
  OUTPUT_NAME ann_falconn
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_falconn
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_falconn
  PRIVATE ann_falconn_backend ann::core Threads::Threads)

if(ANN_BUILD_TESTS)
  add_executable(ann_falconn_contract_test
    ${PROJECT_SOURCE_DIR}/tests/falconn_contract_test.cpp)
  target_link_libraries(ann_falconn_contract_test
    PRIVATE ann::core Threads::Threads)
  add_test(NAME falconn_plugin_contract
           COMMAND ann_falconn_contract_test $<TARGET_FILE:ann_plugin_falconn>)
endif()
