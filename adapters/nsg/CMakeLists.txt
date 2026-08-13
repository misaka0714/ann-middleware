set(ANN_NSG_ROOT "" CACHE PATH "Root of the pinned, patched NSG checkout")
set(ANN_NSG_BOOST_ROOT "" CACHE PATH "Prefix containing Boost headers for NSG")

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
  message(FATAL_ERROR "ZJULearning NSG requires an x86 target with AVX2")
endif()

find_path(ANN_NSG_INCLUDE_DIR efanna2e/index_nsg.h
  HINTS "${ANN_NSG_ROOT}"
  PATH_SUFFIXES include)
find_library(ANN_NSG_LIBRARY NAMES efanna2e_s efanna2e
  HINTS "${ANN_NSG_ROOT}"
  PATH_SUFFIXES lib build/src build/ann-release/src)
find_path(ANN_NSG_BOOST_INCLUDE_DIR boost/dynamic_bitset.hpp
  HINTS "${ANN_NSG_BOOST_ROOT}"
  PATH_SUFFIXES include)
if(NOT ANN_NSG_INCLUDE_DIR OR NOT ANN_NSG_LIBRARY)
  message(FATAL_ERROR
    "NSG headers or library not found; set ANN_NSG_ROOT to the pinned checkout")
endif()
if(NOT ANN_NSG_BOOST_INCLUDE_DIR)
  message(FATAL_ERROR
    "Boost headers required by NSG were not found; set ANN_NSG_BOOST_ROOT")
endif()

# The pinned upstream commit has two mismatched delete expressions. Refuse a
# source checkout that has not applied our version-specific safety patch.
if(EXISTS "${ANN_NSG_ROOT}/src/index_nsg.cpp")
  file(READ "${ANN_NSG_ROOT}/src/index_nsg.cpp" ANN_NSG_SOURCE_TEXT)
  string(FIND "${ANN_NSG_SOURCE_TEXT}" "delete[] center;" ANN_NSG_CENTER_PATCH)
  string(FIND "${ANN_NSG_SOURCE_TEXT}" "delete[] cut_graph_;" ANN_NSG_GRAPH_PATCH)
  if(ANN_NSG_CENTER_PATCH EQUAL -1 OR ANN_NSG_GRAPH_PATCH EQUAL -1)
    message(FATAL_ERROR
      "Pinned NSG checkout is unpatched; apply patches/nsg/5ec8fad-memory-safety.patch")
  endif()
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(ann_nsg_backend STATIC nsg_index.cpp)
target_include_directories(ann_nsg_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(ann_nsg_backend SYSTEM
  PRIVATE ${ANN_NSG_INCLUDE_DIR} ${ANN_NSG_BOOST_INCLUDE_DIR})
target_link_libraries(ann_nsg_backend
  PUBLIC ann::core
  PRIVATE ${ANN_NSG_LIBRARY} OpenMP::OpenMP_CXX)
target_compile_options(ann_nsg_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_nsg SHARED plugin.cpp)
set_target_properties(ann_plugin_nsg PROPERTIES
  OUTPUT_NAME ann_nsg
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_nsg
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_nsg
  PRIVATE ann_nsg_backend ann::core ${ANN_NSG_LIBRARY} OpenMP::OpenMP_CXX)

if(ANN_BUILD_TESTS)
  add_executable(ann_nsg_contract_test
    ${PROJECT_SOURCE_DIR}/tests/nsg_contract_test.cpp)
  target_link_libraries(ann_nsg_contract_test PRIVATE ann::core)
  add_test(NAME nsg_plugin_contract
           COMMAND ann_nsg_contract_test $<TARGET_FILE:ann_plugin_nsg>)
endif()
