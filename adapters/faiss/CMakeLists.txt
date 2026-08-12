set(ANN_FAISS_ROOT "" CACHE PATH "Prefix of a local Faiss installation")
# Faiss exports OpenMP::OpenMP_CXX in its link interface but does not create the
# imported target from faiss-config.cmake. Discover it before importing Faiss.
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(faiss CONFIG QUIET HINTS "${ANN_FAISS_ROOT}")
if(TARGET faiss)
  set(ANN_FAISS_TARGET faiss)
elseif(TARGET FAISS::faiss)
  set(ANN_FAISS_TARGET FAISS::faiss)
else()
  message(FATAL_ERROR "Faiss CMake package not found; set ANN_FAISS_ROOT")
endif()

add_library(ann_faiss_backend STATIC faiss_index.cpp)
target_include_directories(ann_faiss_backend
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_faiss_backend PUBLIC ann::core ${ANN_FAISS_TARGET})
target_compile_options(ann_faiss_backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(ann_plugin_faiss SHARED plugin.cpp)
set_target_properties(ann_plugin_faiss PROPERTIES
  OUTPUT_NAME ann_faiss
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ann_plugin_faiss
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ann_plugin_faiss PRIVATE ann_faiss_backend ann::core ${ANN_FAISS_TARGET})

if(ANN_BUILD_TESTS)
  add_executable(ann_faiss_contract_test ${PROJECT_SOURCE_DIR}/tests/faiss_contract_test.cpp)
  target_link_libraries(ann_faiss_contract_test PRIVATE ann::core)
  add_test(NAME faiss_plugin_contract
           COMMAND ann_faiss_contract_test $<TARGET_FILE:ann_plugin_faiss>)
endif()
