add_executable(gpt2_test_host test_host.cpp)
target_link_libraries(gpt2_test_host PRIVATE gpt2)
add_test(NAME host COMMAND gpt2_test_host)

add_executable(gpt2_test_weights test_weights.cpp)
target_link_libraries(gpt2_test_weights PRIVATE gpt2)
target_compile_definitions(gpt2_test_weights PRIVATE
  GPT2_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures/tiny")
add_test(NAME weights COMMAND gpt2_test_weights)

add_executable(gpt2_test_ops_host test_ops_host.cpp)
target_link_libraries(gpt2_test_ops_host PRIVATE gpt2)
target_compile_definitions(gpt2_test_ops_host PRIVATE
  GPT2_OPS_FIXTURE="${CMAKE_SOURCE_DIR}/tests/fixtures/ops/reference.txt")
add_test(NAME ops_host COMMAND gpt2_test_ops_host)

add_executable(gpt2_test_weights_full test_weights_full.cpp)
target_link_libraries(gpt2_test_weights_full PRIVATE gpt2)
add_test(NAME weights_full COMMAND gpt2_test_weights_full)
set_tests_properties(weights_full PROPERTIES DISABLED TRUE LABELS full)

if(GPT2_ENABLE_CUDA)
  add_executable(gpt2_smoke smoke_main.cpp ${CMAKE_SOURCE_DIR}/kernels/smoke.cu)
  target_link_libraries(gpt2_smoke PRIVATE gpt2)
  # This test needs a visible GPU. On a login node it is expected to fail.
  add_test(NAME smoke COMMAND gpt2_smoke)
  set_tests_properties(smoke PROPERTIES LABELS gpu)

  add_executable(gpt2_test_weights_cuda test_weights_cuda.cpp)
  target_link_libraries(gpt2_test_weights_cuda PRIVATE gpt2)
  target_compile_definitions(gpt2_test_weights_cuda PRIVATE
    GPT2_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures/tiny")
  add_test(NAME weights_cuda COMMAND gpt2_test_weights_cuda)
  set_tests_properties(weights_cuda PROPERTIES LABELS gpu)

  add_executable(gpt2_test_ops_cuda test_ops_cuda.cpp)
  target_link_libraries(gpt2_test_ops_cuda PRIVATE gpt2)
  add_test(NAME ops_cuda COMMAND gpt2_test_ops_cuda)
  set_tests_properties(ops_cuda PROPERTIES LABELS gpu)
endif()
