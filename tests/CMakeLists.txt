add_executable(gpt2_test_host test_host.cpp)
target_link_libraries(gpt2_test_host PRIVATE gpt2)
add_test(NAME host COMMAND gpt2_test_host)

if(GPT2_ENABLE_CUDA)
  add_executable(gpt2_smoke smoke_main.cpp ${CMAKE_SOURCE_DIR}/kernels/smoke.cu)
  target_link_libraries(gpt2_smoke PRIVATE gpt2)
  # This test needs a visible GPU. On a login node it is expected to fail.
  add_test(NAME smoke COMMAND gpt2_smoke)
endif()
