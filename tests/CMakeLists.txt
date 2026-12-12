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

add_executable(gpt2_test_kv_cache_host test_kv_cache_host.cpp)
target_link_libraries(gpt2_test_kv_cache_host PRIVATE gpt2)
target_include_directories(gpt2_test_kv_cache_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME kv_cache_host COMMAND gpt2_test_kv_cache_host)

add_executable(gpt2_test_generation_host test_generation_host.cpp)
target_link_libraries(gpt2_test_generation_host PRIVATE gpt2)
target_include_directories(gpt2_test_generation_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME generation_host COMMAND gpt2_test_generation_host)

add_executable(gpt2_test_forward_host test_forward_host.cpp)
target_link_libraries(gpt2_test_forward_host PRIVATE gpt2)
target_compile_definitions(gpt2_test_forward_host PRIVATE
  GPT2_FORWARD_FIXTURE="${CMAKE_SOURCE_DIR}/tests/fixtures/forward/synthetic.txt")
add_test(NAME forward_host COMMAND gpt2_test_forward_host)

add_executable(gpt2_test_weights_full test_weights_full.cpp)
target_link_libraries(gpt2_test_weights_full PRIVATE gpt2)
add_test(NAME weights_full COMMAND gpt2_test_weights_full)
set_tests_properties(weights_full PROPERTIES DISABLED TRUE LABELS full)

add_executable(gpt2_test_forward_full test_forward_full.cpp)
target_link_libraries(gpt2_test_forward_full PRIVATE gpt2)
add_test(NAME forward_full COMMAND gpt2_test_forward_full --weights ${CMAKE_SOURCE_DIR}/weights/gpt2
  --reference ${CMAKE_SOURCE_DIR}/tests/fixtures/forward/pretrained.bin --device cpu)
set_tests_properties(forward_full PROPERTIES DISABLED TRUE LABELS full)

add_executable(gpt2_test_benchmark test_benchmark.cpp ${CMAKE_SOURCE_DIR}/src/benchmark.cpp)
target_link_libraries(gpt2_test_benchmark PRIVATE gpt2)
add_test(NAME benchmark COMMAND gpt2_test_benchmark)

add_executable(gpt2_test_shard test_shard.cpp)
target_link_libraries(gpt2_test_shard PRIVATE gpt2)
target_include_directories(gpt2_test_shard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME shard COMMAND gpt2_test_shard)

add_executable(gpt2_test_tensor_parallel test_tensor_parallel.cpp)
target_link_libraries(gpt2_test_tensor_parallel PRIVATE gpt2)
target_include_directories(gpt2_test_tensor_parallel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME tensor_parallel COMMAND gpt2_test_tensor_parallel --device cpu)

add_executable(gpt2_test_generation_reference test_generation_reference.cpp
  ${CMAKE_SOURCE_DIR}/src/generation_reference.cpp)
target_include_directories(gpt2_test_generation_reference PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME generation_reference COMMAND gpt2_test_generation_reference)

add_executable(gpt2_test_generation_full test_generation_full.cpp)
target_link_libraries(gpt2_test_generation_full PRIVATE gpt2)
add_test(NAME generation_full COMMAND gpt2_test_generation_full --weights ${CMAKE_SOURCE_DIR}/weights/gpt2 --device cpu)
set_tests_properties(generation_full PROPERTIES DISABLED TRUE LABELS full)

add_test(NAME generation_validation COMMAND ${CMAKE_BINARY_DIR}/gpt2_validate_generation
  --weights ${CMAKE_SOURCE_DIR}/weights/gpt2
  --reference ${CMAKE_SOURCE_DIR}/tests/fixtures/generation/hf_generation.bin
  --device cpu --quick --results ${CMAKE_SOURCE_DIR}/results/generation_validation_cpu.csv)
set_tests_properties(generation_validation PROPERTIES DISABLED TRUE LABELS full)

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

  add_executable(gpt2_test_forward_cuda test_forward_cuda.cpp)
  target_link_libraries(gpt2_test_forward_cuda PRIVATE gpt2)
  target_compile_definitions(gpt2_test_forward_cuda PRIVATE
    GPT2_FORWARD_FIXTURE="${CMAKE_SOURCE_DIR}/tests/fixtures/forward/synthetic.txt")
  add_test(NAME forward_cuda COMMAND gpt2_test_forward_cuda)
  set_tests_properties(forward_cuda PROPERTIES LABELS gpu)

  add_executable(gpt2_test_kv_cache_cuda test_kv_cache_cuda.cpp)
  target_link_libraries(gpt2_test_kv_cache_cuda PRIVATE gpt2)
  target_include_directories(gpt2_test_kv_cache_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME kv_cache_cuda COMMAND gpt2_test_kv_cache_cuda)
  set_tests_properties(kv_cache_cuda PROPERTIES LABELS gpu)

  add_executable(gpt2_test_generation_cuda test_generation_cuda.cpp)
  target_link_libraries(gpt2_test_generation_cuda PRIVATE gpt2)
  target_include_directories(gpt2_test_generation_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME generation_cuda COMMAND gpt2_test_generation_cuda)
  set_tests_properties(generation_cuda PROPERTIES LABELS gpu)

  add_executable(gpt2_test_ops_cuda test_ops_cuda.cpp)
  if(GPT2_ENABLE_NCCL)
    add_executable(gpt2_test_nccl test_nccl.cpp)
    target_link_libraries(gpt2_test_nccl PRIVATE gpt2)
    add_test(NAME nccl_smoke_2 COMMAND gpt2_test_nccl --gpus 2)
    set_tests_properties(nccl_smoke_2 PROPERTIES LABELS multi_gpu)
    add_test(NAME nccl_smoke_4 COMMAND gpt2_test_nccl --gpus 4)
    set_tests_properties(nccl_smoke_4 PROPERTIES LABELS multi_gpu)
    add_test(NAME tensor_parallel_cuda COMMAND gpt2_test_tensor_parallel --device cuda --max-tp 4)
    set_tests_properties(tensor_parallel_cuda PROPERTIES LABELS multi_gpu)
  endif()
  target_link_libraries(gpt2_test_ops_cuda PRIVATE gpt2)
  add_test(NAME ops_cuda COMMAND gpt2_test_ops_cuda)
  set_tests_properties(ops_cuda PROPERTIES LABELS gpu)
endif()
