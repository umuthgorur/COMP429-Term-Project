add_executable(gpt2_benchmark ${CMAKE_SOURCE_DIR}/src/benchmark_main.cpp ${CMAKE_SOURCE_DIR}/src/benchmark.cpp)
target_link_libraries(gpt2_benchmark PRIVATE gpt2)
