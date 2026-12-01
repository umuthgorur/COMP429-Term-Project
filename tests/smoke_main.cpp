#include "gpt2/smoke.hpp"

#include <exception>
#include <iostream>

int main() {
#if !defined(GPT2_HAS_CUDA)
  std::cerr << "gpt2_smoke was built without CUDA.\n";
  return 1;
#else
  try {
    gpt2::run_cuda_smoke_test();
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_smoke failed: " << ex.what() << '\n';
    return 1;
  }
  std::cout << "gpt2_smoke passed\n";
  return 0;
#endif
}
