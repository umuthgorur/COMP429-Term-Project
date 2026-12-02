#include "forward_suite.hpp"

#ifndef GPT2_FORWARD_FIXTURE
#error "GPT2_FORWARD_FIXTURE must point at tests/fixtures/forward/synthetic.txt"
#endif

int main() {
  return gpt2_forward_test::run_forward_suite(gpt2::Device::CPU, GPT2_FORWARD_FIXTURE);
}
