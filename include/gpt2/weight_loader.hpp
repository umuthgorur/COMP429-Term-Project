#pragma once

#include "gpt2/tensor.hpp"
#include "gpt2/weights.hpp"

#include <string>

namespace gpt2 {

class GPT2Model;
class ParallelContext;

// Reads a Phase 1 weight directory (manifest.txt + weights.bin).
// Tensor parallel size must be 1. Sizes 2 and 4 throw NotImplemented (Phase 6).
// device selects where the tensors are allocated. CUDA copies host bytes onto
// the current device after ParallelContext::bind_device.
class WeightLoader {
 public:
  explicit WeightLoader(std::string directory);

  const std::string& directory() const { return directory_; }

  LoadReport load(GPT2Model& model, const ParallelContext& parallel,
                  Device device = Device::CPU) const;

 private:
  std::string directory_;
};

}  // namespace gpt2
