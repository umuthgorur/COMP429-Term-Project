#pragma once

#include <string>

namespace gpt2 {

class GPT2Model;
class ParallelContext;

// Phase 1 reads FP32 weights from a directory. The on-disk layout is described
// in docs/architecture.md and is not implemented here.
class WeightLoader {
 public:
  explicit WeightLoader(std::string directory);

  const std::string& directory() const { return directory_; }

  // Phase 1. Throws NotImplemented. Does not pretend the model was loaded.
  void load(GPT2Model& model, const ParallelContext& parallel) const;

 private:
  std::string directory_;
};

}  // namespace gpt2
