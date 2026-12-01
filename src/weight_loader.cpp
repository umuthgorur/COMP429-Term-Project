#include "gpt2/weight_loader.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"

#include <stdexcept>

namespace gpt2 {

WeightLoader::WeightLoader(std::string directory) : directory_(std::move(directory)) {
  if (directory_.empty()) {
    throw std::invalid_argument("weights directory is empty");
  }
}

void WeightLoader::load(GPT2Model& model, const ParallelContext& parallel) const {
  (void)model;
  (void)parallel;
  throw NotImplemented(1, "WeightLoader::load");
}

}  // namespace gpt2
