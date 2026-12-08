#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gpt2 {

// Hugging Face greedy-generation fixture. The file is little-endian.
// Magic is "GPT2GEN2". Large logit payloads stay out of git.
// The same file is the reference for every future device count. It does not
// name a GPU or a tensor-parallel size.
//
// Header: magic[8], version, vocab, revision[40], model_id[64],
// python[32], torch[32], transformers[32], ncases,
// hf_uncached_checks, hf_uncached_max_abs.
// Each case then stores fixed text fields, the prompt and generated ids,
// and gen_len * batch * vocab FP32 logits. position_mode 0 means positions
// are 0, 1, 2, ... with no gaps.

struct LogitStats {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double max_rel = 0.0;
  double rmse = 0.0;
  bool finite = true;
  int count = 0;
  int top1_got = -1;
  int top1_ref = -1;
  bool top1_match = false;
  double top1_margin = 0.0;
  int top5_overlap = 0;
};

struct GenerationCase {
  std::string id;
  std::string prompt_text;
  int batch = 0;
  int prompt_len = 0;
  int gen_len = 0;
  int max_new = 0;
  int eos_id = 0;
  int stop_on_eos = 0;
  int quick = 0;
  int position_mode = 0;
  std::string stop_reason;
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> generated;
  std::vector<float> logits;
};

struct GenerationReference {
  int version = 0;
  int vocab = 0;
  std::string revision;
  std::string model_id;
  std::string python_version;
  std::string torch_version;
  std::string transformers_version;
  int hf_uncached_checks = 0;
  float hf_uncached_max_abs = 0.f;
  std::vector<GenerationCase> cases;
};

// Throws std::runtime_error on a short file, a bad magic or version, a shape
// that does not match the payload, an id outside the vocabulary, or trailing
// bytes. A non-finite reference logit is rejected here.
GenerationReference load_generation_reference(const std::string& path);

// Compares one vocabulary row. Relative error divides by max(|reference|, 1).
// A non-finite value sets finite to false and the error fields to infinity.
// Top-1 keeps the lowest index on a tie. The margin is reference top-1 minus
// reference top-2. A zero margin does not hide a top-1 mismatch.
LogitStats compare_logits(const float* got, const float* reference, int vocab);

}  // namespace gpt2
