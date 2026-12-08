#include "gpt2/generation_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gpt2 {
namespace {

constexpr char kMagic[8] = {'G', 'P', 'T', '2', 'G', 'E', 'N', '2'};

void fail(const std::string& message) { throw std::runtime_error(message); }

template <typename T>
T read_pod(std::istream& input, const char* what) {
  T value{};
  input.read(reinterpret_cast<char*>(&value), static_cast<std::streamsize>(sizeof(T)));
  if (!input) {
    fail(std::string("generation reference ended early while reading ") + what);
  }
  return value;
}

std::string read_text(std::istream& input, int bytes, const char* what) {
  std::string raw(static_cast<std::size_t>(bytes), '\0');
  input.read(&raw[0], bytes);
  if (!input) {
    fail(std::string("generation reference ended early while reading ") + what);
  }
  const std::size_t end = raw.find('\0');
  if (end != std::string::npos) {
    raw.resize(end);
  }
  return raw;
}

void require_id(std::int32_t token, int vocab, const std::string& where) {
  if (token < 0 || token >= vocab) {
    fail(where + " token id is outside the vocabulary");
  }
}

int top_excluding(const float* row, int vocab, const int* excluded, int excluded_count) {
  int best = -1;
  for (int id = 0; id < vocab; ++id) {
    bool skip = false;
    for (int index = 0; index < excluded_count; ++index) {
      if (excluded[index] == id) {
        skip = true;
      }
    }
    if (skip) {
      continue;
    }
    if (best < 0 || row[id] > row[best]) {
      best = id;
    }
  }
  return best;
}

}  // namespace

GenerationReference load_generation_reference(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    fail("could not open generation reference " + path);
  }
  char magic[8];
  input.read(magic, 8);
  if (!input || std::memcmp(magic, kMagic, 8) != 0) {
    fail("generation reference magic is wrong");
  }
  GenerationReference file;
  file.version = read_pod<std::int32_t>(input, "version");
  file.vocab = read_pod<std::int32_t>(input, "vocab");
  if (file.version != 1) {
    fail("generation reference version is not 1");
  }
  if (file.vocab < 1) {
    fail("generation reference vocabulary is empty");
  }
  file.revision = read_text(input, 40, "revision");
  file.model_id = read_text(input, 64, "model id");
  file.python_version = read_text(input, 32, "python");
  file.torch_version = read_text(input, 32, "torch");
  file.transformers_version = read_text(input, 32, "transformers");
  const int ncases = read_pod<std::int32_t>(input, "case count");
  file.hf_uncached_checks = read_pod<std::int32_t>(input, "uncached checks");
  file.hf_uncached_max_abs = read_pod<float>(input, "uncached error");
  if (ncases < 1 || file.hf_uncached_checks < 0 || !std::isfinite(file.hf_uncached_max_abs)) {
    fail("generation reference header is invalid");
  }
  file.cases.reserve(static_cast<std::size_t>(ncases));
  for (int index = 0; index < ncases; ++index) {
    GenerationCase item;
    item.id = read_text(input, 32, "case id");
    item.prompt_text = read_text(input, 96, "prompt text");
    item.batch = read_pod<std::int32_t>(input, "batch");
    item.prompt_len = read_pod<std::int32_t>(input, "prompt length");
    item.gen_len = read_pod<std::int32_t>(input, "generated length");
    item.max_new = read_pod<std::int32_t>(input, "max new tokens");
    item.eos_id = read_pod<std::int32_t>(input, "eos");
    item.stop_on_eos = read_pod<std::int32_t>(input, "stop on eos");
    item.quick = read_pod<std::int32_t>(input, "quick");
    item.position_mode = read_pod<std::int32_t>(input, "position mode");
    item.stop_reason = read_text(input, 16, "stop reason");
    if (item.id.empty() || item.batch < 1 || item.prompt_len < 1 || item.gen_len < 0 ||
        item.max_new < 0 || item.gen_len > item.max_new || item.position_mode != 0 ||
        (item.quick != 0 && item.quick != 1) ||
        (item.stop_on_eos != 0 && item.stop_on_eos != 1) ||
        (item.stop_reason != "max_tokens" && item.stop_reason != "eos") ||
        (item.max_new == 0 && item.gen_len != 0)) {
      fail("generation reference case " + item.id + " has an invalid header");
    }
    require_id(item.eos_id, file.vocab, item.id + " eos");
    const std::int64_t prompt_count =
        static_cast<std::int64_t>(item.batch) * item.prompt_len;
    const std::int64_t gen_count = static_cast<std::int64_t>(item.batch) * item.gen_len;
    item.prompt.resize(static_cast<std::size_t>(prompt_count));
    input.read(reinterpret_cast<char*>(item.prompt.data()),
               static_cast<std::streamsize>(prompt_count * static_cast<std::int64_t>(sizeof(std::int32_t))));
    if (gen_count > 0) {
      item.generated.resize(static_cast<std::size_t>(gen_count));
      input.read(reinterpret_cast<char*>(item.generated.data()),
                 static_cast<std::streamsize>(gen_count * static_cast<std::int64_t>(sizeof(std::int32_t))));
    }
    const std::int64_t logit_count = gen_count * file.vocab;
    if (logit_count > 0) {
      item.logits.resize(static_cast<std::size_t>(logit_count));
      input.read(reinterpret_cast<char*>(item.logits.data()),
                 static_cast<std::streamsize>(logit_count * static_cast<std::int64_t>(sizeof(float))));
    }
    if (!input) {
      fail("generation reference case " + item.id + " is truncated");
    }
    for (std::int32_t token : item.prompt) {
      require_id(token, file.vocab, item.id + " prompt");
    }
    for (std::int32_t token : item.generated) {
      require_id(token, file.vocab, item.id + " generated");
    }
    for (float value : item.logits) {
      if (!std::isfinite(value)) {
        fail("generation reference case " + item.id + " has a non-finite logit");
      }
    }
    file.cases.push_back(std::move(item));
  }
  char extra = 0;
  input.read(&extra, 1);
  if (input.gcount() != 0) {
    fail("generation reference has trailing bytes");
  }
  return file;
}

LogitStats compare_logits(const float* got, const float* reference, int vocab) {
  LogitStats stats;
  if (got == nullptr || reference == nullptr || vocab < 1) {
    stats.finite = false;
    stats.max_abs = std::numeric_limits<double>::infinity();
    stats.max_rel = std::numeric_limits<double>::infinity();
    stats.rmse = std::numeric_limits<double>::infinity();
    return stats;
  }
  double sum_abs = 0.0;
  double sum_sq = 0.0;
  for (int id = 0; id < vocab; ++id) {
    if (!std::isfinite(got[id]) || !std::isfinite(reference[id])) {
      stats.finite = false;
      stats.max_abs = std::numeric_limits<double>::infinity();
      stats.max_rel = std::numeric_limits<double>::infinity();
      stats.rmse = std::numeric_limits<double>::infinity();
      stats.top1_match = false;
      return stats;
    }
    const double absolute =
        std::fabs(static_cast<double>(got[id]) - static_cast<double>(reference[id]));
    const double denom = std::max(std::fabs(static_cast<double>(reference[id])), 1.0);
    stats.max_abs = std::max(stats.max_abs, absolute);
    stats.max_rel = std::max(stats.max_rel, absolute / denom);
    sum_abs += absolute;
    sum_sq += absolute * absolute;
    ++stats.count;
  }
  stats.mean_abs = sum_abs / stats.count;
  stats.rmse = std::sqrt(sum_sq / stats.count);
  int excluded_ref[5] = {};
  int excluded_got[5] = {};
  stats.top1_ref = top_excluding(reference, vocab, excluded_ref, 0);
  stats.top1_got = top_excluding(got, vocab, excluded_got, 0);
  stats.top1_match = stats.top1_ref == stats.top1_got;
  excluded_ref[0] = stats.top1_ref;
  if (vocab == 1) {
    stats.top1_margin = 0.0;
  } else {
    const int second = top_excluding(reference, vocab, excluded_ref, 1);
    stats.top1_margin = static_cast<double>(reference[stats.top1_ref]) -
                        static_cast<double>(reference[second]);
  }
  int overlap = 0;
  const int ranks = vocab < 5 ? vocab : 5;
  int got_ids[5] = {};
  int ref_ids[5] = {};
  for (int rank = 0; rank < ranks; ++rank) {
    ref_ids[rank] = top_excluding(reference, vocab, excluded_ref, rank);
    got_ids[rank] = top_excluding(got, vocab, excluded_got, rank);
    excluded_ref[rank] = ref_ids[rank];
    excluded_got[rank] = got_ids[rank];
  }
  for (int left = 0; left < ranks; ++left) {
    for (int right = 0; right < ranks; ++right) {
      if (got_ids[left] == ref_ids[right]) {
        ++overlap;
      }
    }
  }
  stats.top5_overlap = overlap;
  return stats;
}

}  // namespace gpt2
