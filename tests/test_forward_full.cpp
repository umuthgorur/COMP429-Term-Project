#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Opt-in comparison against tests/fixtures/forward/pretrained.bin.
// Local CPU vs Hugging Face on these short sequences measured
// max_abs 1.91e-3, mean_abs 7.11e-4, rmse 8.77e-4, max_rel 2.48e-5
// with denominator max(|reference|, 1). The limits below leave margin for
// the CUDA matmul and were fixed before any VALAR run.

namespace {

constexpr double kAbsTol = 5e-3;
constexpr double kRelTol = 1e-3;
constexpr double kMeanTol = 2e-3;
constexpr double kRmseTol = 2e-3;

void usage() {
  std::cerr << "usage: gpt2_test_forward_full --weights DIR --reference FILE "
               "[--device cpu|cuda] [--cuda-device N]\n";
}

struct Case {
  int batch = 0;
  int seq = 0;
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

std::vector<Case> read_reference(const std::string& path, int& vocab, std::string& revision) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("could not open forward reference " + path);
  }
  char magic[8];
  input.read(magic, 8);
  if (std::string(magic, 8) != "GPT2FWD1") {
    throw std::runtime_error("forward reference magic is wrong");
  }
  std::int32_t version = 0;
  std::int32_t ncases = 0;
  std::int32_t vocab_i = 0;
  input.read(reinterpret_cast<char*>(&version), 4);
  input.read(reinterpret_cast<char*>(&ncases), 4);
  input.read(reinterpret_cast<char*>(&vocab_i), 4);
  char revision_bytes[40];
  input.read(revision_bytes, 40);
  if (!input || version != 1 || ncases < 1) {
    throw std::runtime_error("forward reference header is invalid");
  }
  vocab = vocab_i;
  revision.assign(revision_bytes, revision_bytes + 40);
  while (!revision.empty() && revision.back() == '\0') {
    revision.pop_back();
  }
  std::vector<Case> cases;
  for (int index = 0; index < ncases; ++index) {
    Case item;
    input.read(reinterpret_cast<char*>(&item.batch), 4);
    input.read(reinterpret_cast<char*>(&item.seq), 4);
    if (!input || item.batch < 1 || item.seq < 1) {
      throw std::runtime_error("forward reference case is invalid");
    }
    item.tokens.resize(static_cast<std::size_t>(item.batch * item.seq));
    input.read(reinterpret_cast<char*>(item.tokens.data()),
               static_cast<std::streamsize>(item.tokens.size() * sizeof(std::int32_t)));
    item.logits.resize(static_cast<std::size_t>(item.batch * item.seq * vocab));
    input.read(reinterpret_cast<char*>(item.logits.data()),
               static_cast<std::streamsize>(item.logits.size() * sizeof(float)));
    if (!input) {
      throw std::runtime_error("forward reference ended early");
    }
    cases.push_back(std::move(item));
  }
  return cases;
}

int top1(const std::vector<float>& logits, int offset, int vocab) {
  int best = 0;
  float best_value = logits[static_cast<std::size_t>(offset)];
  for (int id = 1; id < vocab; ++id) {
    const float value = logits[static_cast<std::size_t>(offset + id)];
    if (value > best_value || (value == best_value && id < best)) {
      best = id;
      best_value = value;
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights;
  std::string reference;
  std::string device_text = "cpu";
  int cuda_device = 0;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      auto value = [&]() {
        if (index + 1 >= argc) {
          throw std::invalid_argument("missing value");
        }
        return std::string(argv[++index]);
      };
      if (argument == "--weights") {
        weights = value();
      } else if (argument == "--reference") {
        reference = value();
      } else if (argument == "--device") {
        device_text = value();
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(value());
      } else {
        usage();
        return 2;
      }
    }
    if (weights.empty() || reference.empty() || (device_text != "cpu" && device_text != "cuda")) {
      usage();
      return 2;
    }
    int vocab = 0;
    std::string revision;
    const std::vector<Case> cases = read_reference(reference, vocab, revision);
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    gpt2::ParallelContext parallel(1, 0, cuda_device);
    if (device == gpt2::Device::CUDA) {
      parallel.bind_device();
    }
    gpt2::GPT2Model model(gpt2::ModelConfig::gpt2_small());
    const gpt2::LoadReport report = gpt2::WeightLoader(weights).load(model, parallel, device);
    if (report.parameter_count != 124439808) {
      throw std::runtime_error("unexpected parameter count");
    }
    if (vocab != model.config().vocab_size) {
      throw std::runtime_error("reference vocabulary does not match the model");
    }
    std::cout << "source_revision " << report.source_revision << '\n';
    std::cout << "reference_revision " << revision << '\n';
    bool failed = false;
    for (std::size_t index = 0; index < cases.size(); ++index) {
      const Case& item = cases[index];
      gpt2::Tensor ids(gpt2::Shape{item.batch, item.seq}, gpt2::DType::INT32, gpt2::Device::CPU);
      ids.copy_from_host(item.tokens.data(), item.tokens.size() * sizeof(std::int32_t));
      gpt2::Tensor logits(gpt2::Shape{item.batch, item.seq, vocab}, gpt2::DType::FP32, device);
      model.forward(parallel, ids, nullptr, logits);
      std::vector<float> got(static_cast<std::size_t>(logits.numel()));
      logits.copy_to_host(got.data(), logits.nbytes());
      double max_abs = 0.0;
      double sum_abs = 0.0;
      double max_rel = 0.0;
      double sum_sq = 0.0;
      bool finite = true;
      for (std::size_t element = 0; element < got.size(); ++element) {
        if (!std::isfinite(got[element]) || !std::isfinite(item.logits[element])) {
          finite = false;
        }
        const double absolute =
            std::fabs(static_cast<double>(got[element]) - static_cast<double>(item.logits[element]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(item.logits[element])));
        max_abs = std::max(max_abs, absolute);
        max_rel = std::max(max_rel, absolute / denom);
        sum_abs += absolute;
        sum_sq += absolute * absolute;
      }
      const double mean_abs = sum_abs / static_cast<double>(got.size());
      const double rmse = std::sqrt(sum_sq / static_cast<double>(got.size()));
      std::cout << "case " << index << " batch " << item.batch << " seq " << item.seq
                << " max_abs " << max_abs << " mean_abs " << mean_abs << " max_rel " << max_rel
                << " rmse " << rmse << '\n';
      bool top_ok = true;
      for (int row = 0; row < item.batch; ++row) {
        const int last = (row * item.seq + item.seq - 1) * vocab;
        const int got_top = top1(got, last, vocab);
        const int ref_top = top1(item.logits, last, vocab);
        std::cout << "  batch " << row << " top1_got " << got_top << " logit "
                  << got[static_cast<std::size_t>(last + got_top)] << " top1_ref " << ref_top
                  << " logit " << item.logits[static_cast<std::size_t>(last + ref_top)] << '\n';
        if (got_top != ref_top) {
          top_ok = false;
        }
      }
      if (!finite || max_abs > kAbsTol || max_rel > kRelTol || mean_abs > kMeanTol || rmse > kRmseTol ||
          !top_ok) {
        failed = true;
      }
    }
    if (failed) {
      std::cerr << "pretrained forward comparison exceeded a tolerance or disagreed on top-1\n";
      return 1;
    }
    std::cout << "gpt2_test_forward_full passed on " << device_text << '\n';
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_forward_full: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
