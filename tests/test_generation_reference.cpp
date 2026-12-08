#include "gpt2/generation_reference.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::cerr << "CHECK failed: " << #condition << " at " << __FILE__ << ":"         \
                << __LINE__ << '\n';                                                     \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

void append_bytes(std::vector<char>& out, const void* data, std::size_t size) {
  const char* bytes = static_cast<const char*>(data);
  out.insert(out.end(), bytes, bytes + size);
}

void append_i32(std::vector<char>& out, std::int32_t value) { append_bytes(out, &value, 4); }

void append_text(std::vector<char>& out, const std::string& text, int width) {
  std::string field(static_cast<std::size_t>(width), '\0');
  const std::size_t count = text.size() < static_cast<std::size_t>(width) ? text.size() : static_cast<std::size_t>(width);
  std::memcpy(&field[0], text.data(), count);
  append_bytes(out, field.data(), static_cast<std::size_t>(width));
}

std::vector<char> sample_file() {
  std::vector<char> out;
  const char magic[8] = {'G', 'P', 'T', '2', 'G', 'E', 'N', '2'};
  append_bytes(out, magic, 8);
  append_i32(out, 1);
  append_i32(out, 4);
  append_text(out, "607a30d783dfa663caf39e06633721c8d4cfcd7e", 40);
  append_text(out, "openai-community/gpt2", 64);
  append_text(out, "3.11.2", 32);
  append_text(out, "2.7.1", 32);
  append_text(out, "4.51.3", 32);
  append_i32(out, 1);
  append_i32(out, 1);
  const float uncached = 0.f;
  append_bytes(out, &uncached, 4);
  append_text(out, "tiny", 32);
  append_text(out, "tiny prompt", 96);
  append_i32(out, 1);
  append_i32(out, 2);
  append_i32(out, 1);
  append_i32(out, 1);
  append_i32(out, 3);
  append_i32(out, 1);
  append_i32(out, 1);
  append_i32(out, 0);
  append_text(out, "max_tokens", 16);
  const std::int32_t prompt[] = {0, 1};
  const std::int32_t generated[] = {2};
  const float logits[] = {0.f, 1.f, 3.f, 3.f};
  append_bytes(out, prompt, sizeof(prompt));
  append_bytes(out, generated, sizeof(generated));
  append_bytes(out, logits, sizeof(logits));
  return out;
}

void write_file(const std::string& path, const std::vector<char>& bytes) {
  std::ofstream output(path, std::ios::binary);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

int main() {
  const std::string path = "generation_reference_sample.bin";
  write_file(path, sample_file());
  const gpt2::GenerationReference file = gpt2::load_generation_reference(path);
  CHECK(file.version == 1);
  CHECK(file.vocab == 4);
  CHECK(file.revision == "607a30d783dfa663caf39e06633721c8d4cfcd7e");
  CHECK(file.cases.size() == 1);
  CHECK(file.cases[0].id == "tiny");
  CHECK(file.cases[0].prompt_len == 2);
  CHECK(file.cases[0].generated.size() == 1);
  CHECK(file.cases[0].generated[0] == 2);
  CHECK(file.cases[0].position_mode == 0);

  const float got[] = {0.f, 1.f, 3.f, 2.5f};
  const gpt2::LogitStats stats = gpt2::compare_logits(got, file.cases[0].logits.data(), 4);
  CHECK(stats.finite);
  CHECK(stats.top1_ref == 2);
  CHECK(stats.top1_got == 2);
  CHECK(stats.top1_match);
  CHECK(stats.top1_margin == 0.0);
  CHECK(stats.max_abs == 0.5);
  CHECK(stats.count == 4);

  float bad[] = {0.f, 1.f, 3.f, std::numeric_limits<float>::quiet_NaN()};
  const gpt2::LogitStats nan_stats = gpt2::compare_logits(bad, file.cases[0].logits.data(), 4);
  CHECK(!nan_stats.finite);
  CHECK(nan_stats.max_abs == std::numeric_limits<double>::infinity());

  std::vector<char> truncated = sample_file();
  truncated.resize(truncated.size() / 2);
  write_file(path, truncated);
  bool rejected = false;
  try {
    gpt2::load_generation_reference(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);

  std::vector<char> extra = sample_file();
  extra.push_back('x');
  write_file(path, extra);
  rejected = false;
  try {
    gpt2::load_generation_reference(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);

  std::vector<char> bad_magic = sample_file();
  bad_magic[0] = 'X';
  write_file(path, bad_magic);
  rejected = false;
  try {
    gpt2::load_generation_reference(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);

  std::vector<char> bad_id = sample_file();
  // The last prompt id sits just before the generated token. Flip a prompt id to 9.
  // Layout ends with 4 floats and 1 generated int and 2 prompt ints.
  const std::size_t prompt_id = bad_id.size() - sizeof(float) * 4 - sizeof(std::int32_t) * 2;
  bad_id[prompt_id] = 9;
  write_file(path, bad_id);
  rejected = false;
  try {
    gpt2::load_generation_reference(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);

  if (g_failures != 0) {
    std::cerr << g_failures << " generation reference checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_generation_reference passed\n";
  return 0;
}
