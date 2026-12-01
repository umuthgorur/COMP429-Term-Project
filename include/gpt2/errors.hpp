#pragma once

#include <stdexcept>
#include <string>

namespace gpt2 {

// Thrown when a later phase is called before it is implemented.
// This is a hard failure on purpose: unfinished paths must not look successful.
class NotImplemented : public std::logic_error {
 public:
  NotImplemented(int phase, const char* symbol)
      : std::logic_error(std::string("Phase ") + std::to_string(phase) + ": " +
                         symbol + " is not implemented"),
        phase_(phase) {}

  int phase() const noexcept { return phase_; }

 private:
  int phase_;
};

}  // namespace gpt2
