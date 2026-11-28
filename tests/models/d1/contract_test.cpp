#include <cmath>
#include <iostream>
#include <stdexcept>

#include "src/models/d1/model.hpp"
namespace d = gufo::models::d1;
void Require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}
int main() {
  try {
    d::Question q;
    q.type = "noul";
    q.temperature = 2;
    q.readout = {{0, 2}, {1}};
    const float logits[] = {0, 2, 4};
    auto yes = d::ReadAnswer(q, logits);
    Require(
        std::abs(yes.member_double("noul") - 1 / (1 + std::exp(-1.0))) < 1e-12,
        "yes forms must max-pool before temperature scaling");
    q.type = "choice";
    q.labels = {"left", "right"};
    auto choice = d::ReadAnswer(q, logits);
    Require(choice.member_str("choice") == "left", "choice argmax");
    q.type = "score";
    q.labels = {"low", "middle", "high"};
    q.temperature = 1;
    q.readout = {{0}, {1}, {2}};
    const float ordinal[] = {std::log(0.40F), std::log(0.35F), std::log(0.25F)};
    auto score = d::ReadAnswer(q, ordinal);
    Require(score.member_size("score") == 1,
            "score must select median, not argmax");
    q.temperature = 0;
    bool rejected = false;
    try {
      (void)d::ReadAnswer(q, ordinal);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "zero temperature accepted");
    std::cout << "PASS d1 text readout contracts\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
