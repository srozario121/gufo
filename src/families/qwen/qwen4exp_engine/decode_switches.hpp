#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DECODE_SWITCHES_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DECODE_SWITCHES_HPP_

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace gufo::models::qwen4exp {

/// Diagnostic switches for the target passes of at most eight rows (decode
/// and verification), read once when the executor is created
/// (srozario121/gufo_mtp_continuous_learning item 94.10), by a model whose
/// traits read them (ModelTraits::reads_decode_switches; Flash-Next). Unset
/// or "0", or for any other model, the executor takes the same path and
/// queues the same launches as without them.
///
/// GUFO_DISABLE_DECODE_GRAPHS=1: those passes, and 9-16-row Forward
/// verifications, run eagerly every time; none is captured or replayed. MTP
/// draft-head graphs are unchanged.
/// GUFO_DISABLE_DECODE_OVERLAP=1: the 1-8-row shared expert stays on the main
/// stream (no side-stream fork inside a capture). Create still calibrates the
/// overlap, so startup runs the same passes; only the chosen layout is forced
/// serial. Wide and prefill passes, never captured, keep their overlap.
/// GUFO_DISABLE_WIDE16=1: verification chains of 9-16 rows go back to
/// today's route (item 94, the 9-row jump): Executor::ForwardWide, eager,
/// with the eight-row Forward width; Forward then takes at most eight
/// verification rows and allocates its scratch for eight. Unset or "0",
/// Forward verifies up to 16 rows in one pass (Executor::kWide16Rows).
struct DecodeSwitches {
  bool disable_graphs{false};
  bool disable_overlap{false};
  bool disable_wide16{false};
};

inline constexpr const char* kDisableDecodeGraphsEnv =
    "GUFO_DISABLE_DECODE_GRAPHS";
inline constexpr const char* kDisableDecodeOverlapEnv =
    "GUFO_DISABLE_DECODE_OVERLAP";
inline constexpr const char* kDisableWide16Env = "GUFO_DISABLE_WIDE16";

/// Unset, empty or "0" is off and "1" is on. Any other value is refused
/// (nullopt): a mistyped switch must not run silently as the control.
[[nodiscard]] inline std::optional<bool> ParseDecodeSwitch(
    const char* value) noexcept {
  if (value == nullptr)
    return false;
  const std::string_view text{value};
  if (text.empty() || text == "0")
    return false;
  if (text == "1")
    return true;
  return std::nullopt;
}

/// Reads every switch. On a refused value returns false and names it in
/// *error; *switches is then unchanged.
[[nodiscard]] inline bool DecodeSwitchesFromEnvironment(
    DecodeSwitches* switches, std::string* error) {
  const auto graphs = ParseDecodeSwitch(std::getenv(kDisableDecodeGraphsEnv));
  const auto overlap = ParseDecodeSwitch(std::getenv(kDisableDecodeOverlapEnv));
  const auto wide16 = ParseDecodeSwitch(std::getenv(kDisableWide16Env));
  const char* refused = !graphs    ? kDisableDecodeGraphsEnv
                        : !overlap ? kDisableDecodeOverlapEnv
                        : !wide16  ? kDisableWide16Env
                                   : nullptr;
  if (refused != nullptr) {
    if (error != nullptr)
      *error = std::string(refused) + " must be unset, \"0\" or \"1\"";
    return false;
  }
  *switches = {.disable_graphs = *graphs,
               .disable_overlap = *overlap,
               .disable_wide16 = *wide16};
  return true;
}

/// The one startup line that shows which switches took effect. `calibrated`
/// is the overlap layout CalibrateDecodeOverlap chose, `overlap` the one the
/// executor uses.
[[nodiscard]] inline std::string DecodeSwitchesLine(
    const DecodeSwitches& switches, bool calibrated, bool overlap) {
  std::string line = "[decode-switches] ";
  line += kDisableDecodeGraphsEnv;
  line += switches.disable_graphs ? "=1 (1-8-row target passes run eagerly), "
                                  : "=0 (1-8-row target passes use graphs), ";
  line += kDisableDecodeOverlapEnv;
  line += switches.disable_overlap ? "=1" : "=0";
  line += " (shared-expert overlap calibrated ";
  line += calibrated ? "on" : "off";
  line += ", used ";
  line += overlap ? "on" : "off";
  line += "), ";
  line += kDisableWide16Env;
  line += switches.disable_wide16
              ? "=1 (9-16-row verification runs ForwardWide)"
              : "=0 (9-16-row verification runs in one Forward pass)";
  return line;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DECODE_SWITCHES_HPP_
