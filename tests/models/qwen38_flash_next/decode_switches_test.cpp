// GUFO_DISABLE_DECODE_GRAPHS / GUFO_DISABLE_DECODE_OVERLAP /
// GUFO_DISABLE_WIDE16 (decode_switches.hpp): unset, empty and "0" are off, "1"
// is on, any other value is refused by name, and the startup line states what
// took effect.
#include "src/models/qwen38_flash_next/decode_switches.hpp"

#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <string>

namespace q = gufo::models::qwen38_flash_next;

namespace {

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAILED: " << what << "\n";
    ++failures;
  }
}

bool Has(const std::string& s, const std::string& part) {
  return s.find(part) != std::string::npos;
}

void TestParse() {
  using q::ParseDecodeSwitch;
  Expect(ParseDecodeSwitch(nullptr) == false, "unset is off");
  Expect(ParseDecodeSwitch("") == false, "empty is off");
  Expect(ParseDecodeSwitch("0") == false, "\"0\" is off");
  Expect(ParseDecodeSwitch("1") == true, "\"1\" is on");
  for (const char* garbage : {"2", "yes", "on", "true", "01", "1 ", " 1", "-1"})
    Expect(!ParseDecodeSwitch(garbage).has_value(),
           std::string("\"") + garbage + "\" is refused");
}

void Set(const char* name, const char* value) {
  if (value == nullptr)
    unsetenv(name);
  else
    setenv(name, value, 1);
}

void TestEnvironment() {
  const char* graphs = q::kDisableDecodeGraphsEnv;
  const char* overlap = q::kDisableDecodeOverlapEnv;
  Expect(std::string(graphs) == "GUFO_DISABLE_DECODE_GRAPHS" &&
             std::string(overlap) == "GUFO_DISABLE_DECODE_OVERLAP",
         "the switch names");
  struct Case {
    const char* graphs;
    const char* overlap;
    bool ok, disable_graphs, disable_overlap;
  };
  for (const Case& c :
       {Case{nullptr, nullptr, true, false, false},
        Case{"0", "0", true, false, false},
        Case{"1", nullptr, true, true, false},
        Case{nullptr, "1", true, false, true}, Case{"1", "1", true, true, true},
        Case{"", "0", true, false, false},
        Case{"yes", nullptr, false, false, false},
        Case{"0", "on", false, false, false}}) {
    Set(graphs, c.graphs);
    Set(overlap, c.overlap);
    const std::string label = std::string("graphs=") +
                              (c.graphs ? c.graphs : "<unset>") +
                              " overlap=" + (c.overlap ? c.overlap : "<unset>");
    // A refused value leaves the previous switches untouched.
    q::DecodeSwitches s{.disable_graphs = true, .disable_overlap = true};
    std::string error;
    const bool ok = q::DecodeSwitchesFromEnvironment(&s, &error);
    Expect(ok == c.ok, label + ": accepted as expected");
    if (ok) {
      Expect(s.disable_graphs == c.disable_graphs &&
                 s.disable_overlap == c.disable_overlap,
             label + ": parsed switches");
      Expect(error.empty(), label + ": no error");
    } else {
      Expect(s.disable_graphs && s.disable_overlap,
             label + ": switches unchanged on refusal");
      const bool graphs_bad = !q::ParseDecodeSwitch(c.graphs).has_value();
      Expect(Has(error, graphs_bad ? graphs : overlap),
             label + ": the error names the refused switch: " + error);
    }
  }
  unsetenv(graphs);
  unsetenv(overlap);
}

// GUFO_DISABLE_WIDE16 parses independently of the other two, and a refused
// value names it.
void TestWide16() {
  const char* wide16 = q::kDisableWide16Env;
  Expect(std::string(wide16) == "GUFO_DISABLE_WIDE16", "the wide16 name");
  unsetenv(q::kDisableDecodeGraphsEnv);
  unsetenv(q::kDisableDecodeOverlapEnv);
  struct Case {
    const char* value;
    bool ok, disable;
  };
  for (const Case& c : {Case{nullptr, true, false}, Case{"", true, false},
                        Case{"0", true, false}, Case{"1", true, true},
                        Case{"true", false, false}, Case{"16", false, false}}) {
    Set(wide16, c.value);
    const std::string label =
        std::string("wide16=") + (c.value ? c.value : "<unset>");
    q::DecodeSwitches s{.disable_graphs = true,
                        .disable_overlap = true,
                        .disable_wide16 = !c.disable};
    std::string error;
    const bool ok = q::DecodeSwitchesFromEnvironment(&s, &error);
    Expect(ok == c.ok, label + ": accepted as expected");
    if (ok) {
      Expect(s.disable_wide16 == c.disable && !s.disable_graphs &&
                 !s.disable_overlap,
             label + ": parsed switches");
    } else {
      Expect(s.disable_graphs && s.disable_overlap &&
                 s.disable_wide16 == !c.disable,
             label + ": switches unchanged on refusal");
      Expect(Has(error, wide16), label + ": the error names it: " + error);
    }
  }
  unsetenv(wide16);
}

void TestLine() {
  const auto off = q::DecodeSwitchesLine({}, true, true);
  Expect(off.rfind("[decode-switches] ", 0) == 0, "the line's tag");
  Expect(Has(off, "GUFO_DISABLE_DECODE_GRAPHS=0") &&
             Has(off, "GUFO_DISABLE_DECODE_OVERLAP=0") &&
             Has(off, "use graphs") && Has(off, "calibrated on, used on") &&
             Has(off, "GUFO_DISABLE_WIDE16=0") && Has(off, "one Forward pass"),
         "all off: " + off);
  Expect(off.find('\n') == std::string::npos, "one line");
  const auto on = q::DecodeSwitchesLine(
      {.disable_graphs = true, .disable_overlap = true, .disable_wide16 = true},
      true, false);
  Expect(Has(on, "GUFO_DISABLE_DECODE_GRAPHS=1") &&
             Has(on, "GUFO_DISABLE_DECODE_OVERLAP=1") &&
             Has(on, "run eagerly") && Has(on, "calibrated on, used off") &&
             Has(on, "GUFO_DISABLE_WIDE16=1") && Has(on, "runs ForwardWide"),
         "all on: " + on);
  Expect(on.find('\n') == std::string::npos, "one line, all on");
}

}  // namespace

int main() {
  TestParse();
  TestEnvironment();
  TestWide16();
  TestLine();
  if (failures != 0) {
    std::cerr << failures << " decode switch check(s) failed\n";
    return 1;
  }
  std::cout << "PASS: decode switches\n";
  return 0;
}
