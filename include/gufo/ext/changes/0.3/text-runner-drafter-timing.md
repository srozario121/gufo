# Text runner drafter timing

Text (`src/ext/text.hpp`): a runner can report the host wall time of a decode
step's drafting and of its target verification passes over drafted tokens.
- `TextDecodeStep::draft_ms`, `TextDecodeStep::verify_ms`: milliseconds.
- `TextDecodeStep::drafter`: the drafter's name (for example `mtp` or
  `dflash2`); empty when the step reports no timing. The host sums the times
  of the steps that name a drafter and, for a request with speculative rounds,
  adds `draft_ms`, `verify_ms` and `drafter` to the generation log line.

Compatibility: additive. The fields default to zero and empty, a runner that
sets none changes no output, and existing extensions build unchanged.
