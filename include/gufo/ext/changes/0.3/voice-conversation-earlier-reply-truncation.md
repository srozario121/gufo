# Voice conversation truncation of an earlier reply

Voice conversations (`src/ext/asr.hpp`):
- `VoiceConversation::TruncateEarlierReply(later, samples, error)` keeps the
  first `samples` (24 kHz) of an earlier reply's speech in the context, as
  `TruncateReply` does for the last reply. `later` counts the in-band replies
  (Respond without `Settings::out_of_band`) that began after it. Gufo calls it
  when a realtime client truncates a reply after the next turn's reply began,
  as a client that learns how much was heard only once playback stopped does.
  `TruncateReply` still serves the latest reply.
- The default fails, and the client gets an error event, as it did before for
  any reply but the latest.

Existing conversations keep compiling and behave as before. They must be
rebuilt against the new header.
