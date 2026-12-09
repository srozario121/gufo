#include "src/serving/audio/voice_chain.hpp"

#include <gufo/http_client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "gufo/ext/tts.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/tts_service.hpp"

namespace gufo::server {
namespace {

constexpr std::uint32_t kOutputRate = 24000;
constexpr std::uint32_t kAsrRate = 16000;
// An error body kept from a failed HTTP response.
constexpr std::size_t kErrorBodyBytes = 64U << 10;
// The most a reply's event stream may carry.
constexpr std::uint64_t kStreamBytes = 256ULL << 20;

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

double Milliseconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - since)
      .count();
}

// Markup the chat model writes that a voice should not read aloud.
std::string Speakable(std::string_view sentence) {
  std::string text;
  text.reserve(sentence.size());
  for (const char c : sentence)
    if (c != '*' && c != '#' && c != '`')
      text += c;
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return {};
  text = text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
  const bool words = std::ranges::any_of(text, [](char c) {
    const auto byte = static_cast<unsigned char>(c);
    return byte >= 0x80 || (byte >= '0' && byte <= '9') ||
           ((byte | 0x20) >= 'a' && (byte | 0x20) <= 'z');
  });
  return words ? text : std::string();
}

ChainMessage Message(std::string role, std::string content,
                     std::string tool_call_id = {}) {
  ChainMessage message;
  message.role = std::move(role);
  message.content = std::move(content);
  message.tool_call_id = std::move(tool_call_id);
  return message;
}

// One spoken sentence of a reply: its bytes in the reply text and its
// samples in the reply audio.
struct Spoken {
  std::size_t text_end{}, sample_begin{}, sample_end{};
};

class ChainConversation final : public VoiceConversation {
public:
  ChainConversation(ChainParts parts, std::uint32_t rate)
      : parts_(std::move(parts)), rate_(rate) {}

  bool Configure(const Settings& settings, std::string* error) override {
    return ValidTools(settings.tools, error);
  }

  bool AppendAudio(std::span<const float> samples,
                   std::string* error) override {
    (void)error;
    audio_.insert(audio_.end(), samples.begin(), samples.end());
    open_ = true;
    return true;
  }

  bool CommitAudio(std::size_t* samples, std::string* error) override {
    if (samples != nullptr)
      *samples = audio_.size();
    open_ = false;
    if (audio_.empty())
      return false;
    std::vector<float> pcm;
    try {
      pcm = rate_ == kAsrRate
                ? std::move(audio_)
                : ResampleMono(AudioBuffer{.sample_rate = rate_,
                                           .channels = 1,
                                           .samples = std::move(audio_)},
                               kAsrRate);
    } catch (const std::exception& e) {
      audio_.clear();
      SetError(error, e.what());
      return false;
    }
    audio_.clear();
    std::string text;
    if (!parts_.transcriber->Transcribe(pcm, &text, error))
      return false;
    // A turn with no words is an empty turn: nothing to answer.
    if (Speakable(text).empty())
      return false;
    history_.push_back(Message("user", std::move(text)));
    return true;
  }

  bool ClearAudio(std::string* error) override {
    (void)error;
    audio_.clear();
    open_ = false;
    return true;
  }

  bool audio_open() const override { return open_; }

  bool AddUserText(std::string_view text, std::string* error) override {
    (void)error;
    history_.push_back(Message("user", std::string(text)));
    return true;
  }

  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string* error) override {
    if (outputs.size() != pending_calls_.size()) {
      SetError(error, std::to_string(outputs.size()) + " tool outputs for " +
                          std::to_string(pending_calls_.size()) +
                          " function calls");
      return false;
    }
    for (std::size_t i = 0; i < outputs.size(); ++i)
      history_.push_back(Message("tool", outputs[i], pending_calls_[i]));
    pending_calls_.clear();
    return true;
  }

  std::vector<std::string> voices() const override {
    return parts_.synthesizer->voices();
  }

  bool supports_response_options() const override { return true; }

  bool DeleteUserTurn(std::string* error) override {
    if (history_.empty() || history_.back().role != "user") {
      SetError(error, "the latest turn is not a user turn");
      return false;
    }
    history_.pop_back();
    return true;
  }

  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string* error) override {
    // An out-of-band reply leaves the context as it was: the last reply's
    // calls, sentences and truncation stay with it.
    const bool in_band = !settings.out_of_band;
    // Every in-band reply has a number, even one that fails: the realtime
    // session counts them the same way to name the reply it truncates.
    const std::uint64_t previous = replies_begun_;
    if (in_band)
      ++replies_begun_;
    if (!ValidTools(settings.tools, error))
      return false;
    *reply = {};
    std::vector<ChainMessage> context = history_;
    // Calls the client never answered leave the context: a chat server
    // refuses tool calls without results.
    std::optional<std::size_t> dropped;
    const SpokenReply* last = FindReply(previous);
    if (!pending_calls_.empty() && last != nullptr) {
      auto& message = context[last->message];
      message.tool_calls.clear();
      if (message.content.empty()) {
        dropped = last->message;
        context.erase(context.begin() + static_cast<std::ptrdiff_t>(*dropped));
      }
    }
    if (in_band) {
      history_ = context;
      if (dropped)
        Forget(*dropped);
      pending_calls_.clear();
    }
    const auto started = std::chrono::steady_clock::now();
    ChainChatRequest request{.messages = {},
                             .tools = settings.tools,
                             .call_tools = settings.call_tools,
                             .max_tokens = settings.max_output_tokens,
                             .reasoning = settings.reasoning,
                             .seed = settings.seed};
    if (!settings.instructions.empty())
      request.messages.push_back(Message("system", settings.instructions));
    request.messages.insert(request.messages.end(), context.begin(),
                            context.end());
    if (!settings.response_instructions.empty())
      request.messages.push_back(
          Message("system", settings.response_instructions));

    bool stopped = false;
    std::string failure;
    std::vector<Spoken> spoken;
    // Text not yet spoken starts at reply->text[unspoken].
    std::size_t unspoken = 0;
    const auto cancelled = [&] {
      if (!stopped && callbacks.cancelled && callbacks.cancelled())
        stopped = true;
      return stopped;
    };
    const auto speak = [&](std::size_t end) {
      const auto text = Speakable(
          std::string_view(reply->text).substr(unspoken, end - unspoken));
      unspoken = end;
      if (text.empty())
        return true;
      Spoken sentence{.text_end = end,
                      .sample_begin = reply->audio_samples,
                      .sample_end = reply->audio_samples};
      const auto on_audio = [&](std::span<const float> samples) {
        if (cancelled())
          return false;
        if (samples.empty())
          return true;
        if (reply->first_audio_ms < 0)
          reply->first_audio_ms = Milliseconds(started);
        reply->audio_samples += samples.size();
        sentence.sample_end = reply->audio_samples;
        if (callbacks.on_audio && !callbacks.on_audio(samples))
          stopped = true;
        return !stopped;
      };
      std::string synthesis_error;
      const bool ok = parts_.synthesizer->Synthesize(
          text, settings.voice, on_audio, cancelled, &synthesis_error);
      spoken.push_back(sentence);
      if (!ok && !cancelled()) {
        failure = synthesis_error.empty() ? "speech synthesis failed"
                                          : synthesis_error;
        return false;
      }
      return !stopped;
    };
    ChainChatEvents events;
    events.cancelled = cancelled;
    events.on_reasoning = [&](std::string_view text) {
      if (cancelled())
        return false;
      reply->reasoning += text;
      if (callbacks.on_reasoning && !callbacks.on_reasoning(text))
        stopped = true;
      return !stopped;
    };
    events.on_content = [&](std::string_view text) {
      if (cancelled())
        return false;
      if (text.empty())
        return true;
      if (reply->first_text_ms < 0)
        reply->first_text_ms = Milliseconds(started);
      reply->text += text;
      if (callbacks.on_text && !callbacks.on_text(text)) {
        stopped = true;
        return false;
      }
      if (!settings.audio_output)
        return true;
      // The server keeps generating into the socket while a sentence is
      // spoken; the next chunk is read once it has been.
      while (true) {
        const auto end =
            ChainSentenceEnd(std::string_view(reply->text).substr(unspoken));
        if (end == std::string_view::npos)
          return true;
        if (!speak(unspoken + end))
          return false;
      }
    };

    ChainChatResult result;
    std::string chat_error;
    const bool ok =
        parts_.chat->Complete(request, events, &result, &chat_error);
    if (!failure.empty()) {
      SetError(error, std::move(failure));
      reply->total_ms = Milliseconds(started);
      return false;
    }
    if (!ok) {
      if (cancelled()) {
        reply->cancelled = true;
      } else {
        SetError(error, chat_error.empty() ? "chat completion failed"
                                           : std::move(chat_error));
        reply->total_ms = Milliseconds(started);
        return false;
      }
    }
    reply->cancelled = reply->cancelled || result.cancelled || cancelled();
    if (!reply->cancelled && settings.audio_output &&
        unspoken < reply->text.size()) {
      if (!speak(reply->text.size()) && !failure.empty()) {
        SetError(error, std::move(failure));
        reply->total_ms = Milliseconds(started);
        return false;
      }
      reply->cancelled = cancelled();
    }
    reply->input_tokens = result.prompt_tokens;
    reply->output_tokens = result.completion_tokens;
    reply->incomplete = result.finish_reason == "length";

    ChainMessage message = Message("assistant", reply->text);
    // An interrupted spoken reply keeps the sentences that were spoken.
    if (reply->cancelled && settings.audio_output)
      message.content.resize(spoken.empty() ? 0 : spoken.back().text_end);
    // Calls of a cancelled reply are not made.
    if (!reply->cancelled) {
      for (std::size_t i = 0; i < result.calls.size(); ++i) {
        auto call = result.calls[i];
        if (call.id.empty())
          call.id = "call_" + std::to_string(++calls_);
        if (call.arguments.empty())
          call.arguments = "{}";
        reply->calls.push_back(
            {.name = call.name, .arguments = call.arguments});
        if (in_band)
          pending_calls_.push_back(call.id);
        message.tool_calls.push_back(std::move(call));
      }
    }
    if (in_band && (!message.content.empty() || !message.tool_calls.empty())) {
      replies_.push_back({.number = replies_begun_,
                          .message = history_.size(),
                          .spoken = std::move(spoken)});
      history_.push_back(std::move(message));
    }
    reply->total_ms = Milliseconds(started);
    return true;
  }

  bool TruncateReply(std::size_t samples, std::string* error) override {
    return TruncateEarlierReply(0, samples, error);
  }

  // The user heard every sentence that started before samples: the one cut
  // off stays whole, since its words cannot be aligned to the audio. The
  // reply may be an earlier one: a client truncates the reply it was playing
  // once its playback stopped, which may be after the next turn's reply.
  bool TruncateEarlierReply(std::size_t later, std::size_t samples,
                            std::string* error) override {
    (void)error;
    if (later >= replies_begun_)
      return true;
    SpokenReply* truncated = FindReply(replies_begun_ - later);
    if (truncated == nullptr || truncated->spoken.empty())
      return true;
    const bool heard_all = samples >= truncated->spoken.back().sample_end;
    if (heard_all)
      return true;
    std::size_t keep = 0;
    for (const auto& sentence : truncated->spoken)
      if (sentence.sample_begin < samples)
        keep = sentence.text_end;
    // A reply is cut once: a second truncation keeps the first.
    truncated->spoken.clear();
    const std::size_t index = truncated->message;
    auto& message = history_[index];
    message.content.resize(std::min(keep, message.content.size()));
    const auto first = message.content.find_first_not_of(" \t\r\n");
    message.content =
        first == std::string::npos
            ? std::string()
            : message.content.substr(
                  0, message.content.find_last_not_of(" \t\r\n") + 1);
    if (message.content.empty() && message.tool_calls.empty()) {
      history_.erase(history_.begin() + static_cast<std::ptrdiff_t>(index));
      Forget(index);
    }
    return true;
  }

private:
  // An in-band reply whose message is in history_: its number (the count of
  // in-band replies when it began), its message's index and its spoken
  // sentences (cleared once truncated).
  struct SpokenReply {
    std::uint64_t number{};
    std::size_t message{};
    std::vector<Spoken> spoken;
  };

  SpokenReply* FindReply(std::uint64_t number) {
    const auto found =
        std::ranges::find(replies_, number, &SpokenReply::number);
    return found == replies_.end() ? nullptr : &*found;
  }

  // history_[index] was erased: its reply goes, and the replies' messages
  // after it move up.
  void Forget(std::size_t index) {
    std::erase_if(replies_, [index](const SpokenReply& reply) {
      return reply.message == index;
    });
    for (auto& reply : replies_)
      if (reply.message > index)
        --reply.message;
  }

  static bool ValidTools(const std::vector<std::string>& tools,
                         std::string* error) {
    for (const auto& tool : tools) {
      try {
        const auto value = json::parse(tool);
        if (value.is_object() && !value.member_str("name").empty())
          continue;
      } catch (const std::exception&) {
      }
      SetError(error, "tools must be named function objects");
      return false;
    }
    return true;
  }

  ChainParts parts_;
  std::uint32_t rate_;
  std::vector<float> audio_;
  bool open_{false};
  std::vector<ChainMessage> history_;
  // In-band replies begun, and those still in history_, oldest first.
  std::uint64_t replies_begun_{0};
  std::vector<SpokenReply> replies_;
  // The IDs of the last in-band reply's calls awaiting outputs.
  std::vector<std::string> pending_calls_;
  std::size_t calls_{0};
};

// ---------------------------------------------------------------------------
// HTTP chat client.

GufoHttpBytes HttpBytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

class HttpChatClient final : public ChainChatClient {
public:
  HttpChatClient(std::string base_url, std::string model)
      : url_(Endpoint(std::move(base_url))), model_(std::move(model)) {}

  // The transfer runs on its own thread: the HTTP client drives its body
  // sink inside a Tokio runtime, and the events may block on another one
  // (the realtime WebSocket's writes), which Tokio refuses to nest. Chunks
  // cross to the calling thread, which decodes them and calls the events.
  bool Complete(const ChainChatRequest& request, const ChainChatEvents& events,
                ChainChatResult* result, std::string* error) override {
    *result = {};
    const std::string body = ChainChatBody(model_, request);
    struct Transfer {
      std::mutex mutex;
      std::condition_variable ready;
      std::deque<std::string> chunks;
      std::uint16_t status{0};
      bool finished{false};
      std::int32_t code{GUFO_HTTP_OK};
      const char* code_name{nullptr};
      std::atomic<bool> stop{false};
    } transfer;
    const GufoHttpHeader headers[] = {
        {HttpBytes("Content-Type"), HttpBytes("application/json")},
        {HttpBytes("Accept"), HttpBytes("text/event-stream")},
        {HttpBytes("User-Agent"), HttpBytes("gufo-voice-chain/1")},
    };
    GufoHttpRequest http{};
    http.method = GUFO_HTTP_POST;
    http.url = HttpBytes(url_);
    http.headers = headers;
    http.header_count = std::size(headers);
    http.body = HttpBytes(body);
    http.connect_timeout_ms = 10'000;
    // A long prompt may take minutes to prefill; only a server silent for
    // ten minutes is dead.
    http.total_timeout_ms = 0;
    http.low_speed_bytes = 1;
    http.low_speed_seconds = 600;
    http.max_body_bytes = kStreamBytes;
    // The chat server is main gufo on this host or the LAN, never behind
    // the environment's proxy.
    http.flags = GUFO_HTTP_DIRECT;
    http.max_redirects = 0;
    http.head = [](void* context, const GufoHttpResponse* response) noexcept {
      auto& t = *static_cast<Transfer*>(context);
      const std::lock_guard lock(t.mutex);
      t.status = response->status;
      return 0;
    };
    // A stop ends the transfer at its next chunk, or within about a second
    // while the server is silent (prefill).
    http.cancelled = [](void* context) noexcept {
      return static_cast<Transfer*>(context)->stop.load() ? 1 : 0;
    };
    const GufoHttpBodySink sink = [](void* context, const std::uint8_t* data,
                                     std::size_t len) noexcept {
      auto& t = *static_cast<Transfer*>(context);
      if (t.stop.load())
        return 1;
      try {
        const std::lock_guard lock(t.mutex);
        t.chunks.emplace_back(reinterpret_cast<const char*>(data), len);
      } catch (...) {
        return 1;
      }
      t.ready.notify_one();
      return 0;
    };
    std::thread fetch([&] {
      std::uint16_t status = 0;
      const char* code_name = nullptr;
      const auto code =
          gufo_http_fetch(&http, sink, &transfer, &status, &code_name);
      {
        const std::lock_guard lock(transfer.mutex);
        transfer.code = code;
        transfer.code_name = code_name;
        transfer.finished = true;
      }
      transfer.ready.notify_one();
    });

    SseParser sse;
    std::string decode_error, error_body;
    std::uint16_t status = 0;
    bool stopped = false;
    const auto stop = [&] {
      stopped = true;
      transfer.stop = true;
    };
    while (!stopped) {
      std::string chunk;
      bool finished = false;
      {
        std::unique_lock lock(transfer.mutex);
        transfer.ready.wait_for(lock, std::chrono::milliseconds(50), [&] {
          return !transfer.chunks.empty() || transfer.finished;
        });
        status = transfer.status;
        if (!transfer.chunks.empty()) {
          chunk = std::move(transfer.chunks.front());
          transfer.chunks.pop_front();
        } else {
          finished = transfer.finished;
        }
      }
      if (events.cancelled && events.cancelled()) {
        stop();
        break;
      }
      if (finished)
        break;
      if (chunk.empty())
        continue;
      if (status >= 400) {
        const std::size_t room =
            kErrorBodyBytes - std::min(kErrorBodyBytes, error_body.size());
        error_body.append(std::string_view(chunk).substr(0, room));
        continue;
      }
      try {
        if (!sse.Feed(chunk, [&](std::string_view payload) {
              return DecodeChainChatChunk(payload, events, result,
                                          &decode_error);
            }))
          stop();
      } catch (const std::exception& e) {
        decode_error = e.what();
        stop();
      }
    }
    fetch.join();
    if (!decode_error.empty()) {
      SetError(error, "chat completion failed: " + decode_error);
      return false;
    }
    if (stopped) {
      result->cancelled = true;
      return true;
    }
    if (transfer.code != GUFO_HTTP_OK) {
      SetError(error, "chat completion request to " + url_ + " failed: " +
                          (transfer.code_name != nullptr
                               ? std::string(transfer.code_name)
                               : std::string("unknown")));
      return false;
    }
    if (status >= 400) {
      std::string message;
      try {
        const auto value = json::parse(error_body);
        if (const auto* detail = value.find("error"))
          message = detail->is_string() ? detail->str()
                                        : detail->member_str("message");
      } catch (const std::exception&) {
      }
      if (message.empty())
        message = error_body.substr(0, 200);
      SetError(error, "chat server returned HTTP " + std::to_string(status) +
                          (message.empty() ? std::string() : ": " + message));
      return false;
    }
    if (!sse.done() && result->finish_reason.empty()) {
      SetError(error, "chat completion stream ended early");
      return false;
    }
    return true;
  }

private:
  static std::string Endpoint(std::string base) {
    while (!base.empty() && base.back() == '/')
      base.pop_back();
    if (base.ends_with("/v1"))
      return base + "/chat/completions";
    return base + "/v1/chat/completions";
  }
  std::string url_, model_;
};

// ---------------------------------------------------------------------------
// In-process models.

class AsrTranscriber final : public ChainTranscriber {
public:
  explicit AsrTranscriber(AsrService* service) : service_(service) {}
  bool Transcribe(std::span<const float> pcm16k, std::string* text,
                  std::string* error) override {
    ext::TranscriptionRequest request{.wav = {},
                                      .context = {},
                                      .language = std::nullopt,
                                      .max_new_tokens = 256,
                                      .pcm16k = pcm16k,
                                      .on_text = {}};
    ext::TranscriptionResult result;
    if (!service_->Transcribe(request, [] { return false; }, &result, error))
      return false;
    *text = std::move(result.text);
    return true;
  }

private:
  AsrService* service_;
};

class TtsSynthesizer final : public ChainSynthesizer {
public:
  TtsSynthesizer(std::shared_ptr<TtsService> service, std::string speaker,
                 std::string language)
      : service_(std::move(service)),
        speaker_(std::move(speaker)),
        language_(std::move(language)) {}

  std::vector<std::string> voices() const override {
    return service_->voices();
  }

  bool Synthesize(std::string_view text, std::string_view voice,
                  const std::function<bool(std::span<const float>)>& on_audio,
                  const std::function<bool()>& cancelled,
                  std::string* error) override {
    const std::uint32_t rate = service_->sample_rate();
    // Another rate is resampled once per sentence, so chunk edges do not
    // click.
    std::vector<float> buffered;
    const ext::CancellationCheck check = [&] {
      return cancelled && cancelled();
    };
    ext::SynthesisRequest request{
        .text = std::string(text),
        .speaker = voice.empty() ? speaker_ : std::string(voice),
        .language = language_};
    request.on_audio = [&](std::span<const float> samples) {
      if (rate == kOutputRate)
        return on_audio(samples);
      buffered.insert(buffered.end(), samples.begin(), samples.end());
      return !check();
    };
    ext::SynthesisResult result;
    if (!service_->Synthesize(request, check, &result, error))
      return false;
    if (rate == kOutputRate || buffered.empty())
      return true;
    try {
      const auto resampled =
          ResampleMono(AudioBuffer{.sample_rate = rate,
                                   .channels = 1,
                                   .samples = std::move(buffered)},
                       kOutputRate);
      (void)on_audio(resampled);
    } catch (const std::exception& e) {
      SetError(error, e.what());
      return false;
    }
    return true;
  }

private:
  std::shared_ptr<TtsService> service_;
  std::string speaker_, language_;
};

}  // namespace

std::unique_ptr<VoiceConversation> CreateChainConversation(ChainParts parts,
                                                           std::uint32_t rate,
                                                           std::string* error) {
  if (!parts.chat || !parts.transcriber || !parts.synthesizer) {
    SetError(error, "the voice chain is not configured");
    return nullptr;
  }
  if (rate == 0) {
    SetError(error, "invalid input sample rate");
    return nullptr;
  }
  return std::make_unique<ChainConversation>(std::move(parts), rate);
}

bool SseParser::Feed(std::string_view bytes,
                     const std::function<bool(std::string_view)>& on_data) {
  while (!bytes.empty()) {
    const auto newline = bytes.find('\n');
    if (newline == std::string_view::npos) {
      line_.append(bytes);
      return true;
    }
    line_.append(bytes.substr(0, newline));
    bytes.remove_prefix(newline + 1);
    if (!line_.empty() && line_.back() == '\r')
      line_.pop_back();
    const std::string line = std::move(line_);
    line_.clear();
    if (!Line(line, on_data))
      return false;
  }
  return true;
}

bool SseParser::Line(std::string_view line,
                     const std::function<bool(std::string_view)>& on_data) {
  if (line.empty()) {
    if (!has_data_)
      return true;
    const std::string data = std::move(data_);
    data_.clear();
    has_data_ = false;
    if (data == "[DONE]") {
      done_ = true;
      return true;
    }
    return on_data(data);
  }
  if (line.front() == ':')
    return true;
  const auto colon = line.find(':');
  const auto field = line.substr(0, colon);
  if (field != "data")
    return true;
  auto value = colon == std::string_view::npos ? std::string_view()
                                               : line.substr(colon + 1);
  if (value.starts_with(' '))
    value.remove_prefix(1);
  if (has_data_)
    data_ += '\n';
  data_.append(value);
  has_data_ = true;
  return true;
}

bool DecodeChainChatChunk(std::string_view data, const ChainChatEvents& events,
                          ChainChatResult* result, std::string* error) {
  json::Value chunk;
  try {
    chunk = json::parse(data);
  } catch (const std::exception& e) {
    SetError(error, std::string("invalid stream chunk: ") + e.what());
    return false;
  }
  if (!chunk.is_object()) {
    SetError(error, "invalid stream chunk");
    return false;
  }
  if (const auto* detail = chunk.find("error")) {
    std::string message =
        detail->is_string() ? detail->str() : detail->member_str("message");
    SetError(error, message.empty() ? "the chat server reported an error"
                                    : std::move(message));
    return false;
  }
  if (const auto* usage = chunk.find("usage"); usage && usage->is_object()) {
    result->prompt_tokens = usage->member_size("prompt_tokens");
    result->completion_tokens = usage->member_size("completion_tokens");
  }
  const auto* choices = chunk.find("choices");
  if (!choices || !choices->is_array() || choices->items().empty())
    return true;
  const auto& choice = choices->items().front();
  if (const auto* finish = choice.find("finish_reason");
      finish && finish->is_string())
    result->finish_reason = finish->str();
  const auto* delta = choice.find("delta");
  if (!delta || !delta->is_object())
    return true;
  for (const char* field : {"reasoning_content", "reasoning"}) {
    const auto* reasoning = delta->find(field);
    if (reasoning && reasoning->is_string() && !reasoning->str().empty() &&
        events.on_reasoning && !events.on_reasoning(reasoning->str()))
      return false;
  }
  if (const auto* calls = delta->find("tool_calls");
      calls && calls->is_array()) {
    for (const auto& call : calls->items()) {
      const std::size_t index = call.member_size("index", result->calls.size());
      if (index > 64) {
        SetError(error, "invalid tool call index");
        return false;
      }
      if (result->calls.size() <= index)
        result->calls.resize(index + 1);
      auto& target = result->calls[index];
      if (const auto id = call.member_str("id"); !id.empty())
        target.id = id;
      if (const auto* function = call.find("function");
          function && function->is_object()) {
        if (const auto name = function->member_str("name"); !name.empty())
          target.name = name;
        target.arguments += function->member_str("arguments");
      }
    }
  }
  if (const auto* content = delta->find("content");
      content && content->is_string() && !content->str().empty() &&
      events.on_content && !events.on_content(content->str()))
    return false;
  return true;
}

std::string ChainChatBody(const std::string& model,
                          const ChainChatRequest& request) {
  auto body = json::Value::object();
  body["model"] = model;
  body["stream"] = true;
  body["stream_options"] = json::Value::object();
  body["stream_options"]["include_usage"] = true;
  body["max_tokens"] = request.max_tokens;
  auto messages = json::Value::array();
  for (const auto& message : request.messages) {
    auto entry = json::Value::object();
    entry["role"] = message.role;
    if (message.role == "assistant" && message.content.empty() &&
        !message.tool_calls.empty())
      entry["content"] = nullptr;
    else
      entry["content"] = message.content;
    if (!message.tool_calls.empty()) {
      auto calls = json::Value::array();
      for (const auto& call : message.tool_calls) {
        auto item = json::Value::object();
        item["id"] = call.id;
        item["type"] = "function";
        item["function"] = json::Value::object();
        item["function"]["name"] = call.name;
        item["function"]["arguments"] = call.arguments;
        calls.push_back(std::move(item));
      }
      entry["tool_calls"] = std::move(calls);
    }
    if (message.role == "tool")
      entry["tool_call_id"] = message.tool_call_id;
    messages.push_back(std::move(entry));
  }
  body["messages"] = std::move(messages);
  if (!request.tools.empty()) {
    auto tools = json::Value::array();
    for (const auto& tool : request.tools) {
      auto item = json::Value::object();
      item["type"] = "function";
      item["function"] = json::parse(tool);
      tools.push_back(std::move(item));
    }
    body["tools"] = std::move(tools);
    if (!request.call_tools)
      body["tool_choice"] = "none";
  }
  body["chat_template_kwargs"] = json::Value::object();
  body["chat_template_kwargs"]["enable_thinking"] = request.reasoning;
  if (request.seed)
    body["seed"] = static_cast<unsigned long long>(*request.seed);
  return body.dump();
}

std::size_t ChainSentenceEnd(std::string_view text) {
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\n')
      return i + 1;
    if ((c == '.' || c == '!' || c == '?') && i + 1 < text.size() &&
        (text[i + 1] == ' ' || text[i + 1] == '\n' || text[i + 1] == '\t' ||
         text[i + 1] == '\r'))
      return i + 1;
    // Full-width 。！？ end a sentence without a space.
    if (i + 2 < text.size()) {
      const auto a = static_cast<unsigned char>(text[i]);
      const auto b = static_cast<unsigned char>(text[i + 1]);
      const auto d = static_cast<unsigned char>(text[i + 2]);
      if ((a == 0xE3 && b == 0x80 && d == 0x82) ||
          (a == 0xEF && b == 0xBC && (d == 0x81 || d == 0x9F)))
        return i + 3;
    }
  }
  return std::string_view::npos;
}

std::shared_ptr<ChainChatClient> CreateHttpChainChatClient(std::string base_url,
                                                           std::string model) {
  return std::make_shared<HttpChatClient>(std::move(base_url),
                                          std::move(model));
}

std::shared_ptr<ChainTranscriber> CreateAsrChainTranscriber(
    AsrService* service) {
  return std::make_shared<AsrTranscriber>(service);
}

std::shared_ptr<ChainSynthesizer> CreateTtsChainSynthesizer(
    std::shared_ptr<TtsService> service, std::string speaker,
    std::string language) {
  return std::make_shared<TtsSynthesizer>(
      std::move(service), std::move(speaker), std::move(language));
}

}  // namespace gufo::server
