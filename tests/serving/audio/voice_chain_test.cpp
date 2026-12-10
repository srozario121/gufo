// The voice chain with fake models: transcription, the chat stream (through
// the real SSE parser and chunk decoder), speech by sentence, tool turns,
// cancellation, truncation (of the latest and of an earlier reply) and the
// response options; the HTTP chat client against canned chat servers on
// loopback; and, through /v1/realtime with the real HTTP client and ASR
// service, one spoken tool-call round trip and the live barge-in sequence
// whose truncation arrives after the next turn's reply.
//
// Each case also checks a contrast that a broken chain would pass (marked
// "Negative control"); tools/ci has no mutation runner, so the cases were
// shown to fail against mutants of voice_chain.cpp when the chain was added.
#include "src/serving/audio/voice_chain.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_stream.hpp"
#include "src/serving/audio/tts_service.hpp"

namespace {
using namespace gufo::server;
namespace json = gufo::json;
namespace net = gufo::net;

void Check(bool condition, const char* what, int line) {
  if (!condition) {
    std::fprintf(stderr, "voice_chain_test:%d: check failed: %s\n", line, what);
    std::abort();
  }
}
#define CHECK(condition) \
  Check(static_cast<bool>(condition), #condition, __LINE__)

ChainMessage UserMessage(std::string text) {
  ChainMessage message;
  message.role = "user";
  message.content = std::move(text);
  return message;
}

// SSE for one chat reply, split into network-sized pieces.
std::string Chunk(const json::Value& delta, const char* finish = nullptr) {
  auto chunk = json::Value::object();
  chunk["object"] = "chat.completion.chunk";
  auto choice = json::Value::object();
  choice["index"] = 0;
  choice["delta"] = delta;
  choice["finish_reason"] = finish ? json::Value(finish) : json::Value();
  chunk["choices"] = json::Value::array();
  chunk["choices"].push_back(std::move(choice));
  return "data: " + chunk.dump() + "\n\n";
}
std::string Content(const std::string& text) {
  auto delta = json::Value::object();
  delta["content"] = text;
  return Chunk(delta);
}
std::string Reasoning(const std::string& text) {
  auto delta = json::Value::object();
  delta["reasoning_content"] = text;
  return Chunk(delta);
}
std::string Finish(const char* reason = "stop") {
  return Chunk(json::Value::object(), reason) +
         "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,"
         "\"completion_tokens\":7}}\n\ndata: [DONE]\n\n";
}

// Plays scripted SSE replies through SseParser and DecodeChainChatChunk,
// feeding a few bytes at a time.
class FakeChat final : public ChainChatClient {
public:
  std::vector<std::string> replies;
  std::vector<ChainChatRequest> requests;
  std::string failure;
  // Pieces of the current reply delivered before the latest callback.
  std::size_t delivered{0};
  bool finished_stream{false};

  bool Complete(const ChainChatRequest& request, const ChainChatEvents& events,
                ChainChatResult* result, std::string* error) override {
    requests.push_back(request);
    *result = {};
    finished_stream = false;
    if (!failure.empty()) {
      *error = failure;
      return false;
    }
    CHECK(!replies.empty());
    const std::string sse = replies.front();
    replies.erase(replies.begin());
    SseParser parser;
    std::string decode_error;
    delivered = 0;
    for (std::size_t at = 0; at < sse.size(); at += 7) {
      if (events.cancelled && events.cancelled()) {
        result->cancelled = true;
        return true;
      }
      ++delivered;
      if (!parser.Feed(std::string_view(sse).substr(at, 7),
                       [&](std::string_view data) {
                         return DecodeChainChatChunk(data, events, result,
                                                     &decode_error);
                       })) {
        if (!decode_error.empty()) {
          *error = decode_error;
          return false;
        }
        result->cancelled = true;
        return true;
      }
    }
    CHECK(parser.done());
    finished_stream = true;
    return true;
  }
};

class FakeTranscriber final : public ChainTranscriber {
public:
  std::string text{"what is the weather"};
  std::size_t samples{0};
  bool Transcribe(std::span<const float> pcm16k, std::string* out,
                  std::string*) override {
    samples = pcm16k.size();
    *out = text;
    return true;
  }
};

// 100 samples per byte of text, in two chunks.
class FakeSynth final : public ChainSynthesizer {
public:
  std::vector<std::string> texts, spoken_voices;
  std::vector<std::size_t> chat_progress;
  const FakeChat* chat{nullptr};
  std::vector<std::string> voices() const override {
    return {"vivian", "ryan"};
  }
  bool Synthesize(std::string_view text, std::string_view voice,
                  const std::function<bool(std::span<const float>)>& on_audio,
                  const std::function<bool()>& cancelled,
                  std::string*) override {
    texts.emplace_back(text);
    spoken_voices.emplace_back(voice);
    chat_progress.push_back(chat ? chat->delivered : 0);
    const std::vector<float> samples(text.size() * 50, 0.25F);
    for (int half = 0; half < 2; ++half) {
      if (cancelled && cancelled())
        return false;
      if (!on_audio(samples))
        return false;
    }
    return true;
  }
};

struct Harness {
  std::shared_ptr<FakeChat> chat = std::make_shared<FakeChat>();
  std::shared_ptr<FakeTranscriber> transcriber =
      std::make_shared<FakeTranscriber>();
  std::shared_ptr<FakeSynth> synth = std::make_shared<FakeSynth>();
  std::unique_ptr<VoiceConversation> conversation;
  std::string text, reasoning;
  std::size_t audio{0};
  Harness() {
    synth->chat = chat.get();
    std::string error;
    conversation = CreateChainConversation(
        {.chat = chat, .transcriber = transcriber, .synthesizer = synth}, 24000,
        &error);
    CHECK(conversation != nullptr);
  }
  VoiceConversation::Callbacks Callbacks(std::function<bool()> cancelled = {}) {
    VoiceConversation::Callbacks callbacks;
    callbacks.on_text = [this](std::string_view delta) {
      text += delta;
      return true;
    };
    callbacks.on_reasoning = [this](std::string_view delta) {
      reasoning += delta;
      return true;
    };
    callbacks.on_audio = [this](std::span<const float> samples) {
      audio += samples.size();
      return true;
    };
    callbacks.cancelled =
        cancelled ? cancelled : std::function<bool()>([] { return false; });
    return callbacks;
  }
  bool Respond(VoiceConversation::Reply* reply, std::string* error,
               VoiceConversation::Settings settings = {},
               std::function<bool()> cancelled = {}) {
    text.clear();
    reasoning.clear();
    audio = 0;
    synth->texts.clear();
    synth->spoken_voices.clear();
    synth->chat_progress.clear();
    return conversation->Respond(settings, Callbacks(std::move(cancelled)),
                                 reply, error);
  }
  // The assistant message of the latest request, by position from the end.
  const ChainMessage& Sent(std::size_t from_end) const {
    const auto& messages = chat->requests.back().messages;
    CHECK(messages.size() > from_end);
    return messages[messages.size() - 1 - from_end];
  }
};

void SpokenTurnStreamsTextAndSpeech() {
  Harness h;
  std::string error;
  std::size_t samples = 0;
  CHECK(!h.conversation->audio_open());
  CHECK(h.conversation->AppendAudio(std::vector<float>(24000, 0.1F), &error));
  CHECK(h.conversation->audio_open());
  CHECK(h.conversation->CommitAudio(&samples, &error));
  CHECK(samples == 24000);
  CHECK(h.transcriber->samples == 16000);  // resampled for the ASR model
  CHECK(!h.conversation->audio_open());
  h.chat->replies = {Reasoning("thinking") + Content("Hello there. ") +
                     Content("It is sunny") + Content(" today!") + Finish()};
  VoiceConversation::Settings settings;
  settings.instructions = "Be brief.";
  settings.max_output_tokens = 99;
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(h.text == "Hello there. It is sunny today!");
  CHECK(reply.text == h.text);
  // Reasoning is passed on but never spoken.
  CHECK(h.reasoning == "thinking" && reply.reasoning == "thinking");
  CHECK(h.synth->texts.size() == 2);
  CHECK(h.synth->texts[0] == "Hello there.");
  CHECK(h.synth->texts[1] == "It is sunny today!");
  // The first sentence is spoken while the reply still streams.
  CHECK(h.synth->chat_progress[0] < h.synth->chat_progress[1]);
  CHECK(h.audio == (12 + 18) * 100 && reply.audio_samples == h.audio);
  CHECK(reply.first_text_ms >= 0 &&
        reply.first_audio_ms >= reply.first_text_ms);
  CHECK(reply.input_tokens == 12 && reply.output_tokens == 7);
  CHECK(!reply.cancelled && !reply.incomplete && reply.calls.empty());
  const auto& request = h.chat->requests.back();
  CHECK(request.max_tokens == 99);
  CHECK(request.messages.size() == 2);
  CHECK(request.messages[0].role == "system" &&
        request.messages[0].content == "Be brief.");
  CHECK(request.messages[1].role == "user" &&
        request.messages[1].content == "what is the weather");

  // Negative control: a text reply is not spoken.
  h.chat->replies = {Content("No speech. At all.") + Finish("length")};
  settings.audio_output = false;
  CHECK(h.conversation->AddUserText("again", &error));
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(h.text == "No speech. At all.");
  CHECK(h.synth->texts.empty() && h.audio == 0 && reply.audio_samples == 0);
  CHECK(reply.first_audio_ms < 0);
  CHECK(reply.incomplete);
  // The previous reply is in the context.
  CHECK(h.Sent(1).role == "assistant" &&
        h.Sent(1).content == "Hello there. It is sunny today!");
}

void TextTurn() {
  Harness h;
  std::string error;
  CHECK(h.conversation->AddUserText("hi", &error));
  h.chat->replies = {Content("Hi!") + Finish()};
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error));
  CHECK(h.text == "Hi!");
  // A last sentence without a trailing space is spoken at the end.
  CHECK(h.synth->texts.size() == 1 && h.synth->texts[0] == "Hi!");
  CHECK(h.chat->requests.back().messages.size() == 1);
  CHECK(h.Sent(0).role == "user" && h.Sent(0).content == "hi");
  // Without instructions there is no system message.
  CHECK(h.chat->requests.back().messages.front().role != "system");
}

void ToolCallThenAnswer() {
  Harness h;
  std::string error;
  CHECK(h.conversation->AddUserText("weather in Rome?", &error));
  auto first = json::Value::object();
  first["tool_calls"] = json::parse(
      R"([{"index":0,"id":"call_abc","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}])");
  auto rest = json::Value::object();
  rest["tool_calls"] =
      json::parse(R"([{"index":0,"function":{"arguments":"\"Rome\"}"}}])");
  h.chat->replies = {Chunk(first) + Chunk(rest) + Finish("tool_calls"),
                     Content("It is sunny in Rome.") + Finish()};
  VoiceConversation::Settings settings;
  settings.tools = {
      R"({"name":"get_weather","description":"Weather","parameters":{"type":"object"}})"};
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(reply.calls.size() == 1);
  CHECK(reply.calls[0].name == "get_weather");
  CHECK(reply.calls[0].arguments == R"({"city":"Rome"})");
  CHECK(h.text.empty() && h.audio == 0);
  CHECK(h.chat->requests.back().tools == settings.tools);

  // Negative control: outputs must match the calls.
  const std::vector<std::string> two{"a", "b"};
  CHECK(!h.conversation->AddToolOutputs(two, &error) && !error.empty());
  error.clear();
  const std::vector<std::string> one{R"({"sky":"sunny"})"};
  CHECK(h.conversation->AddToolOutputs(one, &error));
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(h.text == "It is sunny in Rome.");
  CHECK(h.synth->texts.size() == 1);
  CHECK(reply.calls.empty());
  const auto& tool = h.Sent(0);
  CHECK(tool.role == "tool" && tool.tool_call_id == "call_abc" &&
        tool.content == R"({"sky":"sunny"})");
  const auto& call = h.Sent(1);
  CHECK(call.role == "assistant" && call.tool_calls.size() == 1 &&
        call.tool_calls[0].id == "call_abc" &&
        call.tool_calls[0].name == "get_weather");
  // The request body carries the tool turn in OpenAI form.
  const auto body = json::parse(ChainChatBody("m", h.chat->requests.back()));
  CHECK(body.find("stream")->as_bool());
  CHECK(body.find("tools")->items().size() == 1);
  CHECK(body.find("tools")->items()[0].member_str("type") == "function");
  const auto& messages = body.find("messages")->items();
  const auto& assistant = messages[messages.size() - 2];
  CHECK(assistant.find("content")->is_null());
  CHECK(assistant.find("tool_calls")
            ->items()[0]
            .find("function")
            ->member_str("arguments") == R"({"city":"Rome"})");
  CHECK(messages.back().member_str("tool_call_id") == "call_abc");
  CHECK(!body.find("chat_template_kwargs")
             ->find("enable_thinking")
             ->as_bool(true));

  // Invalid tools are refused before any request.
  const auto requests = h.chat->requests.size();
  settings.tools = {"not json"};
  CHECK(!h.conversation->Configure(settings, &error) && !error.empty());
  CHECK(!h.Respond(&reply, &error, settings));
  CHECK(h.chat->requests.size() == requests);
}

void CancelMidReply() {
  Harness h;
  std::string error;
  CHECK(h.conversation->AddUserText("talk", &error));
  h.chat->replies = {Content("One. ") + Content("Two. ") + Content("Three. ") +
                     Content("Four.") + Finish()};
  VoiceConversation::Reply reply;
  bool cancel = false;
  // The user interrupts once the first audio arrives.
  auto callbacks = h.Callbacks([&] { return cancel; });
  callbacks.on_audio = [&](std::span<const float> samples) {
    h.audio += samples.size();
    cancel = true;
    return true;
  };
  CHECK(h.conversation->Respond({}, callbacks, &reply, &error));
  CHECK(reply.cancelled);
  CHECK(!h.chat->finished_stream);
  CHECK(h.synth->texts.size() == 1);
  CHECK(h.audio == 200);  // the second half of "One." never played
  CHECK(h.text.find("Four") == std::string::npos);
  CHECK(reply.calls.empty());
  // The context keeps what was spoken.
  h.chat->replies = {Content("Ok.") + Finish()};
  CHECK(h.conversation->AddUserText("go on", &error));
  CHECK(h.Respond(&reply, &error));
  CHECK(h.Sent(1).role == "assistant" && h.Sent(1).content == "One.");

  // Negative control: without the cancel, the same reply runs to the end.
  Harness full;
  CHECK(full.conversation->AddUserText("talk", &error));
  full.chat->replies = {Content("One. ") + Content("Two. ") +
                        Content("Three. ") + Content("Four.") + Finish()};
  CHECK(full.Respond(&reply, &error));
  CHECK(!reply.cancelled && full.chat->finished_stream);
  CHECK(full.synth->texts.size() == 4);
}

// Sentences of 10, 16 and 10 bytes: [0, 1000), [1000, 2600), [2600, 3600).
const char* kThree = "First one. Second one here. Third one.";

Harness Spoke() {
  Harness h;
  std::string error;
  CHECK(h.conversation->AddUserText("go", &error));
  h.chat->replies = {Content(kThree) + Finish(), Content("Next.") + Finish()};
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error));
  CHECK(reply.audio_samples == 3600);
  return h;
}
std::string HeardAfter(std::size_t samples) {
  Harness h = Spoke();
  std::string error;
  CHECK(h.conversation->TruncateReply(samples, &error));
  CHECK(h.conversation->AddUserText("more", &error));
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error));
  const auto& previous = h.Sent(1);
  return previous.role == "assistant" ? previous.content : "<none>";
}

void TruncateKeepsHeardSentences() {
  // Inside sentence 2: sentence 1 and the cut-off sentence 2 stay.
  CHECK(HeardAfter(1500) == "First one. Second one here.");
  // Inside sentence 1.
  CHECK(HeardAfter(500) == "First one.");
  // Nothing heard: the reply leaves the context.
  CHECK(HeardAfter(0) == "<none>");
  // Negative control: everything heard keeps everything.
  CHECK(HeardAfter(3600) == kThree);
}

// A client truncates the reply it was playing once its playback stopped,
// which may be after the user's next turn was answered (205.8, w2058vw): the
// interrupted reply is truncated, not the latest one.
void TruncateEarlierReply() {
  const auto run = [](std::size_t later, std::size_t samples) {
    Harness h = Spoke();  // reply 1: kThree
    std::string error;
    CHECK(h.conversation->AddUserText("more", &error));
    VoiceConversation::Reply reply;
    CHECK(h.Respond(&reply, &error));  // reply 2: "Next."
    CHECK(h.conversation->TruncateEarlierReply(later, samples, &error));
    h.chat->replies = {Content("Ok.") + Finish()};
    CHECK(h.conversation->AddUserText("again", &error));
    CHECK(h.Respond(&reply, &error));
    std::vector<std::string> sent;
    for (const auto& message : h.chat->requests.back().messages)
      sent.push_back(message.role + ":" + message.content);
    return sent;
  };
  using Sent = std::vector<std::string>;
  // Reply 1, inside its second sentence.
  CHECK(
      (run(1, 1500) == Sent{"user:go", "assistant:First one. Second one here.",
                            "user:more", "assistant:Next.", "user:again"}));
  // Reply 1, nothing heard: it leaves the context, reply 2 stays.
  CHECK((run(1, 0) ==
         Sent{"user:go", "user:more", "assistant:Next.", "user:again"}));
  // Negative control: later 0 is reply 2, and reply 1 stays whole.
  CHECK((run(0, 0) == Sent{"user:go", "assistant:" + std::string(kThree),
                           "user:more", "user:again"}));
  // Replies the conversation never had change nothing.
  CHECK((run(2, 0) == Sent{"user:go", "assistant:" + std::string(kThree),
                           "user:more", "assistant:Next.", "user:again"}));

  // Both replies emptied, the earlier first: the later one's message moved up
  // and is still found.
  Harness h = Spoke();
  std::string error;
  CHECK(h.conversation->AddUserText("more", &error));
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error));
  CHECK(h.conversation->TruncateEarlierReply(1, 0, &error));
  CHECK(h.conversation->TruncateReply(0, &error));
  h.chat->replies = {Content("Ok.") + Finish()};
  CHECK(h.conversation->AddUserText("again", &error));
  CHECK(h.Respond(&reply, &error));
  const auto& messages = h.chat->requests.back().messages;
  CHECK(messages.size() == 3);
  for (const auto& message : messages)
    CHECK(message.role == "user");
}

void ChatErrorFailsRespond() {
  Harness h;
  std::string error;
  CHECK(h.conversation->AddUserText("hi", &error));
  h.chat->failure = "chat server returned HTTP 500: boom";
  VoiceConversation::Reply reply;
  CHECK(!h.Respond(&reply, &error));
  CHECK(error == "chat server returned HTTP 500: boom");
  CHECK(h.audio == 0);

  // An error event inside the stream fails the reply too.
  Harness stream;
  CHECK(stream.conversation->AddUserText("hi", &error));
  stream.chat->replies = {
      Content("Partial. ") +
      "data: {\"error\":{\"message\":\"generation failed\"}}\n\n"
      "data: [DONE]\n\n"};
  error.clear();
  CHECK(!stream.Respond(&reply, &error));
  CHECK(error.find("generation failed") != std::string::npos);
}

void EmptyCommit() {
  Harness h;
  std::string error;
  std::size_t samples = 7;
  CHECK(!h.conversation->CommitAudio(&samples, &error));
  CHECK(error.empty() && samples == 0);
  // A turn without words is empty too.
  h.transcriber->text = "  ";
  CHECK(h.conversation->AppendAudio(std::vector<float>(2400, 0.0F), &error));
  CHECK(!h.conversation->CommitAudio(&samples, &error));
  CHECK(error.empty() && samples == 2400);
  // Cleared audio leaves nothing to commit.
  h.transcriber->text = "hello";
  CHECK(h.conversation->AppendAudio(std::vector<float>(2400, 0.0F), &error));
  CHECK(h.conversation->ClearAudio(&error));
  CHECK(!h.conversation->audio_open());
  CHECK(!h.conversation->CommitAudio(&samples, &error) && error.empty());
  // Negative control: real audio commits.
  CHECK(h.conversation->AppendAudio(std::vector<float>(2400, 0.0F), &error));
  CHECK(h.conversation->CommitAudio(&samples, &error));
}

void SseParsing() {
  const std::string stream =
      ": keep-alive\r\n"
      "event: message\r\n"
      "data: {\"a\":1}\r\n\r\n"
      "data: first\ndata: second\n\n"
      "data:nospace\n\n"
      "data: [DONE]\n\n";
  for (std::size_t step : {1U, 3U, 5U, 1000U}) {
    SseParser parser;
    std::vector<std::string> events;
    for (std::size_t at = 0; at < stream.size(); at += step)
      CHECK(parser.Feed(std::string_view(stream).substr(at, step),
                        [&](std::string_view data) {
                          events.emplace_back(data);
                          return true;
                        }));
    CHECK(events.size() == 3);
    CHECK(events[0] == "{\"a\":1}");
    CHECK(events[1] == "first\nsecond");
    CHECK(events[2] == "nospace");
    CHECK(parser.done());
  }
  // Negative control: no terminator, no done; an unfinished event is held.
  SseParser parser;
  std::size_t count = 0;
  CHECK(parser.Feed("data: x\n\ndata: y\n", [&](std::string_view) {
    ++count;
    return true;
  }));
  CHECK(count == 1 && !parser.done());
  // A callback returning false stops the stream.
  SseParser stop;
  CHECK(!stop.Feed("data: x\n\ndata: y\n\n",
                   [](std::string_view) { return false; }));

  CHECK(ChainSentenceEnd("Hello. World") == 6);
  CHECK(ChainSentenceEnd("Pi is 3.14 today") == std::string_view::npos);
  CHECK(ChainSentenceEnd("Hello.") == std::string_view::npos);
  CHECK(ChainSentenceEnd("line\nnext") == 5);
}

// HTTP exchanges on 127.0.0.1 with canned responses, one per connection,
// in order.
class CannedServer {
public:
  explicit CannedServer(std::vector<std::string> response)
      : CannedServer(
            std::vector<std::vector<std::string>>{std::move(response)}) {}
  explicit CannedServer(std::vector<std::vector<std::string>> responses)
      : responses_(std::move(responses)) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd_ >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = 0;
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    CHECK(::bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) ==
          0);
    CHECK(::listen(fd_, 4) == 0);
    socklen_t size = sizeof(address);
    CHECK(::getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &size) ==
          0);
    port_ = ntohs(address.sin_port);
    thread_ = std::thread([this] { Serve(); });
  }
  ~CannedServer() {
    if (thread_.joinable())
      thread_.join();
    net::CloseSocket(fd_);
  }
  // The first request it received, once every exchange is over.
  const std::string& Request() { return Requests().front(); }
  const std::vector<std::string>& Requests() {
    if (thread_.joinable())
      thread_.join();
    return requests_;
  }
  // The JSON body of request i, read while the server may still run.
  json::Value Body(std::size_t i) {
    const std::lock_guard lock(mutex_);
    CHECK(i < requests_.size());
    const auto& request = requests_[i];
    return json::parse(request.substr(request.find("\r\n\r\n") + 4));
  }
  std::string url() const {
    return "http://127.0.0.1:" + std::to_string(port_);
  }

private:
  void Serve() {
    for (const auto& response : responses_) {
      const int client = ::accept(fd_, nullptr, nullptr);
      CHECK(client >= 0);
      std::string request;
      char buffer[4096];
      std::size_t expected = std::string::npos;
      while (expected == std::string::npos || request.size() < expected) {
        const auto got = ::recv(client, buffer, sizeof(buffer), 0);
        if (got <= 0)
          break;
        request.append(buffer, std::size_t(got));
        const auto end = request.find("\r\n\r\n");
        if (expected == std::string::npos && end != std::string::npos) {
          auto lower = request.substr(0, end);
          for (auto& c : lower)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          const auto length = lower.find("content-length: ");
          CHECK(length != std::string::npos);
          expected = end + 4 + std::stoul(lower.substr(length + 16));
        }
      }
      {
        const std::lock_guard lock(mutex_);
        requests_.push_back(std::move(request));
      }
      for (const auto& piece : response) {
        // "@sleep N": a silent server for N ms (a long prefill).
        if (piece.starts_with("@sleep ")) {
          std::this_thread::sleep_for(
              std::chrono::milliseconds(std::stoul(piece.substr(7))));
          continue;
        }
        (void)net::SendNoSignal(client, piece.data(), piece.size());
      }
      ::shutdown(client, SHUT_RDWR);
      net::CloseSocket(client);
    }
  }
  std::vector<std::vector<std::string>> responses_;
  std::mutex mutex_;
  std::vector<std::string> requests_;
  int fd_{-1};
  int port_{0};
  std::thread thread_;
};

std::string HexChunk(std::string_view data) {
  char size[16];
  std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
  return size + std::string(data) + "\r\n";
}

void HttpClientStreams() {
  const std::string sse =
      Reasoning("hmm") + Content("Hel") + Content("lo.") + Finish();
  std::vector<std::string> pieces{
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n"};
  // Chunk edges fall inside lines.
  for (std::size_t at = 0; at < sse.size(); at += 11)
    pieces.push_back(HexChunk(std::string_view(sse).substr(at, 11)));
  pieces.push_back("0\r\n\r\n");
  CannedServer server(pieces);
  auto client = CreateHttpChainChatClient(server.url() + "/", "voice-model");
  ChainChatRequest request;
  request.messages = {UserMessage("hi")};
  request.max_tokens = 64;
  std::string content, reasoning, error;
  ChainChatEvents events;
  events.on_content = [&](std::string_view text) {
    content += text;
    return true;
  };
  events.on_reasoning = [&](std::string_view text) {
    reasoning += text;
    return true;
  };
  events.cancelled = [] { return false; };
  ChainChatResult result;
  CHECK(client->Complete(request, events, &result, &error));
  CHECK(content == "Hello." && reasoning == "hmm");
  CHECK(result.finish_reason == "stop" && result.prompt_tokens == 12);
  CHECK(!result.cancelled);
  const auto& sent = server.Request();
  CHECK(sent.starts_with("POST /v1/chat/completions HTTP/1.1"));
  // Negative control: the trailing slash of the base URL is not doubled.
  CHECK(sent.find("//v1") == std::string::npos);
  const auto body = json::parse(sent.substr(sent.find("\r\n\r\n") + 4));
  CHECK(body.member_str("model") == "voice-model");
  CHECK(body.find("stream")->as_bool());
  CHECK(body.member_size("max_tokens") == 64);
}

void HttpClientErrors() {
  CannedServer server(std::vector<std::string>{
      "HTTP/1.1 500 Internal Server Error\r\nContent-Type: "
      "application/json\r\n"
      "Content-Length: 43\r\n\r\n",
      R"({"error":{"message":"model is not loaded"}})"});
  auto client = CreateHttpChainChatClient(server.url() + "/v1", "m");
  ChainChatRequest request;
  request.messages = {UserMessage("hi")};
  ChainChatEvents events;
  bool any = false;
  events.on_content = [&](std::string_view) {
    any = true;
    return true;
  };
  ChainChatResult result;
  std::string error;
  CHECK(!client->Complete(request, events, &result, &error));
  CHECK(error.find("HTTP 500") != std::string::npos);
  CHECK(error.find("model is not loaded") != std::string::npos);
  CHECK(!any);

  // Through a conversation, a refused connection fails the reply.
  auto transcriber = std::make_shared<FakeTranscriber>();
  auto synth = std::make_shared<FakeSynth>();
  int closed = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  CHECK(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
  CHECK(::bind(closed, reinterpret_cast<sockaddr*>(&address),
               sizeof(address)) == 0);
  socklen_t size = sizeof(address);
  CHECK(::getsockname(closed, reinterpret_cast<sockaddr*>(&address), &size) ==
        0);
  const auto port = ntohs(address.sin_port);
  net::CloseSocket(closed);  // bound once, never listening
  auto conversation = CreateChainConversation(
      {.chat = CreateHttpChainChatClient(
           "http://127.0.0.1:" + std::to_string(port), "m"),
       .transcriber = transcriber,
       .synthesizer = synth},
      24000, &error);
  CHECK(conversation != nullptr);
  CHECK(conversation->AddUserText("hi", &error));
  VoiceConversation::Reply reply;
  VoiceConversation::Callbacks callbacks;
  callbacks.cancelled = [] { return false; };
  error.clear();
  CHECK(!conversation->Respond({}, callbacks, &reply, &error));
  CHECK(error.find("failed") != std::string::npos);
  CHECK(synth->texts.empty());
}

void ResponseOptions() {
  Harness h;
  std::string error;
  CHECK(h.conversation->supports_response_options());
  CHECK(h.conversation->AddUserText("weather in Rome?", &error));
  VoiceConversation::Settings settings;
  settings.instructions = "Be brief.";
  settings.tools = {R"({"name":"get_weather","parameters":{"type":"object"}})"};
  auto call = json::Value::object();
  call["tool_calls"] = json::parse(
      R"([{"index":0,"id":"call_w","function":{"name":"get_weather","arguments":"{}"}}])");
  h.chat->replies = {Chunk(call) + Finish("tool_calls"),
                     Content("Summary.") + Finish(),
                     Content("Sunny.") + Finish()};
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(reply.calls.size() == 1);
  // Negative control: an in-band request lists the tools with no choice.
  auto body = json::parse(ChainChatBody("m", h.chat->requests.back()));
  CHECK(body.find("tool_choice") == nullptr);

  // An out-of-band reply, with its own instructions and no tool calls, while
  // the in-band call still waits for its output.
  auto band = settings;
  band.out_of_band = true;
  band.call_tools = false;
  band.response_instructions = "Summarize the conversation.";
  CHECK(h.Respond(&reply, &error, band));
  CHECK(h.text == "Summary.");
  const auto& oob = h.chat->requests.back();
  CHECK(!oob.call_tools);
  body = json::parse(ChainChatBody("m", oob));
  CHECK(body.member_str("tool_choice") == "none");
  CHECK(body.find("tools")->items().size() == 1);
  CHECK(oob.messages.front().role == "system" &&
        oob.messages.front().content == "Be brief.");
  CHECK(oob.messages.back().role == "system" &&
        oob.messages.back().content == "Summarize the conversation.");
  // The unanswered call is left out of the out-of-band request only.
  for (const auto& message : oob.messages)
    CHECK(message.tool_calls.empty());

  // The in-band call still takes its output, and the out-of-band reply is
  // not in the context.
  const std::vector<std::string> outputs{R"({"sky":"sunny"})"};
  CHECK(h.conversation->AddToolOutputs(outputs, &error));
  CHECK(h.Respond(&reply, &error, settings));
  const auto& next = h.chat->requests.back().messages;
  for (const auto& message : next)
    CHECK(message.content != "Summary." &&
          message.content != "Summarize the conversation.");
  CHECK(h.Sent(0).role == "tool" && h.Sent(0).tool_call_id == "call_w");
  CHECK(h.Sent(1).role == "assistant" && h.Sent(1).tool_calls.size() == 1);
}

void VoicesAndDeletion() {
  Harness h;
  std::string error;
  CHECK(
      (h.conversation->voices() == std::vector<std::string>{"vivian", "ryan"}));
  CHECK(h.conversation->AddUserText("hi", &error));
  h.chat->replies = {Content("Hello. Bye.") + Finish(),
                     Content("Ok.") + Finish()};
  VoiceConversation::Settings settings;
  settings.voice = "ryan";
  VoiceConversation::Reply reply;
  CHECK(h.Respond(&reply, &error, settings));
  CHECK(h.synth->spoken_voices.size() == 2);
  CHECK(h.synth->spoken_voices[0] == "ryan" &&
        h.synth->spoken_voices[1] == "ryan");
  // The latest turn is the reply: nothing to delete.
  CHECK(!h.conversation->DeleteUserTurn(&error) && !error.empty());
  error.clear();
  CHECK(h.conversation->AddUserText("oops", &error));
  CHECK(h.conversation->DeleteUserTurn(&error));
  CHECK(h.conversation->AddUserText("real question", &error));
  CHECK(h.Respond(&reply, &error));
  // The default voice is the synthesizer's own (empty name).
  CHECK(h.synth->spoken_voices.size() == 1 &&
        h.synth->spoken_voices[0].empty());
  const auto& messages = h.chat->requests.back().messages;
  CHECK(messages.size() == 3);
  CHECK(messages[0].content == "hi" && messages[1].role == "assistant" &&
        messages[2].content == "real question");
}

// A server that holds the request without a byte (a long prefill): the
// client still stops within its cancellation poll.
void HttpClientCancelsWhileSilent() {
  CannedServer server(std::vector<std::string>{
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n",
      "@sleep 4000", HexChunk(Content("late.") + Finish()), "0\r\n\r\n"});
  auto client = CreateHttpChainChatClient(server.url(), "m");
  ChainChatRequest request;
  request.messages = {UserMessage("hi")};
  const auto started = std::chrono::steady_clock::now();
  ChainChatEvents events;
  std::string content;
  events.on_content = [&](std::string_view text) {
    content += text;
    return true;
  };
  events.cancelled = [&] {
    return std::chrono::steady_clock::now() - started >
           std::chrono::milliseconds(300);
  };
  ChainChatResult result;
  std::string error;
  CHECK(client->Complete(request, events, &result, &error));
  CHECK(result.cancelled && error.empty() && content.empty());
  CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(3));
}

// ---------------------------------------------------------------------------
// /v1/realtime end to end: the ASR service's fake runner, the real HTTP chat
// client against a canned chat server, and a fake synthesizer.

class RealtimeClient {
public:
  explicit RealtimeClient(int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0 || !net::SetSocketTimeouts(fd_, 10'000))
      return;
    sockaddr_in address{.sin_family = AF_INET,
                        .sin_port = htons(static_cast<std::uint16_t>(port)),
                        .sin_addr = {},
                        .sin_zero = {}};
    if (::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) != 1 ||
        ::connect(fd_, reinterpret_cast<sockaddr*>(&address),
                  sizeof(address)) != 0)
      return;
    ok_ = SendAll(
        "GET /v1/realtime HTTP/1.1\r\nHost: localhost\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n");
    std::string headers;
    while (ok_ && !headers.ends_with("\r\n\r\n")) {
      char c;
      ok_ = RecvExact(&c, 1);
      headers += c;
    }
    ok_ = ok_ && headers.starts_with("HTTP/1.1 101");
  }
  ~RealtimeClient() {
    if (fd_ >= 0) {
      ::shutdown(fd_, SHUT_RDWR);
      net::CloseSocket(fd_);
    }
  }
  bool ok() const { return ok_; }

  bool Text(std::string_view payload) {
    std::string frame(1, static_cast<char>(128 | 1));
    if (payload.size() < 126) {
      frame += static_cast<char>(128 | payload.size());
    } else if (payload.size() < 65536) {
      frame += static_cast<char>(128 | 126);
      frame += static_cast<char>(payload.size() >> 8);
      frame += static_cast<char>(payload.size() & 255);
    } else {
      frame += static_cast<char>(128 | 127);
      for (int shift = 56; shift >= 0; shift -= 8)
        frame += static_cast<char>((payload.size() >> shift) & 255);
    }
    frame += "abcd";
    for (std::size_t i = 0; i < payload.size(); ++i)
      frame += static_cast<char>(payload[i] ^ "abcd"[i % 4]);
    return SendAll(frame);
  }

  bool Next(json::Value* event) {
    std::array<unsigned char, 2> head{};
    if (!RecvExact(reinterpret_cast<char*>(head.data()), 2))
      return false;
    std::size_t size = head[1] & 127;
    if (size >= 126) {
      const int count = size == 126 ? 2 : 8;
      size = 0;
      for (int i = 0; i < count; ++i) {
        unsigned char byte;
        if (!RecvExact(reinterpret_cast<char*>(&byte), 1))
          return false;
        size = size * 256 + byte;
      }
    }
    std::string payload(size, '\0');
    if (!RecvExact(payload.data(), size) || head[0] % 16 != 1)
      return false;
    *event = json::parse(payload);
    return true;
  }

  // Reads events until one has type; every event read is kept in log.
  bool WaitFor(std::string_view type, json::Value* event,
               std::vector<json::Value>* log) {
    while (Next(event)) {
      log->push_back(*event);
      if (event->member_str("type") == type)
        return true;
      if (event->member_str("type") == "error")
        std::fprintf(stderr, "voice_chain_test: realtime error: %s\n",
                     event->dump().c_str());
    }
    return false;
  }

private:
  bool SendAll(std::string_view bytes) {
    while (!bytes.empty()) {
      const auto count = net::SendNoSignal(fd_, bytes.data(), bytes.size());
      if (count <= 0)
        return false;
      bytes.remove_prefix(static_cast<std::size_t>(count));
    }
    return true;
  }
  bool RecvExact(char* bytes, std::size_t size) {
    while (size) {
      const auto count = ::recv(fd_, bytes, size, 0);
      if (count <= 0)
        return false;
      bytes += count;
      size -= static_cast<std::size_t>(count);
    }
    return true;
  }
  int fd_{-1};
  bool ok_{false};
};

std::size_t Count(const std::vector<json::Value>& log, std::string_view type) {
  std::size_t n = 0;
  for (const auto& event : log)
    n += event.member_str("type") == type ? 1 : 0;
  return n;
}

void RealtimeSpokenToolRoundTrip() {
  auto call = json::Value::object();
  call["tool_calls"] = json::parse(
      R"([{"index":0,"id":"call_rt","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}])");
  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  CannedServer chat(std::vector<std::vector<std::string>>{
      {head, HexChunk(Chunk(call) + Finish("tool_calls")), "0\r\n\r\n"},
      {head, HexChunk(Content("It is sunny. ") + Content("Enjoy Rome.")),
       HexChunk(Finish()), "0\r\n\r\n"}});

  auto synth = std::make_shared<FakeSynth>();
  std::mutex mutex;
  std::size_t transcriptions = 0;
  auto holder = std::make_shared<AsrService*>(nullptr);
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [&](const gufo::ext::TranscriptionRequest& request, const auto&,
              gufo::ext::TranscriptionResult* out, std::string*) {
            const std::lock_guard lock(mutex);
            CHECK(request.wav.empty() && !request.pcm16k.empty());
            ++transcriptions;
            out->text = "what is the weather in Rome";
            out->chunks = 1;
            return true;
          },
      .voice =
          [holder, synth, url = chat.url()](std::uint32_t rate,
                                            std::string* error) {
            return CreateChainConversation(
                {.chat = CreateHttpChainChatClient(url, "main-model"),
                 .transcriber = CreateAsrChainTranscriber(*holder),
                 .synthesizer = synth},
                rate, error);
          }});
  *holder = asr.get();
  CHECK(asr->ready() && asr->supports_voice());
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  CHECK(server.start(&error));
  std::jthread worker([&] { server.run(); });

  std::vector<json::Value> log;
  std::string call_id, call_name, call_arguments, transcript;
  std::size_t audio_bytes = 0;
  {
    RealtimeClient client(server.port());
    CHECK(client.ok());
    json::Value event;
    CHECK(client.WaitFor("session.created", &event, &log));
    CHECK(client.Text(
        R"({"type":"session.update","session":{"type":"realtime","instructions":"Be brief.",)"
        R"("tools":[{"type":"function","name":"get_weather","description":"Weather",)"
        R"("parameters":{"type":"object"}}]}})"));
    CHECK(client.WaitFor("session.updated", &event, &log));
    // One second of speech, as PCM16 at 24 kHz.
    std::string pcm(24000 * 2, '\0');
    for (std::size_t i = 0; i < pcm.size(); i += 2)
      pcm[i + 1] = static_cast<char>(i % 200 < 100 ? 0x20 : 0xE0);
    auto append = json::Value::object();
    append["type"] = "input_audio_buffer.append";
    append["audio"] = EncodeAudioBase64(pcm);
    CHECK(client.Text(append.dump()));
    CHECK(client.Text(R"({"type":"input_audio_buffer.commit"})"));
    CHECK(client.WaitFor("input_audio_buffer.committed", &event, &log));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(
        client.WaitFor("response.function_call_arguments.done", &event, &log));
    call_id = event.member_str("call_id");
    call_name = event.member_str("name");
    call_arguments = event.member_str("arguments");
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");

    auto output = json::Value::object();
    output["type"] = "conversation.item.create";
    output["item"] = json::Value::object();
    output["item"]["type"] = "function_call_output";
    output["item"]["call_id"] = call_id;
    output["item"]["output"] = R"({"sky":"sunny"})";
    CHECK(client.Text(output.dump()));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");
    for (const auto& seen : log) {
      if (seen.member_str("type") == "response.output_audio.delta")
        audio_bytes += seen.member_str("delta").size();
      if (seen.member_str("type") == "response.output_audio_transcript.delta")
        transcript += seen.member_str("delta");
    }
  }
  server.stop();
  worker.join();

  CHECK(transcriptions == 1);
  CHECK(call_name == "get_weather" && call_arguments == R"({"city":"Rome"})");
  CHECK(!call_id.empty());
  CHECK(transcript == "It is sunny. Enjoy Rome.");
  CHECK(Count(log, "response.output_audio.delta") >= 2);
  CHECK(audio_bytes > 0);
  CHECK((synth->texts ==
         std::vector<std::string>{"It is sunny.", "Enjoy Rome."}));
  // What the chat server received: the transcribed turn with the tools,
  // then the call and its output in OpenAI form.
  const auto& requests = chat.Requests();
  CHECK(requests.size() == 2);
  const auto first = chat.Body(0);
  CHECK(first.member_str("model") == "main-model");
  CHECK(first.find("tools")->items().size() == 1);
  const auto& asked = first.find("messages")->items();
  CHECK(asked.size() == 2 && asked[0].member_str("content") == "Be brief." &&
        asked[1].member_str("content") == "what is the weather in Rome");
  const auto second = chat.Body(1);
  const auto& answered = second.find("messages")->items();
  CHECK(answered.size() == 4);
  CHECK(answered[2].member_str("role") == "assistant" &&
        answered[2].find("tool_calls")->items()[0].member_str("id") ==
            "call_rt");
  CHECK(answered[3].member_str("role") == "tool" &&
        answered[3].member_str("tool_call_id") == "call_rt" &&
        answered[3].member_str("content") == R"({"sky":"sunny"})");
}

// The live barge-in sequence of 205.8 (w2058vw) through /v1/realtime: a
// spoken reply is interrupted (cancelled) after two sentences, the user's
// audio turn commits and is answered, and only then does the client
// truncate the interrupted reply's item. The server must truncate that
// item, not refuse it as no longer the latest.
void RealtimeTruncateAfterNextTurn() {
  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  CannedServer chat(std::vector<std::vector<std::string>>{
      // Two sentences, then a silent server: the client cancels meanwhile.
      {head, HexChunk(Content("First one. Second one here. ")), "@sleep 1500",
       HexChunk(Content("Third one.") + Finish()), "0\r\n\r\n"},
      {head, HexChunk(Content("Fine.") + Finish()), "0\r\n\r\n"},
      {head, HexChunk(Content("Ok.") + Finish()), "0\r\n\r\n"}});

  auto synth = std::make_shared<FakeSynth>();
  auto holder = std::make_shared<AsrService*>(nullptr);
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [](const gufo::ext::TranscriptionRequest&, const auto&,
             gufo::ext::TranscriptionResult* out, std::string*) {
            out->text = "stop there";
            out->chunks = 1;
            return true;
          },
      .voice =
          [holder, synth, url = chat.url()](std::uint32_t rate,
                                            std::string* error) {
            return CreateChainConversation(
                {.chat = CreateHttpChainChatClient(url, "main-model"),
                 .transcriber = CreateAsrChainTranscriber(*holder),
                 .synthesizer = synth},
                rate, error);
          }});
  *holder = asr.get();
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  CHECK(server.start(&error));
  std::jthread worker([&] { server.run(); });

  std::vector<json::Value> log;
  std::string interrupted, answer;
  json::Value truncated;
  {
    RealtimeClient client(server.port());
    CHECK(client.ok());
    json::Value event;
    CHECK(client.WaitFor("session.created", &event, &log));
    CHECK(client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message",)"
        R"("role":"user","content":[{"type":"input_text",)"
        R"("text":"Tell a story."}]}})"));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.output_item.added", &event, &log));
    interrupted = event.find("item")->member_str("id");
    // Both sentences played (two audio deltas each): the user barges in.
    for (int i = 0; i < 4; ++i)
      CHECK(client.WaitFor("response.output_audio.delta", &event, &log));
    CHECK(client.Text(R"({"type":"response.cancel"})"));
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "cancelled");

    // The user's turn commits and its reply runs to the end.
    std::string pcm(24000 * 2, '\0');
    for (std::size_t i = 0; i < pcm.size(); i += 2)
      pcm[i + 1] = static_cast<char>(i % 200 < 100 ? 0x20 : 0xE0);
    auto append = json::Value::object();
    append["type"] = "input_audio_buffer.append";
    append["audio"] = EncodeAudioBase64(pcm);
    CHECK(client.Text(append.dump()));
    CHECK(client.Text(R"({"type":"input_audio_buffer.commit"})"));
    CHECK(client.WaitFor("input_audio_buffer.committed", &event, &log));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.output_item.added", &event, &log));
    answer = event.find("item")->member_str("id");
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");

    // Only now the client truncates the interrupted reply: 20 ms (480
    // samples) heard, inside its first sentence.
    CHECK(client.Text(R"({"type":"conversation.item.truncate","item_id":")" +
                      interrupted +
                      R"(","content_index":0,"audio_end_ms":20})"));
    CHECK(client.Next(&truncated));
    log.push_back(truncated);

    CHECK(client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message",)"
        R"("role":"user","content":[{"type":"input_text",)"
        R"("text":"Go on."}]}})"));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");
  }
  server.stop();
  worker.join();

  CHECK(!interrupted.empty() && !answer.empty() && interrupted != answer);
  if (truncated.member_str("type") != "conversation.item.truncated")
    std::fprintf(stderr, "voice_chain_test: truncate answered %s\n",
                 truncated.dump().c_str());
  CHECK(truncated.member_str("type") == "conversation.item.truncated");
  CHECK(truncated.member_str("item_id") == interrupted);
  CHECK(Count(log, "error") == 0);
  // The third request holds the interrupted reply as heard, the answer whole.
  const auto& requests = chat.Requests();
  CHECK(requests.size() == 3);
  const auto third = chat.Body(2);
  const auto& sent = third.find("messages")->items();
  CHECK(sent.size() == 5);
  CHECK(sent[0].member_str("content") == "Tell a story.");
  CHECK(sent[1].member_str("role") == "assistant" &&
        sent[1].member_str("content") == "First one.");
  CHECK(sent[2].member_str("content") == "stop there");
  CHECK(sent[3].member_str("role") == "assistant" &&
        sent[3].member_str("content") == "Fine.");
  CHECK(sent[4].member_str("content") == "Go on.");
  // Negative control: the second request, before the truncation, held the
  // interrupted reply's two spoken sentences.
  const auto second = chat.Body(1);
  CHECK(second.find("messages")->items()[1].member_str("content") ==
        "First one. Second one here.");
}

// The server side of the voice delegate's re-entry vectors. The re-entry
// policy stays in the client, which replays the same file. Each vector's events
// and expected actions, merged by time (an event before an action at the same
// time), become what a client sends:
// - a user turn: audio, then a commit;
// - a reply to it: response.create;
// - an injected job result: a tagged user-text item, then response.create;
// - a barge-in during the spoken result: response.cancel, then a truncate.
// The chat server's requests must hold the conversation in that order.
constexpr std::string_view kVectorsSha256 =
    "bfde2ba9c60e6957c6daf811f48141cd4bc2a125fdab86992e77923be9ad09e4";

enum class StepKind { kTyped, kAudio, kRespond, kInject, kBargeIn };
struct Step {
  StepKind kind;
  std::string text;  // the tagged item of an injection
  bool barged{false};
};

std::vector<Step> PlanVector(const json::Value& vector) {
  struct Entry {
    double t;
    int order;  // events first at the same time, then actions
    const json::Value* value;
  };
  std::vector<Entry> line;
  for (const auto& event : vector.find("events")->items())
    line.push_back({event.member_double("t"), 0, &event});
  std::set<std::string> partial;  // jobs whose spoken result is cut
  for (const auto& action : vector.find("expect")->items()) {
    line.push_back({action.member_double("t"), 1, &action});
    if (action.member_str("action") == "heard" &&
        action.member_str("heard") == "partial")
      partial.insert(action.member_str("job"));
  }
  std::stable_sort(line.begin(), line.end(), [](const auto& a, const auto& b) {
    return a.t != b.t ? a.t < b.t : a.order < b.order;
  });
  std::vector<Step> steps;
  bool turn = false;      // a committed user turn awaits its reply
  bool injected = false;  // the next response.created is an injection's
  for (const auto& entry : line) {
    const auto& value = *entry.value;
    if (entry.order == 1) {
      const auto action = value.member_str("action");
      if (action == "inject") {
        steps.push_back({StepKind::kInject, value.member_str("text"),
                         partial.contains(value.member_str("job"))});
        injected = true;
      } else if (action == "heard" && value.member_str("heard") == "partial") {
        steps.push_back({StepKind::kBargeIn, {}});
      }
      continue;  // heard full and drop send nothing
    }
    const auto type = value.member_str("type");
    if (type == "input_audio_buffer.speech_stopped") {
      steps.push_back({StepKind::kAudio, {}});
      turn = true;
    } else if (type == "response.created") {
      if (injected) {
        injected = false;
      } else if (turn) {
        steps.push_back({StepKind::kRespond, {}});
        turn = false;
      } else {
        // A reply already under way when the vector starts.
        steps.push_back({StepKind::kTyped, {}});
      }
    }
  }
  return steps;
}

using History = std::vector<std::pair<std::string, std::string>>;

void ReplayVector(const json::Value& vector) {
  const auto name = vector.member_str("name");
  const auto steps = PlanVector(vector);
  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  const std::vector<std::string> ok{head, HexChunk(Content("Ok.") + Finish()),
                                    "0\r\n\r\n"};
  // The canned replies, and the history each chat request must carry.
  std::vector<std::vector<std::string>> replies;
  std::vector<History> expected;
  History history;
  for (const auto& step : steps) {
    switch (step.kind) {
      case StepKind::kTyped:
        history.emplace_back("user", "Earlier question.");
        expected.push_back(history);
        replies.push_back(ok);
        history.emplace_back("assistant", "Ok.");
        break;
      case StepKind::kAudio:
        history.emplace_back("user", "user speaks");
        break;
      case StepKind::kRespond:
        expected.push_back(history);
        replies.push_back(ok);
        history.emplace_back("assistant", "Ok.");
        break;
      case StepKind::kInject:
        history.emplace_back("user", step.text);
        expected.push_back(history);
        if (step.barged) {
          // Two sentences, then a silent server: the user barges in meanwhile,
          // and the truncate keeps the first sentence (20 ms heard).
          replies.push_back({head, HexChunk(Content("First one. Second one. ")),
                             "@sleep 1500",
                             HexChunk(Content("Third one.") + Finish()),
                             "0\r\n\r\n"});
          history.emplace_back("assistant", "First one.");
        } else {
          replies.push_back(
              {head, HexChunk(Content("Noted.") + Finish()), "0\r\n\r\n"});
          history.emplace_back("assistant", "Noted.");
        }
        break;
      case StepKind::kBargeIn:
        break;
    }
  }
  CannedServer chat(replies);

  auto synth = std::make_shared<FakeSynth>();
  auto holder = std::make_shared<AsrService*>(nullptr);
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [](const gufo::ext::TranscriptionRequest&, const auto&,
             gufo::ext::TranscriptionResult* out, std::string*) {
            out->text = "user speaks";
            out->chunks = 1;
            return true;
          },
      .voice =
          [holder, synth, url = chat.url()](std::uint32_t rate,
                                            std::string* error) {
            return CreateChainConversation(
                {.chat = CreateHttpChainChatClient(url, "main-model"),
                 .transcriber = CreateAsrChainTranscriber(*holder),
                 .synthesizer = synth},
                rate, error);
          }});
  *holder = asr.get();
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  CHECK(server.start(&error));
  std::jthread worker([&] { server.run(); });

  std::vector<json::Value> log;
  std::size_t truncations = 0;
  {
    RealtimeClient client(server.port());
    CHECK(client.ok());
    json::Value event;
    CHECK(client.WaitFor("session.created", &event, &log));
    std::string playing;  // the injected reply the user barges into
    const auto user_text = [&](const std::string& text) {
      auto quoted = json::Value::object();
      quoted["text"] = text;
      return client.Text(
          R"({"type":"conversation.item.create","item":{"type":"message",)"
          R"("role":"user","content":[{"type":"input_text","text":)" +
          quoted.find("text")->dump() + "}]}}");
    };
    const auto completed = [&] {
      CHECK(client.WaitFor("response.done", &event, &log));
      CHECK(event.find("response")->member_str("status") == "completed");
    };
    for (const auto& step : steps) {
      switch (step.kind) {
        case StepKind::kTyped:
          CHECK(user_text("Earlier question."));
          CHECK(client.Text(R"({"type":"response.create"})"));
          completed();
          break;
        case StepKind::kAudio: {
          std::string pcm(24000 * 2, '\0');
          for (std::size_t i = 0; i < pcm.size(); i += 2)
            pcm[i + 1] = static_cast<char>(i % 200 < 100 ? 0x20 : 0xE0);
          auto append = json::Value::object();
          append["type"] = "input_audio_buffer.append";
          append["audio"] = EncodeAudioBase64(pcm);
          CHECK(client.Text(append.dump()));
          CHECK(client.Text(R"({"type":"input_audio_buffer.commit"})"));
          CHECK(client.WaitFor("input_audio_buffer.committed", &event, &log));
          break;
        }
        case StepKind::kRespond:
          CHECK(client.Text(R"({"type":"response.create"})"));
          completed();
          break;
        case StepKind::kInject:
          CHECK(user_text(step.text));
          CHECK(client.Text(R"({"type":"response.create"})"));
          if (step.barged) {
            CHECK(client.WaitFor("response.output_item.added", &event, &log));
            playing = event.find("item")->member_str("id");
            for (int i = 0; i < 4; ++i)
              CHECK(
                  client.WaitFor("response.output_audio.delta", &event, &log));
          } else {
            completed();
          }
          break;
        case StepKind::kBargeIn: {
          CHECK(!playing.empty());
          CHECK(client.Text(R"({"type":"response.cancel"})"));
          CHECK(client.WaitFor("response.done", &event, &log));
          CHECK(event.find("response")->member_str("status") == "cancelled");
          CHECK(client.Text(
              R"({"type":"conversation.item.truncate","item_id":")" + playing +
              R"(","content_index":0,"audio_end_ms":20})"));
          json::Value truncated;
          CHECK(client.Next(&truncated));
          log.push_back(truncated);
          CHECK(truncated.member_str("type") == "conversation.item.truncated");
          CHECK(truncated.member_str("item_id") == playing);
          ++truncations;
          playing.clear();
          break;
        }
      }
    }
  }
  server.stop();
  worker.join();

  CHECK(Count(log, "error") == 0);
  const auto& requests = chat.Requests();
  if (requests.size() != expected.size())
    std::fprintf(stderr,
                 "voice_chain_test: vector '%s': %zu chat requests, want %zu\n",
                 name.c_str(), requests.size(), expected.size());
  CHECK(requests.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto body = chat.Body(i);
    const auto& sent = body.find("messages")->items();
    bool same = sent.size() == expected[i].size();
    for (std::size_t m = 0; same && m < sent.size(); ++m)
      same = sent[m].member_str("role") == expected[i][m].first &&
             sent[m].member_str("content") == expected[i][m].second;
    if (!same)
      std::fprintf(stderr,
                   "voice_chain_test: vector '%s', request %zu sent %s\n",
                   name.c_str(), i, body.find("messages")->dump().c_str());
    CHECK(same);
  }
  std::size_t cut = 0;
  for (const auto& step : steps)
    cut += step.kind == StepKind::kBargeIn ? 1 : 0;
  CHECK(truncations == cut);
}

void ReentryVectors() {
  const std::filesystem::path path = VOICE_REENTRY_VECTORS;
  // A byte-for-byte copy of the client's re-entry vectors, pinned here;
  // update the copy and the pin together.
  CHECK(gufo::crypto::Sha256FileHex(path) == kVectorsSha256);
  std::ifstream in(path, std::ios::binary);
  std::stringstream text;
  text << in.rdbuf();
  const auto file = json::parse(text.str());
  CHECK(file.find("schema")->as_size() == 1);
  const auto& vectors = file.find("vectors")->items();
  CHECK(vectors.size() == 10);
  std::size_t injections = 0, cuts = 0;
  for (const auto& vector : vectors) {
    for (const auto& step : PlanVector(vector)) {
      injections += step.kind == StepKind::kInject ? 1 : 0;
      cuts += step.kind == StepKind::kBargeIn ? 1 : 0;
    }
    ReplayVector(vector);
  }
  // Negative control on the planner: the file's nine injections and one
  // barge-in are all replayed.
  CHECK(injections == 9 && cuts == 1);
}

// A delegate_task call answered at once with the job's id (the job layer
// returns before admission), then a spoken acknowledgement.
void RealtimeDelegateTaskImmediateOutput() {
  auto call = json::Value::object();
  call["tool_calls"] = json::parse(
      R"([{"index":0,"id":"call_dt","type":"function","function":{"name":"delegate_task","arguments":"{\"task\":\"check which tests fail on main\"}"}}])");
  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  CannedServer chat(std::vector<std::vector<std::string>>{
      {head, HexChunk(Chunk(call) + Finish("tool_calls")), "0\r\n\r\n"},
      {head, HexChunk(Content("Started.") + Finish()), "0\r\n\r\n"}});
  auto synth = std::make_shared<FakeSynth>();
  auto holder = std::make_shared<AsrService*>(nullptr);
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [](const gufo::ext::TranscriptionRequest&, const auto&,
             gufo::ext::TranscriptionResult* out, std::string*) {
            out->text = "unused";
            out->chunks = 1;
            return true;
          },
      .voice =
          [holder, synth, url = chat.url()](std::uint32_t rate,
                                            std::string* error) {
            return CreateChainConversation(
                {.chat = CreateHttpChainChatClient(url, "main-model"),
                 .transcriber = CreateAsrChainTranscriber(*holder),
                 .synthesizer = synth},
                rate, error);
          }});
  *holder = asr.get();
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  CHECK(server.start(&error));
  std::jthread worker([&] { server.run(); });
  std::vector<json::Value> log;
  std::string call_id;
  {
    RealtimeClient client(server.port());
    CHECK(client.ok());
    json::Value event;
    CHECK(client.WaitFor("session.created", &event, &log));
    CHECK(client.Text(
        R"({"type":"session.update","session":{"type":"realtime",)"
        R"("tools":[{"type":"function","name":"delegate_task","description":"Start a background task",)"
        R"("parameters":{"type":"object"}}]}})"));
    CHECK(client.WaitFor("session.updated", &event, &log));
    CHECK(client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message",)"
        R"("role":"user","content":[{"type":"input_text",)"
        R"("text":"Check which tests fail on main."}]}})"));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(
        client.WaitFor("response.function_call_arguments.done", &event, &log));
    CHECK(event.member_str("name") == "delegate_task");
    call_id = event.member_str("call_id");
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");
    auto output = json::Value::object();
    output["type"] = "conversation.item.create";
    output["item"] = json::Value::object();
    output["item"]["type"] = "function_call_output";
    output["item"]["call_id"] = call_id;
    output["item"]["output"] = R"({"job":"j1a2b3c","status":"queued"})";
    CHECK(client.Text(output.dump()));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");
  }
  server.stop();
  worker.join();
  CHECK(!call_id.empty() && Count(log, "error") == 0);
  CHECK((synth->texts == std::vector<std::string>{"Started."}));
  CHECK(chat.Requests().size() == 2);
  const auto second = chat.Body(1);
  const auto& sent = second.find("messages")->items();
  if (sent.size() != 3 || sent[1].member_str("role") != "assistant")
    std::fprintf(stderr, "voice_chain_test: delegate_task request 1 sent %s\n",
                 second.find("messages")->dump().c_str());
  CHECK(sent.size() == 3);
  CHECK(sent[1].member_str("role") == "assistant" &&
        sent[1].find("tool_calls")->items()[0].member_str("id") == "call_dt");
  CHECK(sent[2].member_str("role") == "tool" &&
        sent[2].member_str("tool_call_id") == "call_dt" &&
        sent[2].member_str("content") ==
            R"({"job":"j1a2b3c","status":"queued"})");
}

// The voice process's speech routes speak with the chain's TTS. A plain
// HTTP exchange on loopback: (status code, body).
std::pair<int, std::string> HttpExchange(int port, const std::string& request) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0 && net::SetSocketTimeouts(fd, 10'000));
  sockaddr_in address{.sin_family = AF_INET,
                      .sin_port = htons(static_cast<std::uint16_t>(port)),
                      .sin_addr = {},
                      .sin_zero = {}};
  CHECK(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
  CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) ==
        0);
  CHECK(net::SendNoSignal(fd, request.data(), request.size()) ==
        static_cast<std::ptrdiff_t>(request.size()));
  std::string response;
  char buffer[4096];
  // A WebSocket upgrade stays open: its headers are enough.
  const bool upgrade = request.find("Upgrade: websocket") != std::string::npos;
  while (true) {
    const auto got = ::recv(fd, buffer, sizeof(buffer), 0);
    if (got <= 0)
      break;
    response.append(buffer, std::size_t(got));
    if (upgrade && response.find("\r\n\r\n") != std::string::npos)
      break;
  }
  ::shutdown(fd, SHUT_RDWR);
  net::CloseSocket(fd);
  const auto space = response.find(' ');
  const int code =
      space == std::string::npos ? 0 : std::atoi(response.c_str() + space + 1);
  const auto end = response.find("\r\n\r\n");
  return {code,
          end == std::string::npos ? std::string{} : response.substr(end + 4)};
}

std::pair<int, std::string> PostSpeech(int port, const std::string& body) {
  return HttpExchange(port,
                      "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) +
                          "\r\nConnection: close\r\n\r\n" + body);
}

void SpeechRoutesShareTheChainTts() {
  // A fake Qwen3-TTS runner: each synthesis takes 150 ms, and the test records
  // the speaker and the most syntheses ever running at once.
  struct Rig {
    std::mutex mutex;
    int running{0}, most{0};
    std::vector<std::string> speakers;
  };
  auto rig = std::make_shared<Rig>();
  auto tts = std::make_shared<TtsService>(TtsServiceOptions{
      .model_root = {},
      .validate_model = false,
      .model_id = "qwen3-tts",
      .voices = {"vivian", "ryan"},
      .runner =
          [rig](const gufo::ext::SynthesisRequest& request,
                const gufo::ext::CancellationCheck&,
                gufo::ext::SynthesisResult* result, std::string*) {
            {
              const std::lock_guard lock(rig->mutex);
              rig->speakers.push_back(request.speaker);
              rig->most = std::max(rig->most, ++rig->running);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            result->sample_rate = 24000;
            result->samples.assign(2400, 0.25F);
            result->sample_count = result->samples.size();
            if (request.on_audio)
              (void)request.on_audio(result->samples);
            {
              const std::lock_guard lock(rig->mutex);
              --rig->running;
            }
            return true;
          },
      // As serve asr sets it: the chain's speaker. Not "vivian", the
      // request's own default, so an ignored default cannot pass.
      .default_voice = "ryan",
  });
  CHECK(tts->ready());

  const std::string head =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  CannedServer chat(std::vector<std::vector<std::string>>{
      {head, HexChunk(Content("One. Two. Three.") + Finish()), "0\r\n\r\n"}});
  auto holder = std::make_shared<AsrService*>(nullptr);
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [](const gufo::ext::TranscriptionRequest&, const auto&,
             gufo::ext::TranscriptionResult* out, std::string*) {
            out->text = "unused";
            out->chunks = 1;
            return true;
          },
      .voice =
          [holder, tts, url = chat.url()](std::uint32_t rate,
                                          std::string* error) {
            return CreateChainConversation(
                {.chat = CreateHttpChainChatClient(url, "main-model"),
                 .transcriber = CreateAsrChainTranscriber(*holder),
                 .synthesizer = CreateTtsChainSynthesizer(tts, "ryan")},
                rate, error);
          }});
  *holder = asr.get();
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, tts, asr, {});
  std::string error;
  CHECK(server.start(&error));
  std::jthread worker([&] { server.run(); });

  // 1. No voice named: the chain's speaker.
  auto [code, audio] = PostSpeech(
      server.port(),
      R"({"model":"qwen3-tts","input":"Hello there.","response_format":"wav"})");
  if (code != 200)
    std::fprintf(stderr, "voice_chain_test: speech answered %d %s\n", code,
                 audio.substr(0, 300).c_str());
  CHECK(code == 200 && audio.size() > 44);
  {
    const std::lock_guard lock(rig->mutex);
    CHECK(!rig->speakers.empty() && rig->speakers.back() == "ryan");
  }
  // 2. A named voice is honoured.
  std::tie(code, audio) = PostSpeech(
      server.port(),
      R"({"model":"qwen3-tts","input":"Hi.","voice":"vivian","response_format":"wav"})");
  CHECK(code == 200);
  {
    const std::lock_guard lock(rig->mutex);
    CHECK(rig->speakers.back() == "vivian");
  }
  // 3. The streaming route upgrades.
  CHECK(
      HttpExchange(server.port(),
                   "GET /v1/audio/speech/stream HTTP/1.1\r\nHost: localhost\r\n"
                   "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                   "Sec-WebSocket-Version: 13\r\n"
                   "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
          .first == 101);

  // 4. A speech request during a realtime reply waits for the gate: the two
  //    never synthesise at once, and both finish.
  std::vector<json::Value> log;
  int during = 0;
  {
    RealtimeClient client(server.port());
    CHECK(client.ok());
    json::Value event;
    CHECK(client.WaitFor("session.created", &event, &log));
    CHECK(client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message",)"
        R"("role":"user","content":[{"type":"input_text","text":"Count."}]}})"));
    CHECK(client.Text(R"({"type":"response.create"})"));
    CHECK(client.WaitFor("response.output_audio.delta", &event, &log));
    std::thread speech([&] {
      during =
          PostSpeech(
              server.port(),
              R"({"model":"qwen3-tts","input":"Meanwhile.","response_format":"wav"})")
              .first;
    });
    CHECK(client.WaitFor("response.done", &event, &log));
    CHECK(event.find("response")->member_str("status") == "completed");
    speech.join();
  }
  server.stop();
  worker.join();
  CHECK(during == 200);
  CHECK(Count(log, "error") == 0);
  {
    const std::lock_guard lock(rig->mutex);
    // Two speech requests, three sentences, one more speech request.
    CHECK(rig->speakers.size() == 6);
    if (rig->most != 1)
      std::fprintf(stderr, "voice_chain_test: %d syntheses ran at once\n",
                   rig->most);
    CHECK(rig->most == 1);
  }

  // 5. Negative control: an asr server without a TTS has no speech route.
  HttpServer plain("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  CHECK(plain.start(&error));
  std::jthread plain_worker([&] { plain.run(); });
  CHECK(
      PostSpeech(plain.port(), R"({"model":"qwen3-tts","input":"x"})").first ==
      503);
  plain.stop();
  plain_worker.join();
}

}  // namespace

int main(int argc, char** argv) {
  // "reentry": only the delegate re-entry cases, so a mutant must fail one
  // of them rather than an earlier case.
  if (argc > 1 && std::string_view(argv[1]) == "reentry") {
    RealtimeDelegateTaskImmediateOutput();
    ReentryVectors();
    std::puts("voice_chain_test: reentry ok");
    return 0;
  }
  // "speech": only the speech-route case (its mutants must fail it).
  if (argc > 1 && std::string_view(argv[1]) == "speech") {
    SpeechRoutesShareTheChainTts();
    std::puts("voice_chain_test: speech ok");
    return 0;
  }
  SpokenTurnStreamsTextAndSpeech();
  TextTurn();
  ToolCallThenAnswer();
  CancelMidReply();
  TruncateKeepsHeardSentences();
  TruncateEarlierReply();
  ChatErrorFailsRespond();
  EmptyCommit();
  ResponseOptions();
  VoicesAndDeletion();
  SseParsing();
  HttpClientStreams();
  HttpClientErrors();
  HttpClientCancelsWhileSilent();
  RealtimeSpokenToolRoundTrip();
  RealtimeTruncateAfterNextTurn();
  RealtimeDelegateTaskImmediateOutput();
  ReentryVectors();
  SpeechRoutesShareTheChainTts();
  std::puts("voice_chain_test: ok");
  return 0;
}
