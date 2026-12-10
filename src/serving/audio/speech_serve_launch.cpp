#include "src/serving/audio/speech_serve_launch.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/tts_service.hpp"
#include "src/serving/audio/voice_chain.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
namespace {

std::optional<std::string> ReadTextFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::string text{std::istreambuf_iterator<char>(file),
                   std::istreambuf_iterator<char>()};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  return text;
}

// Resolve a `--voice-text` value: an existing file is read for its contents,
// anything else is taken as the transcript itself.
std::string ResolveReferenceText(const std::string& value) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) {
    if (const auto text = ReadTextFile(std::filesystem::path(value))) {
      return *text;
    }
  }
  return value;
}

// Build the registered voices from `--voice NAME=WAV` and the optional
// `--voice-text NAME=<text|path>` overrides. Resolution happens after parsing
// so the two flags may appear in any order.
bool BuildVoicePresets(
    const std::vector<std::pair<std::string, std::string>>& voice_specs,
    const std::map<std::string, std::string>& text_specs,
    const std::map<std::string, std::string>& language_specs,
    std::map<std::string, TtsVoicePreset>* presets, std::string* error) {
  for (const auto& [name, wav] : voice_specs) {
    if (presets->contains(name)) {
      *error = "duplicate --voice name '" + name + "'";
      return false;
    }
    const std::filesystem::path wav_path(wav);
    std::ifstream wav_file(wav_path, std::ios::binary);
    if (!wav_file) {
      *error = "cannot open voice reference " + wav_path.string();
      return false;
    }
    const std::vector<char> wav_bytes{std::istreambuf_iterator<char>(wav_file),
                                      std::istreambuf_iterator<char>()};

    TtsVoicePreset preset;
    std::string decode_error;
    if (!DecodeWav(std::as_bytes(std::span<const char>(wav_bytes)),
                   &preset.reference_audio, &decode_error)) {
      *error = wav_path.string() + ": " + decode_error;
      return false;
    }

    // An explicit --voice-text wins; otherwise fall back to a `.txt` sidecar
    // beside the WAV. With neither, the voice clones from the speaker
    // embedding alone, which needs no transcript.
    if (const auto override_text = text_specs.find(name);
        override_text != text_specs.end()) {
      preset.reference_text = ResolveReferenceText(override_text->second);
    } else {
      std::filesystem::path sidecar = wav_path;
      sidecar.replace_extension(".txt");
      if (const auto text = ReadTextFile(sidecar)) {
        preset.reference_text = *text;
      }
    }
    preset.speaker_embedding_only = preset.reference_text.empty();
    if (const auto language = language_specs.find(name);
        language != language_specs.end()) {
      preset.language = language->second;
    }
    presets->emplace(name, std::move(preset));
  }

  for (const auto& [name, unused] : text_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-text names unknown voice '" + name + "'";
      return false;
    }
  }
  for (const auto& [name, unused] : language_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-lang names unknown voice '" + name + "'";
      return false;
    }
  }
  return true;
}

// `serve asr --voice-chain-*`: whether any is given, after checking that
// the required ones come together.
std::optional<bool> VoiceChainRequested(const SpeechServeConfig& config) {
  const bool any =
      !config.voice_chain_llm.empty() || !config.voice_chain_model.empty() ||
      !config.voice_chain_tts.empty() || !config.voice_chain_voice.empty();
  if (!any)
    return false;
  if (config.voice_chain_llm.empty() || config.voice_chain_model.empty() ||
      config.voice_chain_tts.empty()) {
    std::cerr << "Error: --voice-chain-llm, --voice-chain-model and "
                 "--voice-chain-tts are required together\n";
    return std::nullopt;
  }
  if (!config.voice_chain_llm.starts_with("http://") &&
      !config.voice_chain_llm.starts_with("https://")) {
    std::cerr << "Error: --voice-chain-llm must be an http:// or https:// "
                 "URL\n";
    return std::nullopt;
  }
  return true;
}

// `serve asr --realtime-event-log-*`: the log's options, after checking
// them; nullopt after reporting the error.
std::optional<RealtimeEventLogOptions> EventLogOptions(
    const SpeechServeConfig& config) {
  constexpr std::uint64_t kMaxMib = std::uint64_t{1} << 20;
  if (config.realtime_event_log_max_mib == 0 ||
      config.realtime_event_log_max_mib > kMaxMib) {
    std::cerr << "Error: --realtime-event-log-max-mib must be between 1 and "
              << kMaxMib << '\n';
    return std::nullopt;
  }
  RealtimeEventLogOptions options{
      .dir = config.realtime_event_log_dir,
      .max_bytes = config.realtime_event_log_max_mib << 20};
  std::error_code error;
  if (!options.dir.empty() &&
      !std::filesystem::is_directory(options.dir, error)) {
    std::cerr << "Error: --realtime-event-log-dir must be an existing "
                 "directory: "
              << options.dir.string() << '\n';
    return std::nullopt;
  }
  return options;
}

// Loads the chain's TTS model and picks its speaker; null after reporting
// the error.
std::shared_ptr<TtsService> LoadVoiceChainTts(const SpeechServeConfig& config,
                                              std::string* speaker,
                                              int* exit_code) {
  std::shared_ptr<TtsService> tts;
  *exit_code = 1;
  try {
    tts = std::make_shared<TtsService>(TtsServiceOptions{
        .model_root = config.voice_chain_tts,
        .projector_path = {},
        .provider_options = {},
        .native_context_tokens = 4096,
        .validate_model = true,
        .model_id = {},
        .model_aliases = {},
        .voices = {},
        .voice_presets = {},
        .runner = {},
        .concurrent = false,
        // The speech routes speak with the conversation's voice by default.
        .default_voice = config.voice_chain_voice.empty()
                             ? std::string("vivian")
                             : config.voice_chain_voice,
    });
  } catch (const std::exception& error) {
    std::cerr << "Error loading --voice-chain-tts: " << error.what() << '\n';
    return nullptr;
  }
  if (!tts->ready()) {
    std::cerr << "Error enabling --voice-chain-tts: "
              << tts->initialization_error() << '\n';
    return nullptr;
  }
  const auto& conditioning = tts->conditioning();
  const auto voices = tts->voices();
  if (!conditioning.unconditioned ||
      conditioning.instructions == ext::TtsConditioningMode::kRequired ||
      voices.empty()) {
    std::cerr << "Error: --voice-chain-tts must be a Qwen3-TTS CustomVoice "
                 "model with named speakers\n";
    return nullptr;
  }
  *speaker = config.voice_chain_voice;
  if (speaker->empty())
    *speaker = std::ranges::find(voices, "vivian") != voices.end()
                   ? std::string("vivian")
                   : voices.front();
  if (std::ranges::find(voices, *speaker) == voices.end()) {
    std::string names;
    for (const auto& name : voices)
      names += (names.empty() ? "" : ", ") + name;
    std::cerr << "Error: --voice-chain-voice '" << *speaker
              << "' is not a speaker of the TTS model (" << names << ")\n";
    *exit_code = 2;
    return nullptr;
  }
  return tts;
}

}  // namespace

std::optional<ServeResult> LaunchSpeechServer(ServeLaunchContext& context,
                                              SpeechServeConfig& config) {
  const bool is_tts = config.tts;
  const std::string subcommand = is_tts ? "tts" : "asr";
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  // The queue cap is fixed by the first HIP dispatch, so the provider is
  // found here from the model files alone, by the probe the service runs to
  // select it.
  std::uint32_t provider_hardware_queues = 0;
  if (!config.model.empty()) {
    const std::string model_root = config.model.string();
    std::string provider_id;
    if (is_tts) {
      if (const auto* found = ext::ProbeTtsProvider(model_root))
        provider_id = found->id;
    } else if (const auto* found = ext::ProbeAsrProvider(model_root)) {
      provider_id = found->id;
    }
    for (const auto& info : context.registry().Providers()) {
      if (!provider_id.empty() && info.id == provider_id)
        provider_hardware_queues = info.hardware_queues;
    }
  }
  if (!context.PrepareServerOptions(subcommand, provider_hardware_queues))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for " << subcommand
              << " server\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.context < (is_tts ? 1U : 32U)) {
    std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
              << '\n';
    return ServeResult{.exit_code = 2};
  }
  const auto voice_chain = VoiceChainRequested(config);
  if (!voice_chain)
    return ServeResult{.exit_code = 2};
  const auto event_log = is_tts ? std::optional(RealtimeEventLogOptions{})
                                : EventLogOptions(config);
  if (!event_log)
    return ServeResult{.exit_code = 2};
  ModelLoadLog load_log(subcommand, config.model);
  const auto& names = config.served_model_names;
  if (is_tts) {
    std::map<std::string, TtsVoicePreset> voice_presets;
    std::string error;
    if (!BuildVoicePresets(config.voice_specs, config.voice_text_specs,
                           config.voice_lang_specs, &voice_presets, &error)) {
      std::cerr << "Error: " << error << '\n';
      return ServeResult{.exit_code = 2};
    }
    try {
      context.services().tts = std::make_shared<TtsService>(TtsServiceOptions{
          .model_root = config.model,
          .projector_path = config.mmproj,
          .provider_options = *provider_options,
          .native_context_tokens = config.context,
          .validate_model = true,
          .model_id = PrimaryModelName(names),
          .model_aliases = ModelAliases(names),
          .voices = {},
          .voice_presets = std::move(voice_presets),
          .runner = {},
      });
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!context.services().tts->ready()) {
      std::cerr << "Error enabling Qwen3-TTS service: "
                << context.services().tts->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    load_log.Complete(
        "model=" + context.services().tts->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  } else {
    AsrServiceOptions asr_options{
        .model_root = config.model,
        .projector_path = config.mmproj,
        .provider_options = *provider_options,
        .native_context_tokens = config.context,
        .validate_model = true,
        .model_id = PrimaryModelName(names),
        .model_aliases = ModelAliases(names),
        .runner = {},
        .realtime_event_log = *event_log,
    };
    // The chain transcribes with the service it is part of, which exists
    // only once constructed; conversations open after that.
    auto chain_asr = std::make_shared<AsrService*>(nullptr);
    std::string chain_speaker;
    if (*voice_chain) {
      int exit_code = 1;
      auto chain_tts = LoadVoiceChainTts(config, &chain_speaker, &exit_code);
      if (!chain_tts)
        return ServeResult{.exit_code = exit_code};
      // The same TTS also serves /v1/audio/speech and /v1/audio/speech/stream;
      // its one-at-a-time gate serialises those with the conversation's
      // replies, first come.
      context.services().tts = chain_tts;
      asr_options.voice =
          [chain_asr,
           chat = CreateHttpChainChatClient(config.voice_chain_llm,
                                            config.voice_chain_model),
           synthesizer = CreateTtsChainSynthesizer(chain_tts, chain_speaker)](
              std::uint32_t rate,
              std::string* error) -> std::unique_ptr<VoiceConversation> {
        if (*chain_asr == nullptr) {
          *error = "the ASR service is not ready";
          return nullptr;
        }
        return CreateChainConversation(
            {.chat = chat,
             .transcriber = CreateAsrChainTranscriber(*chain_asr),
             .synthesizer = synthesizer},
            rate, error);
      };
    }
    try {
      context.services().asr =
          std::make_shared<AsrService>(std::move(asr_options));
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!context.services().asr->ready()) {
      std::cerr << "Error enabling Qwen3-ASR service: "
                << context.services().asr->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    *chain_asr = context.services().asr.get();
    if (*voice_chain)
      Logger::Info("asr", "event=voice_chain llm=" + config.voice_chain_llm +
                              " model=" + config.voice_chain_model +
                              " tts=" + config.voice_chain_tts.string() +
                              " voice=" + chain_speaker);
    if (!event_log->dir.empty())
      Logger::Info(
          "asr",
          "event=realtime_event_log dir=" + event_log->dir.string() +
              " max_mib=" + std::to_string(config.realtime_event_log_max_mib));
    load_log.Complete(
        "model=" + context.services().asr->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  }
  return std::nullopt;
}

}  // namespace gufo::server
