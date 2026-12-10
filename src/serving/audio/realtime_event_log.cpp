#include "src/serving/audio/realtime_event_log.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <utility>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

std::int64_t UnixMicros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// Decoded size of a base64 payload, without decoding it.
std::size_t Base64Bytes(std::string_view text) {
  while (!text.empty() && text.back() == '=')
    text.remove_suffix(1);
  return text.size() * 3 / 4;
}

// The event without `field`, with `size_field` (the decoded size of the
// base64 in `field`) appended.
json::Value WithoutAudio(const json::Value& event, const std::string& field,
                         const std::string& size_field) {
  auto out = json::Value::object();
  std::size_t bytes = 0;
  for (const auto& [key, value] : event.members()) {
    if (key == field) {
      bytes = value.is_string() ? Base64Bytes(value.str()) : 0;
      continue;
    }
    out.append_member(key, value);
  }
  out.append_member(size_field, json::Value(bytes));
  return out;
}

bool WriteAll(int fd, std::string_view bytes) {
  while (!bytes.empty()) {
    const auto n = ::write(fd, bytes.data(), bytes.size());
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return false;
    bytes.remove_prefix(static_cast<std::size_t>(n));
  }
  return true;
}

}  // namespace

std::unique_ptr<RealtimeEventLog> RealtimeEventLog::Open(
    const RealtimeEventLogOptions& options, const Session& session) {
  if (options.dir.empty())
    return nullptr;
  const auto& id = session.request_id;
  if (id.empty() || id.find('/') != std::string::npos || id.front() == '.') {
    Logger::Warn("asr", "request=" + id +
                            " event=realtime_event_log_off reason=request id "
                            "is not a file name");
    return nullptr;
  }
  // Named <open time>-<request id>: request IDs repeat across processes,
  // and a log from an earlier one must not block or be replaced by this one.
  std::int64_t opened_us = UnixMicros();
  std::string log_id;
  std::filesystem::path part;
  int fd = -1;
  for (int attempt = 0; attempt < 8; ++attempt) {
    log_id = std::to_string(opened_us) + "-" + id;
    part = options.dir / (log_id + ".jsonl.part");
    fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
    if (fd >= 0 &&
        ::access((options.dir / (log_id + ".jsonl")).c_str(), F_OK) == 0) {
      // A complete log of this name exists: not this one's name either.
      ::close(fd);
      (void)::unlink(part.c_str());
      fd = -1;
      errno = EEXIST;
    }
    if (fd >= 0 || errno != EEXIST)
      break;
    ++opened_us;  // taken in this microsecond: the next one
  }
  if (fd < 0) {
    Logger::Warn("asr", "request=" + id +
                            " event=realtime_event_log_off path=" +
                            part.string() + " error=" + std::strerror(errno));
    return nullptr;
  }
  // The mode does not depend on the process umask.
  (void)::fchmod(fd, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
  auto final_path = options.dir / (log_id + ".jsonl");
  std::unique_ptr<RealtimeEventLog> log(new RealtimeEventLog(
      fd, std::move(part), std::move(final_path), options.max_bytes));
  auto opened = json::Value::object();
  opened["type"] = "log.opened";
  opened["log_id"] = log_id;
  opened["request_id"] = session.request_id;
  opened["model"] = session.model;
  opened["user_agent"] = session.user_agent;
  opened["peer"] = session.peer;
  const std::lock_guard lock(log->mutex_);
  // The line's time is the one in the file name.
  if (!log->WriteLine("meta", opened.dump(), opened_us))
    return nullptr;
  return log;
}

RealtimeEventLog::RealtimeEventLog(int fd, std::filesystem::path part,
                                   std::filesystem::path final_path,
                                   std::uint64_t max_bytes)
    : fd_(fd),
      part_(std::move(part)),
      final_(std::move(final_path)),
      max_bytes_(max_bytes) {}

RealtimeEventLog::~RealtimeEventLog() {
  Close();
}

std::string RealtimeEventLog::Reduce(std::string_view raw) {
  json::Value event;
  try {
    event = json::parse(raw);
  } catch (const std::exception&) {
    event = json::Value();
  }
  if (!event.is_object()) {
    // Not an event: only its size, as it may hold anything.
    auto out = json::Value::object();
    out["unparsed_bytes"] = json::Value(raw.size());
    return out.dump();
  }
  const auto type = event.member_str("type");
  if (type == "input_audio_buffer.append" && event.contains("audio"))
    return WithoutAudio(event, "audio", "audio_bytes").dump();
  if (type == "response.output_audio.delta" && event.contains("delta"))
    return WithoutAudio(event, "delta", "delta_bytes").dump();
  // As sent, unless it spans lines.
  if (raw.find_first_of("\r\n") != std::string_view::npos)
    return event.dump();
  return std::string(raw);
}

void RealtimeEventLog::Record(Direction direction,
                              std::string_view raw) noexcept {
  const std::lock_guard lock(mutex_);
  if (fd_ < 0 || truncated_)
    return;
  try {
    const auto event = Reduce(raw);
    // A line is the event plus at most 64 bytes of framing.
    if (written_ + event.size() + 64 > max_bytes_) {
      truncated_ = true;
      auto meta = json::Value::object();
      meta["type"] = "log.truncated";
      meta["max_bytes"] = json::Value(max_bytes_);
      (void)WriteLine("meta", meta.dump());
      return;
    }
    (void)WriteLine(direction == Direction::kIn ? "in" : "out", event);
  } catch (...) {
    Disable("out of memory");
  }
}

void RealtimeEventLog::Close() noexcept {
  const std::lock_guard lock(mutex_);
  if (fd_ < 0)
    return;
  try {
    if (!truncated_) {
      auto meta = json::Value::object();
      meta["type"] = "log.closed";
      if (!WriteLine("meta", meta.dump()))
        return;
    }
  } catch (...) {
    Disable("out of memory");
    return;
  }
  const int fd = std::exchange(fd_, -1);
  if (::close(fd) != 0) {
    Warn("realtime_event_log_off", std::strerror(errno));
    (void)::unlink(part_.c_str());
    return;
  }
  // Published atomically, and never over an existing log.
  if (::link(part_.c_str(), final_.c_str()) != 0) {
    Warn("realtime_event_log_kept", std::strerror(errno));
    return;
  }
  (void)::unlink(part_.c_str());
}

bool RealtimeEventLog::WriteLine(std::string_view dir, std::string_view event,
                                 std::int64_t ts_us) {
  std::string line = "{\"v\":1,\"ts_us\":" +
                     std::to_string(ts_us != 0 ? ts_us : UnixMicros()) +
                     ",\"dir\":\"" + std::string(dir) + "\",\"event\":";
  line += event;
  line += "}\n";
  if (!WriteAll(fd_, line)) {
    Disable(std::strerror(errno));
    return false;
  }
  written_ += line.size();
  return true;
}

// Called with mutex_ held (or before the log is shared).
void RealtimeEventLog::Disable(const char* why) noexcept {
  if (fd_ < 0)
    return;
  ::close(std::exchange(fd_, -1));
  (void)::unlink(part_.c_str());
  Warn("realtime_event_log_off", why);
}

void RealtimeEventLog::Warn(const char* event, const char* why) noexcept {
  try {
    Logger::Warn("asr", std::string("event=") + event +
                            " path=" + part_.string() + " error=" + why);
  } catch (...) {
  }
}

}  // namespace gufo::server
