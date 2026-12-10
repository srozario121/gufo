#ifndef GUFO_SERVER_REALTIME_EVENT_LOG_HPP_
#define GUFO_SERVER_REALTIME_EVENT_LOG_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace gufo::server {

/// `serve asr --realtime-event-log-dir DIR --realtime-event-log-max-mib N`.
struct RealtimeEventLogOptions {
  /// Existing directory for the logs; empty turns the log off.
  std::filesystem::path dir;
  /// A log that would grow past this ends with a log.truncated line.
  std::uint64_t max_bytes{std::uint64_t{64} << 20};
};

/// The wire events of one realtime conversation as JSON lines, for offline
/// inspection and tracing. The file is <dir>/<log_id>.jsonl.part while the
/// session runs and is renamed to <log_id>.jsonl when it closes, so a reader
/// of *.jsonl sees only complete logs; log_id is "<open>-<request_id>", with
/// <open> the first line's ts_us, since request IDs repeat across processes.
/// Each line is
///   {"v":1,"ts_us":<unix microseconds>,"dir":"in"|"out"|"meta","event":{...}}
/// where "in" and "out" carry the client's and the server's events as sent,
/// except that audio is reduced to its size: input_audio_buffer.append's
/// "audio" becomes "audio_bytes" and response.output_audio.delta's "delta"
/// becomes "delta_bytes" (decoded bytes). The first line is the meta event
/// log.opened (log_id, request_id, model, user_agent, peer) and the last is
/// log.closed, or log.truncated when the size cap
/// was reached. A failed write turns the log off for the session with one
/// warning; it never affects the conversation. Thread-safe.
class RealtimeEventLog {
public:
  enum class Direction { kIn, kOut };
  struct Session {
    std::string request_id;
    std::string model;
    std::string user_agent;
    std::string peer;
  };

  /// The session's log, or nullptr when options.dir is empty or the file
  /// cannot be created (logged once as a warning).
  [[nodiscard]] static std::unique_ptr<RealtimeEventLog> Open(
      const RealtimeEventLogOptions& options, const Session& session);
  ~RealtimeEventLog();

  RealtimeEventLog(const RealtimeEventLog&) = delete;
  RealtimeEventLog& operator=(const RealtimeEventLog&) = delete;
  RealtimeEventLog(RealtimeEventLog&&) = delete;
  RealtimeEventLog& operator=(RealtimeEventLog&&) = delete;

  /// Records one raw wire event, timestamped now.
  void Record(Direction direction, std::string_view raw) noexcept;
  /// Ends the log with log.closed (unless truncated) and publishes it; later
  /// records are ignored.
  void Close() noexcept;

  /// The event as logged: a JSON object with its audio reduced to sizes.
  [[nodiscard]] static std::string Reduce(std::string_view raw);

private:
  RealtimeEventLog(int fd, std::filesystem::path part,
                   std::filesystem::path final_path, std::uint64_t max_bytes);
  // ts_us 0: now.
  bool WriteLine(std::string_view dir, std::string_view event,
                 std::int64_t ts_us = 0);
  void Disable(const char* why) noexcept;
  void Warn(const char* event, const char* why) noexcept;

  std::mutex mutex_;
  int fd_;
  std::filesystem::path part_, final_;
  std::uint64_t max_bytes_;
  std::uint64_t written_{0};
  bool truncated_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_REALTIME_EVENT_LOG_HPP_
