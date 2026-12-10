use super::*;
use crate::provider::Declared;

fn args<'a>(args: &[&'a str]) -> Vec<&'a [u8]> {
    args.iter().map(|arg| arg.as_bytes()).collect()
}

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn declared() -> Vec<Declared> {
    vec![Declared {
        name: b"--fast".to_vec(),
        boolean: true,
        hint: b"VALUE".to_vec(),
        description: b"(p)".to_vec(),
    }]
}

#[test]
fn text_options_keep_defaults_unless_given() {
    let parsed = text::parse(
        &args(&["-m", "a.gguf", "-t", "0.5", "--served-model-name", "x", "--fast", "-j", "2"]),
        &declared(),
        &float,
    )
    .unwrap()
    .unwrap();
    let (server, tokens, config) = parsed;
    assert_eq!(server.session_count, Some(2));
    assert_eq!(tokens, [b"--fast".to_vec()]);
    assert_eq!(config.model, b"a.gguf");
    assert_eq!(config.sampling.temperature, Some(0.5));
    assert_eq!(config.sampling.top_p, None);
    assert_eq!(config.served_model_names, [b"x".to_vec()]);
    assert_eq!(config.max_pending_requests_per_client, None);
}

/// The first line of clap's message, after `error: `.
fn error<T>(result: Result<T, Vec<u8>>) -> String {
    let text = String::from_utf8(result.err().unwrap()).unwrap();
    text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
}

#[test]
fn custom_options_report_their_errors() {
    assert_eq!(
        error(text::parse(
            &args(&["--served-model-name=a", "--served-model-name", "a"]),
            &[],
            &float
        )),
        "duplicate --served-model-name"
    );
    assert_eq!(
        error(text::parse(&args(&["--cache-ram-bytes", "-1"]), &[], &float)),
        "--cache-ram-bytes must be off or a byte count (0 = auto), not '-1'"
    );
    assert_eq!(
        error(rerank::parse(&args(&["--log-level=loud"]), &[], &float)),
        "--log-level must be error, warn, info or debug"
    );
    assert_eq!(
        error(speech::parse(
            b"tts",
            &args(&["--voice-lang", "a=en", "--voice-lang=a=it"]),
            &[],
            &float
        )),
        "duplicate --voice-lang name"
    );
    assert_eq!(
        error(speech::parse(b"tts", &args(&["--voice", "=x"]), &[], &float)),
        "--voice expects NAME=VALUE"
    );
    assert_eq!(
        error(image::parse(&args(&["--lora-default", "a:"]), &[], &float, &float)),
        "--lora-default expects NAME:SCALE"
    );
    assert_eq!(
        error(rerank::parse(&args(&["-j", "1"]), &[], &float)),
        "unexpected argument '-j' found"
    );
    assert_eq!(
        error(text::parse(&args(&["-c", "4294967296"]), &[], &float)),
        "invalid value '4294967296' for '--context <N>': not an unsigned 32-bit integer"
    );
}

#[test]
fn modality_defaults_set_by_the_command_line() {
    let (server, _, config) =
        image::parse(&args(&["--lora-default=a:b:0.5"]), &[], &float, &float).unwrap().unwrap();
    assert_eq!(server.max_request_bytes, Some(32 << 20));
    assert_eq!(config.lora_defaults, [(b"a:b".to_vec(), 0.5)]);
    let (_, _, config) = speech::parse(b"asr", &args(&[]), &[], &float).unwrap().unwrap();
    assert_eq!(config.context, 1024);
    assert!(speech::parse(b"asr", &args(&["--voice", "a=b"]), &[], &float).is_err());
    // The voice chain's options exist for asr only and pass through as given.
    assert!(config.voice_chain_llm.is_empty() && config.voice_chain_tts.is_empty());
    let (_, _, config) = speech::parse(
        b"asr",
        &args(&[
            "--voice-chain-llm=http://127.0.0.1:18091",
            "--voice-chain-model",
            "main",
            "--voice-chain-tts",
            "/models/tts",
            "--voice-chain-voice",
            "ryan",
        ]),
        &[],
        &float,
    )
    .unwrap()
    .unwrap();
    assert_eq!(config.voice_chain_llm, b"http://127.0.0.1:18091");
    assert_eq!(config.voice_chain_model, b"main");
    assert_eq!(config.voice_chain_tts, b"/models/tts");
    assert_eq!(config.voice_chain_voice, b"ryan");
    assert!(speech::parse(b"tts", &args(&["--voice-chain-llm", "x"]), &[], &float).is_err());
    // The realtime event log: asr only, off with the default cap unless given.
    let (_, _, config) = speech::parse(b"asr", &args(&[]), &[], &float).unwrap().unwrap();
    assert!(config.realtime_event_log_dir.is_empty());
    assert_eq!(config.realtime_event_log_max_mib, 64);
    let (_, _, config) = speech::parse(
        b"asr",
        &args(&["--realtime-event-log-dir", "/run/events", "--realtime-event-log-max-mib=8"]),
        &[],
        &float,
    )
    .unwrap()
    .unwrap();
    assert_eq!(config.realtime_event_log_dir, b"/run/events");
    assert_eq!(config.realtime_event_log_max_mib, 8);
    assert!(
        speech::parse(b"tts", &args(&["--realtime-event-log-dir", "/x"]), &[], &float).is_err()
    );
    assert!(video::parse(&args(&["--help"]), &float).unwrap().is_none());
}

#[test]
fn overview_lists_every_modality() {
    let text = String::from_utf8(overview()).unwrap();
    assert!(text.contains("Usage: gufo serve [OPTIONS] [COMMAND]\n"), "{text}");
    assert!(text.contains("--log-level <LEVEL>"), "{text}");
    assert!(text.contains("\n  embedding  Serve EmbeddingGemma 2"), "{text}");
    assert!(text.contains("-h, --help"), "{text}");
}
