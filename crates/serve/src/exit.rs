//! Exit codes and one-line `hivengine: ...` log helpers.

use std::process::ExitCode;

/// Clean exit (after `SIGTERM` / `SIGINT`, or `--version`).
pub const EXIT_OK: u8 = 0;

/// Generic failure (bind error, unexpected engine/runtime error).
pub const EXIT_ERR: u8 = 1;

/// Usage error: unknown flag, unsupported flag, bad value, or unset/empty key variable.
pub const EXIT_USAGE: u8 = 2;

/// Memory refusal: planned resident size exceeds `--max-resident-mem` or host free memory.
pub const EXIT_NO_FIT: u8 = 75;

/// Pack refusal: missing/unreadable file, unsupported tensor, wrong architecture, or template failure.
pub const EXIT_PACK_REFUSED: u8 = 78;

/// Convert an exit status byte into [`std::process::ExitCode`].
pub fn exit_code(code: u8) -> ExitCode {
    ExitCode::from(code)
}

/// Collapse embedded CR/LF characters to spaces so log helpers always emit a single line.
fn sanitize_one_line(s: &str) -> String {
    if !s.contains(['\n', '\r']) {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.chars() {
        if ch == '\n' || ch == '\r' {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out.trim_end().to_owned()
}

/// Format a generic one-line `hivengine: <msg>` message.
pub fn format_line(msg: &str) -> String {
    format!("hivengine: {}", sanitize_one_line(msg))
}

/// Emit one `hivengine: <msg>` line to stderr.
pub fn log_line(msg: &str) {
    eprintln!("{}", format_line(msg));
}

/// Listener line: `hivengine: listening on <host>:<port>`.
pub fn format_listening(host: &str, port: u16) -> String {
    format!("hivengine: listening on {host}:{port}")
}

/// Emit the listener line to stderr.
pub fn log_listening(host: &str, port: u16) {
    eprintln!("{}", format_listening(host, port));
}

/// Readiness line: `hivengine: model ready: <served id>`.
pub fn format_model_ready(served_id: &str) -> String {
    format!("hivengine: model ready: {}", sanitize_one_line(served_id))
}

/// Emit the readiness line to stderr.
pub fn log_model_ready(served_id: &str) {
    eprintln!("{}", format_model_ready(served_id));
}

/// Shutdown line: `hivengine: shutting down gracefully`.
pub fn format_shutting_down() -> &'static str {
    "hivengine: shutting down gracefully"
}

/// Emit the shutdown line to stderr.
pub fn log_shutting_down() {
    eprintln!("{}", format_shutting_down());
}

/// Clean-stop line: `hivengine: stopped`.
pub fn format_stopped() -> &'static str {
    "hivengine: stopped"
}

/// Emit the clean-stop line to stderr.
pub fn log_stopped() {
    eprintln!("{}", format_stopped());
}

/// Watchdog line: `hivengine: drain deadline reached`.
pub fn format_drain_deadline() -> &'static str {
    "hivengine: drain deadline reached"
}

/// Emit the watchdog line to stderr.
pub fn log_drain_deadline() {
    eprintln!("{}", format_drain_deadline());
}

/// Memory-refusal line (exit 75):
/// - Bound exceeded: `hivengine: does not fit: need <n> GiB, bound <n> GiB`
/// - Host short of free memory: appends `; host available <n> GiB` (and uses `bound none` if no
///   `--max-resident-mem` flag was given).
pub fn format_does_not_fit(
    need_gib: f64,
    bound_gib: Option<f64>,
    host_available_gib: Option<f64>,
) -> String {
    let bound = match bound_gib {
        Some(b) => format!("{b:.2} GiB"),
        None => "none".to_owned(),
    };
    match host_available_gib {
        Some(avail) => format!(
            "hivengine: does not fit: need {need_gib:.2} GiB, bound {bound}; host available {avail:.2} GiB"
        ),
        None => format!("hivengine: does not fit: need {need_gib:.2} GiB, bound {bound}"),
    }
}

/// Emit the memory-refusal line to stderr.
pub fn log_does_not_fit(need_gib: f64, bound_gib: Option<f64>, host_available_gib: Option<f64>) {
    eprintln!(
        "{}",
        format_does_not_fit(need_gib, bound_gib, host_available_gib)
    );
}

/// Pack-refusal line (exit 78): `hivengine: pack refused: <reason>`.
pub fn format_pack_refused(reason: &str) -> String {
    format!("hivengine: pack refused: {}", sanitize_one_line(reason))
}

/// Emit the pack-refusal line to stderr.
pub fn log_pack_refused(reason: &str) {
    eprintln!("{}", format_pack_refused(reason));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_code_constants_match_contract() {
        assert_eq!(EXIT_OK, 0);
        assert_eq!(EXIT_ERR, 1);
        assert_eq!(EXIT_USAGE, 2);
        assert_eq!(EXIT_NO_FIT, 75);
        assert_eq!(EXIT_PACK_REFUSED, 78);
        assert_eq!(exit_code(EXIT_OK), ExitCode::SUCCESS);
        assert_eq!(exit_code(EXIT_NO_FIT), ExitCode::from(75));
    }

    #[test]
    fn contract_log_lines_match_expected() {
        assert_eq!(
            format_listening("127.0.0.1", 18650),
            "hivengine: listening on 127.0.0.1:18650"
        );
        assert_eq!(
            format_model_ready("Inkling-2-Mini-HRNAX-N1"),
            "hivengine: model ready: Inkling-2-Mini-HRNAX-N1"
        );
        assert_eq!(
            format_shutting_down(),
            "hivengine: shutting down gracefully"
        );
        assert_eq!(format_stopped(), "hivengine: stopped");
        assert_eq!(format_drain_deadline(), "hivengine: drain deadline reached");
        assert_eq!(
            format_does_not_fit(36.8, Some(32.0), None),
            "hivengine: does not fit: need 36.80 GiB, bound 32.00 GiB"
        );
        assert_eq!(
            format_does_not_fit(36.24, None, Some(24.5)),
            "hivengine: does not fit: need 36.24 GiB, bound none; host available 24.50 GiB"
        );
        assert_eq!(
            format_pack_refused("missing config.json\ndetails"),
            "hivengine: pack refused: missing config.json details"
        );
    }
}
