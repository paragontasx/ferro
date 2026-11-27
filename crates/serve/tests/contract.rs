#![cfg(target_os = "macos")]
//! Process-level serving contract tests. Every test starts the `hivengine` binary with
//! `env_clear()` and only the minimal environment, on the toy Inkling 2 HR-NAX pack (the real
//! loader and core) or, in a `script-engine` build, on the script pack.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use model_inkling2::toypack::write_toy_hrnax_pack;

const KEY: &str = "contract-key-5bd1e";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn toy_pack(seed: u64) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), seed, &[]).unwrap();
    d
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_hivengine")
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A started server: the child, its stderr lines, its port and its per-run `HOME`/`TMPDIR`.
struct Server {
    child: Child,
    lines: Arc<Mutex<Vec<String>>>,
    port: u16,
    _home: tempfile::TempDir,
}

impl Server {
    fn start(args: &[&str]) -> Server {
        Self::start_with_key(args, Some(KEY))
    }

    fn start_with_key(args: &[&str], key: Option<&str>) -> Server {
        let port = free_port();
        let home = tempfile::tempdir().unwrap();
        let tmp = home.path().join("tmp");
        std::fs::create_dir_all(&tmp).unwrap();
        let mut cmd = Command::new(bin());
        cmd.env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .env("HOME", home.path())
            .env("TMPDIR", &tmp);
        if let Some(k) = key {
            cmd.env("HIVENGINE_API_KEY", k);
        }
        let mut full: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        full.extend(["--port".into(), port.to_string()]);
        let mut child = cmd
            .args(&full)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let err = child.stderr.take().unwrap();
        let l2 = Arc::clone(&lines);
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                l2.lock().unwrap().push(line);
            }
        });
        Server {
            child,
            lines,
            port,
            _home: home,
        }
    }

    fn wait_line(&self, needle: &str, timeout: Duration) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < timeout {
            if self
                .lines
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.contains(needle))
            {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }

    fn stderr(&self) -> String {
        self.lines.lock().unwrap().join("\n")
    }

    fn signal(&self, sig: &str) {
        Command::new("/bin/kill")
            .args([format!("-{sig}"), self.child.id().to_string()])
            .status()
            .unwrap();
    }

    fn wait_exit(&mut self, timeout: Duration) -> Option<i32> {
        let t0 = Instant::now();
        while t0.elapsed() < timeout {
            if let Some(s) = self.child.try_wait().unwrap() {
                return s.code();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        None
    }

    fn ready(&self) {
        assert!(
            self.wait_line("model ready", Duration::from_secs(60)),
            "not ready: {}",
            self.stderr()
        );
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// One HTTP/1.1 request (`Connection: close`): status, headers (lowercase names), body.
fn http(
    port: u16,
    method: &str,
    path: &str,
    key: Option<&str>,
    body: Option<&str>,
) -> (u16, BTreeMap<String, String>, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n");
    if let Some(k) = key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    let b = body.unwrap_or("");
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(b);
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect::<BTreeMap<_, _>>();
    let body = if headers
        .get("transfer-encoding")
        .is_some_and(|v| v == "chunked")
    {
        dechunk(rest)
    } else {
        rest.to_owned()
    };
    (status, headers, body)
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let Ok(n) = usize::from_str_radix(size.trim(), 16) else {
            break;
        };
        if n == 0 || rest.len() < n {
            break;
        }
        out.push_str(&rest[..n]);
        s = rest[n..].trim_start_matches("\r\n");
    }
    out
}

fn fixture_line(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(repo().join("fixtures/contract").join(name)).unwrap();
    text.split_whitespace().map(str::to_owned).collect()
}

/// A fixture line with this run's pack path and without its port (the server picks a free one).
fn fixture_args(name: &str, pack: &Path) -> Vec<String> {
    let mut words = fixture_line(name);
    let i = words.iter().position(|w| w == "--model").unwrap();
    words[i + 1] = pack.to_string_lossy().into_owned();
    let p = words.iter().position(|w| w == "--port").unwrap();
    words.drain(p..p + 2);
    words
}

fn refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// Run the binary to completion with a cleared environment.
fn run_once(args: &[&str], key: Option<&str>) -> (Option<i32>, String) {
    let home = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(bin());
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path());
    if let Some(k) = key {
        cmd.env("HIVENGINE_API_KEY", k);
    }
    let o = cmd.args(args).output().unwrap();
    (
        o.status.code(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn toy_args(pack: &Path, extra: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = [
        "--serve",
        "--model",
        &pack.to_string_lossy(),
        "--host",
        "127.0.0.1",
        "--api-key-env",
        "HIVENGINE_API_KEY",
        "--ctx-size",
        "4096",
        "--max-resident-mem",
        "16GB",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    v.extend(extra.iter().map(|s| (*s).to_owned()));
    v
}

#[test]
fn argv_plain_fixture_starts() {
    let pack = toy_pack(1);
    let args = fixture_args("hivengine_argv_plain.txt", pack.path());
    let s = Server::start(&refs(&args));
    s.ready();
    let (st, _, body) = http(s.port, "GET", "/v1/models", Some(KEY), None);
    assert_eq!(st, 200);
    assert!(body.contains(r#""state":"ready""#), "{body}");
}

#[test]
fn argv_full_fixture_is_refused_at_kv_quant() {
    let pack = toy_pack(1);
    let mut args = fixture_args("hivengine_argv_full.txt", pack.path());
    args.extend(["--port".into(), "18600".into()]);
    let (code, err) = run_once(&refs(&args), Some(KEY));
    assert_eq!(code, Some(2));
    assert_eq!(
        err.trim(),
        "hivengine: --kv-quant is not supported by this build"
    );
}

#[test]
fn unknown_flag_exits_2_with_its_name() {
    let (code, err) = run_once(&["--serve", "--frob", "1"], Some(KEY));
    assert_eq!(code, Some(2));
    assert_eq!(err.trim(), "hivengine: unknown flag --frob");
    let (code, err) = run_once(&["--serve", "--port=1"], Some(KEY));
    assert_eq!(code, Some(2));
    assert_eq!(err.trim(), "hivengine: unknown flag --port=1");
}

#[test]
fn reserved_flags_are_unknown() {
    for f in [
        "--api-key",
        "--drafter",
        "--model-dir",
        "--config-overrides",
        "--skip-mem-preflight",
        "--no-metrics",
    ] {
        let (code, err) = run_once(&["--serve", f, "x"], Some(KEY));
        assert_eq!(code, Some(2), "{f}");
        assert_eq!(err.trim(), format!("hivengine: unknown flag {f}"));
    }
}

#[test]
fn bad_values_exit_2_by_flag() {
    let cases: [(&[&str], &str); 6] = [
        (&["--serve", "--model", "/x", "--port", "0"], "--port"),
        (
            &["--serve", "--model", "/x", "--port", "1", "--ctx-size", "0"],
            "--ctx-size",
        ),
        (
            &[
                "--serve",
                "--model",
                "/x",
                "--port",
                "1",
                "--max-concurrent",
                "65",
            ],
            "--max-concurrent",
        ),
        (
            &[
                "--serve",
                "--model",
                "/x",
                "--port",
                "1",
                "--max-resident-mem",
                "100",
            ],
            "--max-resident-mem",
        ),
        (&["--serve", "--port", "1"], "--model"),
        (
            &[
                "--serve", "--model", "/x", "--port", "1", "--host", "10.0.0.1",
            ],
            "--host",
        ),
    ];
    for (args, flag) in cases {
        let (code, err) = run_once(args, None);
        assert_eq!(code, Some(2), "{args:?}");
        assert_eq!(err.trim(), format!("hivengine: bad value for {flag}"));
    }
}

#[test]
fn unset_key_variable_exits_2() {
    let args = [
        "--serve",
        "--model",
        "/x",
        "--port",
        "1",
        "--api-key-env",
        "HIVENGINE_API_KEY",
    ];
    for key in [None, Some("")] {
        let (code, err) = run_once(&args, key);
        assert_eq!(code, Some(2));
        assert_eq!(err.trim(), "hivengine: bad value for --api-key-env");
    }
}

#[test]
fn pack_without_config_json_exits_78() {
    let pack = toy_pack(1);
    std::fs::remove_file(pack.path().join("config.json")).unwrap();
    let (code, err) = run_once(&refs(&toy_args(pack.path(), &["--port", "1"])), Some(KEY));
    assert_eq!(code, Some(78));
    assert!(
        err.trim()
            .starts_with("hivengine: pack refused: config.json"),
        "{err}"
    );
}

#[test]
fn wrong_architecture_exits_78() {
    let pack = toy_pack(1);
    std::fs::write(
        pack.path().join("config.json"),
        r#"{"model_type": "llama"}"#,
    )
    .unwrap();
    let (code, err) = run_once(&refs(&toy_args(pack.path(), &["--port", "1"])), Some(KEY));
    assert_eq!(code, Some(78));
    assert!(
        err.contains("hivengine: pack refused: wrong architecture"),
        "{err}"
    );
}

#[test]
fn bill_above_the_bound_exits_75() {
    let pack = toy_pack(1);
    let mut args = toy_args(pack.path(), &[]);
    let i = args.iter().position(|a| a == "16GB").unwrap();
    args[i] = "1GB".into();
    let mut s = Server::start(&refs(&args));
    let code = s.wait_exit(Duration::from_secs(30));
    assert_eq!(code, Some(75), "{}", s.stderr());
    let err = s.stderr();
    assert!(err.contains("hivengine: listening on 127.0.0.1:"), "{err}");
    assert!(
        err.lines()
            .any(|l| l.starts_with("hivengine: does not fit: ") && l.contains("budget 1 GiB")),
        "{err}"
    );
}

#[test]
fn served_id_is_the_links_name() {
    let pack = toy_pack(1);
    let links = tempfile::tempdir().unwrap();
    let link = links.path().join("inkling2-mini-hrnax");
    std::os::unix::fs::symlink(pack.path(), &link).unwrap();
    let s = Server::start(&refs(&toy_args(&link, &[])));
    s.ready();
    let (_, _, body) = http(s.port, "GET", "/v1/models", Some(KEY), None);
    assert!(body.contains(r#""id":"inkling2-mini-hrnax""#), "{body}");
    assert!(
        s.stderr()
            .contains("hivengine: model ready: inkling2-mini-hrnax")
    );
}

#[test]
fn starts_with_only_the_contract_environment() {
    // `Server::start` clears the environment and sets only C3's variables; no USER, LANG, SHELL
    // or TERM reaches the process.
    let pack = toy_pack(1);
    let s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    let (st, _, _) = http(
        s.port,
        "POST",
        "/v1/chat/completions",
        Some(KEY),
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#),
    );
    assert_eq!(st, 200);
}

#[test]
fn listening_within_5s_then_loading_then_ready() {
    let pack = toy_pack(1);
    let t0 = Instant::now();
    let s = Server::start(&refs(&toy_args(pack.path(), &[])));
    assert!(s.wait_line("hivengine: listening on 127.0.0.1:", Duration::from_secs(5)));
    assert!(t0.elapsed() < Duration::from_secs(5));
    // Every answer is `loading` until the first `ready`, and never goes back.
    let mut seen_ready = false;
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        let (st, _, body) = http(s.port, "GET", "/v1/models", Some(KEY), None);
        assert_eq!(st, 200);
        if body.contains(r#""state":"ready""#) {
            seen_ready = true;
        } else {
            assert!(
                !seen_ready && body.contains(r#""state":"loading""#),
                "{body}"
            );
        }
        if seen_ready && s.stderr().contains("model ready") {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(seen_ready);
}

#[test]
fn every_route_needs_the_key() {
    let pack = toy_pack(1);
    let s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    for (m, p) in [
        ("GET", "/v1/models"),
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
    ] {
        for key in [None, Some("wrong")] {
            let (st, _, body) = http(s.port, m, p, key, Some("{}"));
            assert_eq!(st, 401, "{m} {p}");
            assert!(body.contains(r#""code":"invalid_api_key""#));
        }
    }
}

fn listing(dir: &Path) -> Vec<(String, u64, SystemTime)> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            let m = e.metadata().unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                m.len(),
                m.modified().unwrap(),
            )
        })
        .collect();
    v.sort();
    v
}

#[test]
fn nothing_is_written_into_the_pack() {
    let pack = toy_pack(1);
    let before = listing(pack.path());
    {
        let mut s = Server::start(&refs(&toy_args(pack.path(), &[])));
        s.ready();
        let _ = http(
            s.port,
            "POST",
            "/v1/completions",
            Some(KEY),
            Some(r#"{"prompt":"hello","max_tokens":4}"#),
        );
        s.signal("TERM");
        assert_eq!(s.wait_exit(Duration::from_secs(10)), Some(0));
    }
    assert_eq!(listing(pack.path()), before);
}

#[test]
fn metrics_page_matches_the_fixture() {
    let pack = toy_pack(1);
    let s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    let (st, h, page) = http(s.port, "GET", "/metrics", Some(KEY), None);
    assert_eq!(st, 200);
    assert_eq!(h["content-type"], "text/plain; version=0.0.4");
    let fixture =
        std::fs::read_to_string(repo().join("fixtures/contract/hivengine_metrics.txt")).unwrap();
    let types = |t: &str| -> BTreeMap<String, String> {
        t.lines()
            .filter_map(|l| l.strip_prefix("# TYPE "))
            .filter_map(|l| l.split_once(' '))
            .map(|(n, k)| (n.to_owned(), k.to_owned()))
            .collect()
    };
    let later = [
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "hivengine:prefix_cache_tokens_total",
    ];
    let mut want = types(&fixture);
    want.retain(|n, _| !later.contains(&n.as_str()));
    assert_eq!(types(&page), want);
    assert_eq!(want.len(), 17);
    for n in want.keys() {
        assert!(
            page.contains(&format!("# HELP {n} ")),
            "{n} has no HELP line"
        );
    }
}

#[test]
fn sigterm_idle_exits_0_within_2s() {
    let pack = toy_pack(1);
    let mut s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    let t0 = Instant::now();
    s.signal("TERM");
    assert_eq!(
        s.wait_exit(Duration::from_secs(2)),
        Some(0),
        "{}",
        s.stderr()
    );
    assert!(t0.elapsed() < Duration::from_secs(2));
    let err = s.stderr();
    assert!(err.contains("hivengine: shutting down gracefully"));
    assert!(err.contains("hivengine: stopped"));
}

#[test]
fn signal_during_load_exits_0() {
    let pack = toy_pack(1);
    let mut s = Server::start(&refs(&toy_args(pack.path(), &[])));
    assert!(s.wait_line("listening on", Duration::from_secs(5)));
    s.signal("TERM");
    assert_eq!(
        s.wait_exit(Duration::from_secs(5)),
        Some(0),
        "{}",
        s.stderr()
    );
    assert!(s.stderr().contains("hivengine: shutting down gracefully"));
}

#[test]
fn footprint_at_ready_is_under_the_bound() {
    let pack = toy_pack(1);
    let mut args = toy_args(pack.path(), &[]);
    let i = args.iter().position(|a| a == "16GB").unwrap();
    args[i] = "8GB".into();
    let s = Server::start(&refs(&args));
    s.ready();
    let (_, _, page) = http(s.port, "GET", "/metrics", Some(KEY), None);
    let mb: f64 = page
        .lines()
        .find_map(|l| l.strip_prefix("hivengine:memory_mb "))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(mb > 0.0 && mb <= 8.0 * 1024.0, "memory_mb {mb}");
    let ready_line = s
        .stderr()
        .lines()
        .find(|l| l.contains("phys_footprint"))
        .map(str::to_owned)
        .unwrap();
    assert!(ready_line.starts_with("hivengine: load: "), "{ready_line}");
}

#[test]
fn logs_never_hold_the_key_or_prompt_text() {
    let pack = toy_pack(1);
    let key = "MARKER-KEY-7d1c";
    let s = Server::start_with_key(&refs(&toy_args(pack.path(), &[])), Some(key));
    s.ready();
    let prompt = "MARKER-PROMPT-31f9";
    for (path, body) in [
        (
            "/v1/chat/completions",
            format!(
                r#"{{"messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":3,"frob":1}}"#
            ),
        ),
        (
            "/v1/completions",
            format!(r#"{{"prompt":"{prompt}","max_tokens":3}}"#),
        ),
    ] {
        let (st, _, _) = http(s.port, "POST", path, Some(key), Some(&body));
        assert_eq!(st, 200);
    }
    let _ = http(s.port, "GET", "/metrics", Some("wrong-MARKER-KEY"), None);
    std::thread::sleep(Duration::from_millis(100));
    let err = s.stderr();
    assert!(err.contains("ignored: frob"), "{err}");
    assert!(!err.contains("MARKER-KEY"), "the key reached the log");
    assert!(!err.contains(prompt), "the prompt reached the log");
}

#[test]
fn server_greedy_equals_generate() {
    use chat::detok::ByteTable;
    use chat::family::{ChatFamily, Inkling2};
    use chat::output::OutputConfig;
    use chat::types::Finish;
    let pack = toy_pack(5);
    let prompt: Vec<u32> = (0..120u32).map(|i| (i * 7 + 3) % 250).collect();
    let dir = tempfile::tempdir().unwrap();
    let ids_file = dir.path().join("prompt.ids");
    std::fs::write(
        &ids_file,
        prompt
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let home = tempfile::tempdir().unwrap();
    let o = Command::new(bin())
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path())
        .args([
            "generate",
            "--model",
            &pack.path().to_string_lossy(),
            "--ids-file",
            &ids_file.to_string_lossy(),
            "--max-new",
            "24",
            "--ctx-size",
            "4096",
            "--greedy",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out_str = String::from_utf8_lossy(&o.stdout);
    let report: serde_json::Value = serde_json::from_str(out_str.lines().last().unwrap()).unwrap();
    let cli_ids: Vec<u32> = report["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert!(!cli_ids.is_empty());
    let tok = tokenizers::Tokenizer::from_file(pack.path().join("tokenizer.json")).unwrap();
    let specials = Arc::new(Inkling2.specials(&tok, vec![200_006]).unwrap());
    let defined = specials.defined_vocab;
    let cut = cli_ids
        .iter()
        .position(|&t| t == 200_006 || t >= defined)
        .unwrap_or(cli_ids.len());
    let s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    let body =
        serde_json::json!({"prompt": prompt, "temperature": 0, "max_tokens": 24}).to_string();
    let (st, _, resp) = http(s.port, "POST", "/v1/completions", Some(KEY), Some(&body));
    assert_eq!(st, 200, "{resp}");
    let v: serde_json::Value = serde_json::from_str(&resp).unwrap();
    let table = Arc::new(ByteTable::from_tokenizer(&tok));
    let mut o = Inkling2.output(specials, table, OutputConfig::completion());
    let mut ev = Vec::new();
    for &t in &cli_ids[..cut] {
        ev.extend(o.push(t));
    }
    ev.extend(o.finish(Finish::Stop));
    assert_eq!(v["choices"][0]["text"], chat::fold::fold(&ev).content);
    assert_eq!(v["usage"]["completion_tokens"], cut as u64);
    assert!(cut >= 8, "only {cut} tokens compared");
}

#[test]
fn two_slots_interleaved_equal_each_alone() {
    let pack = toy_pack(6);
    let one = |slots: &str, concurrent: bool| -> Vec<String> {
        let s = Server::start(&refs(&toy_args(pack.path(), &["--max-concurrent", slots])));
        s.ready();
        let bodies: Vec<String> = [3u32, 11]
            .iter()
            .map(|k| {
                let p: Vec<u32> = (0..200u32).map(|i| (i * k + 1) % 250).collect();
                serde_json::json!({"prompt": p, "temperature": 0, "max_tokens": 16}).to_string()
            })
            .collect();
        let port = s.port;
        if concurrent {
            let hs: Vec<_> = bodies
                .into_iter()
                .map(|b| {
                    std::thread::spawn(move || {
                        http(port, "POST", "/v1/completions", Some(KEY), Some(&b)).2
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            bodies
                .iter()
                .map(|b| http(port, "POST", "/v1/completions", Some(KEY), Some(b)).2)
                .collect()
        }
    };
    let text = |r: &str| -> String {
        let v: serde_json::Value = serde_json::from_str(r).unwrap();
        v["choices"][0]["text"].as_str().unwrap().to_owned()
    };
    let alone: Vec<String> = one("1", false).iter().map(|r| text(r)).collect();
    let together: Vec<String> = one("2", true).iter().map(|r| text(r)).collect();
    assert_eq!(alone, together);
}

#[cfg(feature = "script-engine")]
fn script_args() -> Vec<String> {
    let pack: PathBuf = repo().join("fixtures/packs/script");
    [
        "--serve",
        "--model",
        &pack.to_string_lossy(),
        "--api-key-env",
        "HIVENGINE_API_KEY",
        "--ctx-size",
        "4096",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect()
}

#[cfg(feature = "script-engine")]
fn start_slow_stream(port: u16) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        http(
            port,
            "POST",
            "/v1/chat/completions",
            Some(KEY),
            Some(r#"{"messages":[{"role":"user","content":"@@slow@@"}],"stream":true}"#),
        )
        .2
    })
}

#[cfg(feature = "script-engine")]
#[test]
fn sigterm_mid_stream_drains_then_exits_0() {
    let mut s = Server::start(&refs(&script_args()));
    s.ready();
    let stream = start_slow_stream(s.port);
    std::thread::sleep(Duration::from_millis(300));
    s.signal("TERM");
    // New requests are refused at once.
    let (st, _, body) = http(
        s.port,
        "POST",
        "/v1/chat/completions",
        Some(KEY),
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    );
    assert_eq!(st, 503, "{body}");
    assert!(body.contains("shutting_down"));
    // The script pack's drain is 500 ms: the slow stream is cut with the error event.
    let code = s.wait_exit(Duration::from_secs(60));
    assert_eq!(code, Some(0), "{}", s.stderr());
    let out = stream.join().unwrap();
    assert!(
        out.contains(r#""code":"shutting_down""#) || out.contains("[DONE]"),
        "{out}"
    );
    let err = s.stderr();
    assert!(err.contains("hivengine: shutting down gracefully"));
    assert!(err.contains("hivengine: stopped"));
}

#[cfg(feature = "script-engine")]
#[test]
fn second_signal_exits_at_once() {
    let mut s = Server::start(&refs(&script_args()));
    s.ready();
    let _stream = start_slow_stream(s.port);
    std::thread::sleep(Duration::from_millis(200));
    s.signal("TERM");
    std::thread::sleep(Duration::from_millis(50));
    let t0 = Instant::now();
    s.signal("INT");
    assert_eq!(s.wait_exit(Duration::from_secs(2)), Some(0));
    assert!(
        t0.elapsed() < Duration::from_millis(450),
        "{:?}",
        t0.elapsed()
    );
}

/// A copy of the script pack with `script.json` changed by `edit`.
#[cfg(feature = "script-engine")]
fn script_pack_with(edit: impl FnOnce(&mut serde_json::Value)) -> tempfile::TempDir {
    let src = repo().join("fixtures/packs/script");
    let dir = tempfile::tempdir().unwrap();
    for e in std::fs::read_dir(&src).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), dir.path().join(e.file_name())).unwrap();
    }
    let p = dir.path().join("script.json");
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(&p, v.to_string()).unwrap();
    dir
}

/// Process-level engine-thread panic: the engine thread panics while a request runs. The
/// request gets a 500 in the OpenAI error shape, one `hivengine:` line says so, and the process
/// exits 1.
#[cfg(feature = "script-engine")]
#[test]
fn s3_engine_panic_answers_500_and_exits_1() {
    let mut s = Server::start(&refs(&script_args()));
    s.ready();
    let (st, _, body) = http(
        s.port,
        "POST",
        "/v1/chat/completions",
        Some(KEY),
        Some(r#"{"messages":[{"role":"user","content":"@@panic@@"}]}"#),
    );
    assert_eq!(st, 500, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], "engine_error", "{body}");
    assert_eq!(v["error"]["type"], "server_error", "{body}");
    assert_eq!(
        s.wait_exit(Duration::from_secs(10)),
        Some(1),
        "{}",
        s.stderr()
    );
    let err = s.stderr();
    assert!(
        err.contains("hivengine: engine thread panicked: scripted panic at decode step 6"),
        "{err}"
    );
    assert!(err.contains("exiting with code 1"), "{err}");
    assert!(
        err.contains("hivengine: panic in thread hivengine-engine"),
        "{err}"
    );
    assert!(
        err.lines().all(|l| l.starts_with("hivengine: ")),
        "every line is the engine's: {err}"
    );
}

/// A panic on the boot thread leaves `loading` and exits 1 with a line.
#[cfg(feature = "script-engine")]
#[test]
fn s3_boot_panic_exits_1_with_a_line() {
    let pack = script_pack_with(|v| v["panic_at_boot"] = serde_json::Value::Bool(true));
    let mut args = script_args();
    let i = args.iter().position(|a| a == "--model").unwrap();
    args[i + 1] = pack.path().to_string_lossy().into_owned();
    let mut s = Server::start(&refs(&args));
    assert_eq!(
        s.wait_exit(Duration::from_secs(10)),
        Some(1),
        "{}",
        s.stderr()
    );
    let err = s.stderr();
    assert!(err.contains("hivengine: listening on"), "{err}");
    assert!(
        err.contains("hivengine: boot thread panicked: scripted panic while reading the pack"),
        "{err}"
    );
    assert!(!err.contains("model ready"), "{err}");
}

/// Mid-stream `SIGTERM` tests on the default binary (no `script-engine`) and the toy Inkling 2
/// HR-NAX pack: a long greedy stream whose end-of-sequence id is banned outlasts the 20 s drain.
fn start_toy_stream(port: u16, max_tokens: u32) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let prompt: Vec<u32> = (0..32u32).map(|i| (i * 7 + 3) % 250).collect();
        let body = serde_json::json!({
            "prompt": prompt, "max_tokens": max_tokens, "stream": true, "temperature": 0,
            "logit_bias": {"200006": -100}
        })
        .to_string();
        http(port, "POST", "/v1/completions", Some(KEY), Some(&body)).2
    })
}

#[test]
fn sigterm_mid_stream_drains_then_exits_0_toy() {
    let pack = toy_pack(1);
    let mut args = toy_args(pack.path(), &[]);
    let i = args.iter().position(|a| a == "--ctx-size").unwrap();
    args[i + 1] = "32768".into();
    let mut s = Server::start(&refs(&args));
    s.ready();
    let stream = start_toy_stream(s.port, 30_000);
    std::thread::sleep(Duration::from_millis(500));
    let t0 = Instant::now();
    s.signal("TERM");
    // New requests are refused at once.
    let (st, _, body) = http(
        s.port,
        "POST",
        "/v1/completions",
        Some(KEY),
        Some(r#"{"prompt":"hi","max_tokens":4}"#),
    );
    assert_eq!(st, 503, "{body}");
    assert!(body.contains("shutting_down"));
    let code = s.wait_exit(Duration::from_secs(60));
    assert_eq!(code, Some(0), "{}", s.stderr());
    let took = t0.elapsed();
    let out = stream.join().unwrap();
    // The stream ran through the 20 s drain and was cut with the error event, then the exit.
    assert!(out.contains(r#""text""#), "the stream was running: {out}");
    assert!(out.contains(r#""code":"shutting_down""#), "{out}");
    assert!(!out.contains("[DONE]"), "{out}");
    assert!(
        took >= Duration::from_secs(19) && took < Duration::from_secs(45),
        "{took:?}"
    );
    let err = s.stderr();
    assert!(err.contains("hivengine: shutting down gracefully"));
    assert!(err.contains("hivengine: stopped"));
    eprintln!(
        "toy drain: exited {:.1} s after SIGTERM",
        took.as_secs_f64()
    );
}

#[test]
fn second_signal_exits_at_once_toy() {
    let pack = toy_pack(1);
    let mut s = Server::start(&refs(&toy_args(pack.path(), &[])));
    s.ready();
    let _stream = start_toy_stream(s.port, 3_500);
    std::thread::sleep(Duration::from_millis(300));
    s.signal("TERM");
    std::thread::sleep(Duration::from_millis(50));
    let t0 = Instant::now();
    s.signal("INT");
    assert_eq!(s.wait_exit(Duration::from_secs(2)), Some(0));
    assert!(
        t0.elapsed() < Duration::from_millis(450),
        "{:?}",
        t0.elapsed()
    );
}
