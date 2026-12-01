#![cfg(target_os = "macos")]
//! End-to-end HTTP conformance (`tools/e4_conformance.py --profile inkling-toy`)
//! against a live `hivengine --serve` process serving the toy Inkling 2 HR-NAX pack with 2 concurrent
//! slots, API-key auth, vision tower, prefix reuse (text + image hash isolation), cancellation,
//! full-context prompt + overflow, and clean SIGTERM shutdown.

use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use model_inkling2::toypack::{toy_n0_layout, write_toy_hrnax_pack, write_toy_hrnax_v3_pack};

struct Guard(Child);

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn serve_inkling_toy_passes_e4_conformance_profile() {
    conformance(false);
}

/// The same profile on the toy `hrnax-v3` N0 pack (native NVFP4 / MXFP8 experts).
#[test]
fn serve_inkling_toy_v3_passes_e4_conformance_profile() {
    conformance(true);
}

fn conformance(v3: bool) {
    let pack = tempfile::tempdir().unwrap();
    if v3 {
        write_toy_hrnax_v3_pack(pack.path(), 19, &toy_n0_layout(), &[3]).unwrap();
    } else {
        write_toy_hrnax_pack(pack.path(), 19, &[]).unwrap();
    }

    let home = tempfile::tempdir().unwrap();
    let key = "inkling-t19-conformance-secret-key-001";
    let key_file = home.path().join("api.key");
    std::fs::write(&key_file, format!("{key}\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();

    let mut child = Command::new(env!("CARGO_BIN_EXE_hivengine"))
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        .env("HOME", home.path())
        .env("TMPDIR", home.path())
        .env("HIVENGINE_API_KEY", key)
        .args([
            "--serve",
            "--model",
            pack.path().to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--api-key-env",
            "HIVENGINE_API_KEY",
            "--ctx-size",
            "1024",
            "--max-concurrent",
            "2",
            "--max-resident-mem",
            "8GB",
            "--max-body-mib",
            "64",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hivengine --serve");

    let err = child.stderr.take().unwrap();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let lines_bg = Arc::clone(&lines);
    std::thread::spawn(move || {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            lines_bg.lock().unwrap().push(line);
        }
    });
    let mut srv = Guard(child);

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut ready = false;
    while Instant::now() < deadline {
        if lines
            .lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("model ready"))
        {
            ready = true;
            break;
        }
        if srv.0.try_wait().unwrap().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let stderr_now = || lines.lock().unwrap().join("\n");
    assert!(ready, "server did not become ready:\n{}", stderr_now());

    let script = repo_root().join("tools/e4_conformance.py");
    let out = Command::new("python3")
        .args([
            "-I",
            script.to_str().unwrap(),
            "--url",
            &format!("http://127.0.0.1:{port}"),
            "--key-file",
            key_file.to_str().unwrap(),
            "--profile",
            "inkling-toy",
            "--full-ctx",
            "1024",
            "--slots",
            "2",
        ])
        .output()
        .expect("run e4_conformance.py --profile inkling-toy");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "conformance failed:\nstdout:\n{stdout}\nstderr:\n{stderr}\nserver stderr:\n{}",
        stderr_now()
    );
    assert!(
        !stdout.contains(key),
        "API key leaked in conformance stdout"
    );
    assert!(
        !stderr.contains(key),
        "API key leaked in conformance stderr"
    );
    assert!(
        stdout
            .lines()
            .last()
            .is_some_and(|l| l.starts_with("conformance ")),
        "missing conformance summary:\n{stdout}"
    );

    // Clean SIGTERM shutdown must exit 0.
    Command::new("/bin/kill")
        .args(["-TERM", &srv.0.id().to_string()])
        .status()
        .unwrap();
    let stop_deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(st) = srv.0.try_wait().unwrap() {
            break st;
        }
        assert!(
            Instant::now() < stop_deadline,
            "server did not exit on SIGTERM:\n{}",
            stderr_now()
        );
        std::thread::sleep(Duration::from_millis(25));
    };
    assert_eq!(
        status.code(),
        Some(0),
        "expected exit 0 on SIGTERM, got {status:?}\n{}",
        stderr_now()
    );
    assert!(
        !stderr_now().contains(key),
        "API key leaked in server stderr"
    );
}
