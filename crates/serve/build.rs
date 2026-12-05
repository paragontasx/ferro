//! Embeds the git short hash (with `-dirty` when the working tree has uncommitted changes) for
//! `hivengine --version`.

use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn watch_sources(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name != "target" && !name.starts_with('.') {
                watch_sources(&path);
            }
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("rs" | "metal" | "toml" | "m")
        ) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn main() {
    // Resolve real git metadata paths so rebuild triggers work in both main checkouts and worktrees.
    if let Some(head) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
    } else {
        println!("cargo:rerun-if-changed=../../.git/HEAD");
    }
    if let Some(index) = git(&["rev-parse", "--git-path", "index"]) {
        println!("cargo:rerun-if-changed={index}");
    }
    if let Some(refs) = git(&["rev-parse", "--git-path", "refs"]) {
        println!("cargo:rerun-if-changed={refs}");
    } else {
        println!("cargo:rerun-if-changed=../../.git/refs");
    }
    // Watch workspace Rust/Metal/manifest sources so unstaged edits in sibling crates flip `-dirty`.
    println!("cargo:rerun-if-changed=../../Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    watch_sources(Path::new("../../crates"));

    let hash = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".to_owned());
    let dirty = if hash != "unknown" {
        Command::new("git")
            .args([
                "status",
                "--porcelain",
                "--untracked-files=normal",
                "--",
                "../../crates",
                "../../Cargo.toml",
                "../../Cargo.lock",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .is_some_and(|o| !o.stdout.is_empty())
    } else {
        false
    };
    let tag = if dirty { format!("{hash}-dirty") } else { hash };
    println!("cargo:rustc-env=HIVENGINE_GIT_HASH={tag}");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compile_macos_menubar();
    }
}

fn compile_macos_menubar() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let src = Path::new(&manifest_dir)
        .join("macos")
        .join("ferro_menubar.m");
    let obj = Path::new(&out_dir).join("ferro_menubar.o");
    let lib = Path::new(&out_dir).join("libferro_menubar.a");

    println!("cargo:rerun-if-changed={}", src.display());

    let cc_status = Command::new("/usr/bin/clang")
        .args([
            "-fobjc-arc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-mmacosx-version-min=14.0",
            "-c",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("invoke /usr/bin/clang for ferro_menubar.m");
    assert!(
        cc_status.success(),
        "clang failed compiling {}",
        src.display()
    );

    let ar_status = Command::new("/usr/bin/ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("invoke /usr/bin/ar for libferro_menubar.a");
    assert!(ar_status.success(), "ar failed creating {}", lib.display());

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=ferro_menubar");
    println!("cargo:rustc-link-lib=framework=AppKit");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
    println!("cargo:rustc-link-lib=framework=UniformTypeIdentifiers");
}
