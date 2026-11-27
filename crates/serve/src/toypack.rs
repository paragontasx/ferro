//! `hivengine make-toy-pack <dir> [--seed n]` (feature `testkit`): writes a seeded `hrnax-v1`
//! toy Inkling 2 pack (`model_inkling2::toypack::write_toy_hrnax_pack`). Never in the release binary.

use std::path::Path;
use std::process::ExitCode;

/// Write a seeded `hrnax-v1` toy Inkling 2 pack into `dir` (created if missing).
pub fn write_toy_pack(dir: &Path, seed: u64) -> std::io::Result<()> {
    model_inkling2::toypack::write_toy_hrnax_pack(dir, seed, &[])
}

/// The `make-toy-pack` subcommand.
pub fn run(args: &MakeToyPackArgs) -> ExitCode {
    let written = match args.family.as_str() {
        "inkling2" | "inkling2-hrnax" => {
            model_inkling2::toypack::write_toy_hrnax_pack(&args.dir, args.seed, &args.t8_layers)
        }
        other => {
            eprintln!("hivengine: make-toy-pack: --family {other}: inkling2 or inkling2-hrnax");
            return ExitCode::from(2);
        }
    };
    match written {
        Ok(()) => {
            println!("toy pack written: {}", args.dir.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hivengine: make-toy-pack: {e}");
            ExitCode::from(1)
        }
    }
}

#[derive(clap::Args)]
pub struct MakeToyPackArgs {
    /// Where to write the pack.
    pub dir: std::path::PathBuf,
    /// The tiny model's seed.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Model family (`inkling2` or `inkling2-hrnax`).
    #[arg(long, default_value = "inkling2")]
    pub family: String,
    /// Optional layer indices whose routed experts use `T8` instead of `T4`.
    #[arg(long)]
    pub t8_layers: Vec<u32>,
}

#[cfg(test)]
mod tests {
    fn files(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect();
        out.sort();
        out
    }

    fn run_cli(argv: &[&str]) -> std::process::ExitCode {
        use clap::Parser;
        let cli = crate::ClapCli::try_parse_from(argv).expect("argv parses");
        match cli.cmd {
            Some(crate::Cmd::MakeToyPack(args)) => super::run(&args),
            _ => panic!("not make-toy-pack: {argv:?}"),
        }
    }

    #[test]
    fn make_toy_pack_command_line_writes_hrnax_inkling2() {
        let d = tempfile::tempdir().unwrap();
        let ink = d.path().join("ink");
        let ink_lib = d.path().join("ink-lib");
        let code = run_cli(&[
            "hivengine",
            "make-toy-pack",
            ink.to_str().unwrap(),
            "--family",
            "inkling2",
            "--seed",
            "1",
        ]);
        assert_eq!(code, std::process::ExitCode::SUCCESS);
        model_inkling2::toypack::write_toy_hrnax_pack(&ink_lib, 1, &[]).unwrap();
        let got = files(&ink);
        assert_eq!(got, files(&ink_lib), "CLI vs library, inkling2 hrnax");
        let cfg = String::from_utf8(
            got.iter()
                .find(|(n, _)| n == "config.json")
                .unwrap()
                .1
                .clone(),
        )
        .unwrap();
        assert!(cfg.contains("inkling2_loop"));
        assert!(cfg.contains("\"hrnax\""));

        let bad = d.path().join("bad");
        let code = run_cli(&[
            "hivengine",
            "make-toy-pack",
            bad.to_str().unwrap(),
            "--family",
            "llama",
        ]);
        assert_eq!(code, std::process::ExitCode::from(2));
        assert!(!bad.exists(), "an unknown family wrote files");
    }
}
