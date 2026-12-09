//! Binary entry point for `hivengine` (delegates to `serve::run_main`).

use std::process::ExitCode;

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    serve::cli::init_pipeline_cache_from_argv(&raw);
    serve::run_main()
}
