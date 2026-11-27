//! Binary entry point for `hivengine` (delegates to `serve::run_main`).

use std::process::ExitCode;

fn main() -> ExitCode {
    serve::run_main()
}
