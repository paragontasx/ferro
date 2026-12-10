#!/usr/bin/env bash
# fmt, clippy, Python unit suites, and Rust tests for the whole workspace; stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p serve --features script-engine --all-targets -- -D warnings
cargo clippy -p serve --features script-engine,testkit --all-targets -- -D warnings
python3 -I tools/tests/test_ei_bench.py
python3 -I tools/tests/test_ferro_bench.py
python3 -I tools/tests/test_conformance.py
python3 -m unittest discover -s tools/hrnax/tests -v
python3 -m unittest discover -s tools/fqp/tests -v
cargo test --workspace
cargo test -p serve --features script-engine
cargo test -p serve --features testkit --lib toypack
