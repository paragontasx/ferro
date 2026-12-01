#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="$(mktemp -d)"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" >/dev/null 2>&1 || true
        wait "$SERVER_PID" >/dev/null 2>&1 || true
    fi
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

TEST_BIN="$TMP_DIR/HivengineMenuTests"
PORT_FILE="$TMP_DIR/port.txt"
TEST_KEY="test-secret-token"

python3 - "$PORT_FILE" "$TEST_KEY" <<'PY' &
import http.server
import json
import sys

port_file = sys.argv[1]
expected_key = sys.argv[2]

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        auth = self.headers.get("Authorization")
        if auth != f"Bearer {expected_key}":
            self.send_response(401)
            self.end_headers()
            return
        if self.path != "/stats":
            self.send_response(404)
            self.end_headers()
            return
        payload = {
            "schema": 1,
            "uptime_s": 120,
            "state": "ready",
            "model": "loopback-inkling2",
            "fingerprint": "test-fp",
            "config": {"slots": 2, "ctx_size": 1048576, "mem_budget_bytes": 1073741824},
            "counters": {"slots": 2, "ctx_size": 1048576, "num_requests_running": 1, "num_requests_waiting": 0},
            "memory": {"footprint_bytes": 536870912},
            "cache": {"prompt_tokens": 200, "cached_tokens": 100},
            "history": {
                "interval_ms": 1000,
                "columns": ["t_unix_ms", "generation_tokens_live"],
                "samples": [[1000, 10], [4000, 85]],
            },
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass

srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
with open(port_file, "w") as f:
    f.write(str(srv.server_address[1]))
srv.serve_forever()
PY
SERVER_PID=$!

for _ in $(seq 1 50); do
    if [ -s "$PORT_FILE" ]; then
        break
    fi
    sleep 0.05
done

if [ ! -s "$PORT_FILE" ]; then
    echo "Failed to start loopback test server" >&2
    exit 1
fi

/usr/bin/swiftc \
    -parse-as-library \
    -target arm64-apple-macosx14.0 \
    -warnings-as-errors \
    -framework Foundation \
    "$DIR/Sources/Config.swift" \
    "$DIR/Sources/StatsClient.swift" \
    "$DIR/Sources/LaunchdController.swift" \
    "$DIR/Sources/StateMachine.swift" \
    "$DIR/Sources/RamEstimator.swift" \
    "$DIR/Tests/Tests.swift" \
    -o "$TEST_BIN"

HIVENGINE_TEST_PORT="$(cat "$PORT_FILE")" \
HIVENGINE_TEST_KEY="$TEST_KEY" \
"$TEST_BIN"
