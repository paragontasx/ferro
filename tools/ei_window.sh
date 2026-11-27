#!/usr/bin/env bash
# Inkling 2 Mini HR-NAX verification windows.
#
#   tools/ei_window.sh w1 [PACK] [CAPTURE]
#     Preflight, load, text canary, agreement against `ei-v1/text` (7 text prompts), chunk check, text scratch probe.
#   tools/ei_window.sh w2 [PACK] [CAPTURE] [PROMPTS]
#     Preflight, vision canary (image of "437"), image-row rel_rms + agreement against `ei-v1/image` (3 image prompts),
#     patched chunk check, vision scratch probe (1024² + 4096²).
#   tools/ei_window.sh w3 [PACK]
#     Preflight, serve on loopback (2 slots, full context 262,144, API key auth), run
#     tools/e4_conformance.py --profile inkling (chat, streaming, thinking, tools, images,
#     2 concurrent requests, prefix reuse, full-context prompt, cancel, metrics), stop cleanly.
#   tools/ei_window.sh w4 [PACK]
#     Preflight, serve on loopback with dflash2/ active, run tools/ei_w4.py (identity + acceptance + speed), stop cleanly.
#
# Refuses (exit 3) when another model run is in progress on this Mac: any process above 8 GiB resident, or any
# hivengine / mlx_lm / omlx / MLX Serve process. Kills nothing. Each step runs under a timeout in its own
# process group; the first failure stops the window. Logs go to ~/hivengine-data/runs/<date>-ei-<w>-<n>/. No
# prompt text is passed on a command line or logged (the canaries' prompts are built into `generate --canary`).
set -euo pipefail

WINDOW="${1:-}"
if [ "$WINDOW" != "w1" ] && [ "$WINDOW" != "w2" ] && [ "$WINDOW" != "w3" ] && [ "$WINDOW" != "w4" ]; then
    echo "usage: tools/ei_window.sh {w1|w2|w3|w4} [PACK] [CAPTURE] [PROMPTS]" >&2
    exit 2
fi
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${HIVENGINE_BIN:-$REPO_ROOT/target/release/hivengine}"
PACK="${2:-$HOME/hivengine-data/packs/Inkling-2-Mini-HRNAX-N1}"
if [ "$WINDOW" = "w1" ]; then
    CAP="${3:-$HOME/hivengine-data/captures/ei-v1/text}"
elif [ "$WINDOW" = "w2" ]; then
    CAP="${3:-$HOME/hivengine-data/captures/ei-v1/image}"
else
    CAP=""
fi
PROMPTS="${4:-$REPO_ROOT/fixtures/prompts/ei-v1.json}"
if [ "$WINDOW" = "w3" ]; then
    BUDGET="${HIVENGINE_BUDGET:-44GB}"
    CTX="${HIVENGINE_CTX:-262144}"
    SLOTS="${HIVENGINE_SLOTS:-2}"
    DRAFTER="${HIVENGINE_DRAFTER:-on}"
else
    BUDGET="${HIVENGINE_BUDGET:-40GB}"
    CTX="${HIVENGINE_CTX:-8192}"
    SLOTS="${HIVENGINE_SLOTS:-1}"
    DRAFTER="${HIVENGINE_DRAFTER:-on}"
fi
# chat-long is >8,192 rows: W1's agreement run needs a larger slot than the 8K bill.
AGREE_CTX="${HIVENGINE_AGREE_CTX:-16384}"
CHUNK="${HIVENGINE_CHUNK:-2048}"
SMALL_CHUNK="${HIVENGINE_SMALL_CHUNK:-512}"
PORT="${HIVENGINE_PORT:-18650}"

for f in "$BIN"; do
    [ -x "$f" ] || { echo "ei_window.sh: REFUSED: binary not found: $f" >&2; exit 2; }
done
[ -d "$PACK" ] || { echo "ei_window.sh: REFUSED: pack not found: $PACK" >&2; exit 2; }
if [ "$WINDOW" = "w1" ] || [ "$WINDOW" = "w2" ]; then
    [ -f "$CAP/manifest.json" ] || { echo "ei_window.sh: REFUSED: capture not found: $CAP" >&2; exit 2; }
fi
if [ "$WINDOW" = "w2" ]; then
    [ -f "$PROMPTS" ] || { echo "ei_window.sh: REFUSED: prompt set not found: $PROMPTS" >&2; exit 2; }
fi

# Guard: another model run in progress. Kills nothing.
python3 - <<'PY'
import subprocess, sys
out = subprocess.check_output(["ps", "-axo", "pid=,rss=,comm="], text=True)
limit_kib = 8 * 1024 * 1024
names = ("hivengine", "mlx_lm", "omlx", "mlx-serve", "mlxserve", "MLX Serve")
bad = []
for line in out.splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) < 3:
        continue
    pid, rss, comm = parts
    try:
        rss = int(rss)
    except ValueError:
        continue
    low = comm.lower()
    if rss > limit_kib or any(n.lower() in low for n in names):
        bad.append(f"pid={pid} rss={rss / (1024 * 1024):.1f}GiB {comm.rsplit('/', 1)[-1]}")
if bad:
    print("ei_window.sh: REFUSED: another model run may be in progress (killing nothing):", file=sys.stderr)
    for b in bad:
        print(f"  {b}", file=sys.stderr)
    sys.exit(3)
PY

DAY="$(date +%Y-%m-%d)"
N=1
while [ -e "$HOME/hivengine-data/runs/$DAY-ei-$WINDOW-$N" ]; do N=$((N + 1)); done
OUT="$HOME/hivengine-data/runs/$DAY-ei-$WINDOW-$N"
mkdir -p "$OUT"
{
    echo "window: ei $WINDOW"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "bin: $BIN ($("$BIN" --version))"
    echo "bin_sha256: $(shasum -a 256 "$BIN" | awk '{print $1}')"
    echo "commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
    echo "pack: $PACK"
    if [ "$WINDOW" = "w1" ]; then
        echo "capture: $CAP"
        echo "budget: $BUDGET ctx: $CTX agree_ctx: $AGREE_CTX chunk: $CHUNK small_chunk: $SMALL_CHUNK"
        echo "tag: family=inkling2 drafter=none kv=16 images=0"
    elif [ "$WINDOW" = "w2" ]; then
        echo "capture: $CAP"
        echo "prompts: $PROMPTS"
        echo "budget: $BUDGET ctx: $CTX chunk: $CHUNK"
        echo "tag: family=inkling2 drafter=none kv=16 images=3"
    elif [ "$WINDOW" = "w3" ]; then
        echo "budget: $BUDGET ctx: $CTX slots: $SLOTS port: $PORT drafter: $DRAFTER"
        echo "tag: family=inkling2 drafter=$DRAFTER kv=16 images=3"
    else
        echo "budget: $BUDGET ctx: $CTX port: $PORT"
        echo "tag: family=inkling2 drafter=on kv=16 images=0"
    fi
} | tee "$OUT/window.txt"

run_step() {
    local name="$1" timeout_s="$2"
    shift 2
    local log="$OUT/$name.log"
    echo ""
    echo "=== [$(date +%H:%M:%S)] step: $name (timeout ${timeout_s}s) ==="
    echo "+ $*" | tee "$log"
    python3 - "$timeout_s" "$log" "$@" <<'PY'
import os, select, signal, subprocess, sys, time
timeout_s, log_path, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
t0 = time.monotonic()
with open(log_path, "ab") as lf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    def kill_group():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    def on_term(_s, _f):
        kill_group()
        sys.exit(143)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    fd = proc.stdout.fileno()
    def emit(b):
        sys.stdout.buffer.write(b); sys.stdout.buffer.flush(); lf.write(b); lf.flush()
    timed_out = False
    while True:
        rem = timeout_s - (time.monotonic() - t0)
        if rem <= 0:
            timed_out = True
            break
        r, _, _ = select.select([fd], [], [], min(1.0, rem))
        if r:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            emit(chunk)
        elif proc.poll() is not None:
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                emit(chunk)
            break
    if timed_out:
        emit(f"\nei_window.sh: TIMEOUT after {timeout_s}s; terminating process group {proc.pid}\n".encode())
        kill_group()
        sys.exit(124)
    rc = proc.wait()
    emit(f"=== step finished in {time.monotonic() - t0:.1f}s (exit {rc}) ===\n".encode())
    sys.exit(rc)
PY
}

summary() {
    {
        echo ""
        echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        for f in "$OUT"/*.log; do
            [ -e "$f" ] || continue
            echo "--- $(basename "$f")"
            grep -E "^(bill:|  [a-z.]+ +[0-9.]+ GiB|readings:|processes above|  [0-9.]+ GiB|PREFLIGHT|load:|memory:|state:|LOADED|vision:|skipped:|drafter:|hivengine: (load:|memory:|warm-up|drafter:|model ready|shutting down)|IDENTITY|W4 |PASS |FAIL |INFO |conformance |family=|prompt [0-9]+ tokens|CANARY|agree-ref:|image-rows |prompt [a-z-]+ +pos|split |overall|AGREE|CHUNK CHECK|ROW CHECK|SCRATCH PROBE|VISION SCRATCH PROBE|peak phys|agree: |=== step finished|ei_window.sh: TIMEOUT)" "$f" || true
        done
        echo "--- after the window"
        pgrep -fl hivengine || echo "no hivengine process left"
    } | tee -a "$OUT/summary.txt"
    echo "ei_window.sh: logs in $OUT"
}
trap summary EXIT

if [ "$WINDOW" = "w1" ]; then
    # 0. The preflight of §0.4: the bill at the window's context and at the agreement's, free memory, processes > 2 GiB.
    run_step "00-preflight" 120 "$BIN" preflight --model "$PACK" --ctx-size "$CTX" --slots 1 --max-resident-mem "$BUDGET"
    run_step "00-preflight-agree" 120 "$BIN" preflight --model "$PACK" --ctx-size "$AGREE_CTX" --slots 1 --max-resident-mem "$BUDGET"
    # 1. Load: upload time, weights measured against the bill.
    run_step "01-load" 900 "$BIN" load --model "$PACK" --ctx-size "$CTX" --max-resident-mem "$BUDGET"
    # 2. The canary (§11): 19×23 → 437, greedy, effort 0.
    run_step "02-canary" 900 "$BIN" generate --model "$PACK" --canary --max-new 1024 \
        --ctx-size "$CTX" --chunk "$CHUNK" --max-resident-mem "$BUDGET"
    # 3. Agreement (7 text prompts), chunk check (chat-long 2,048 vs 512), real-pack row check (1/2/7/15/16 rows), scratch probe.
    run_step "03-agree" 2400 "$BIN" agree --model "$PACK" --capture "$CAP" \
        --ctx-size "$AGREE_CTX" --chunk "$CHUNK" --max-resident-mem "$BUDGET" \
        --chunk-check "$SMALL_CHUNK" --chunk-check-prompt chat-long --row-check --scratch-probe
elif [ "$WINDOW" = "w2" ]; then
    # W2 (T16): vision preflight, vision canary (image "437"), image-row rel_rms + agreement against WR (3 images),
    # patched chunk check (splitting mid-image at 16 rows), vision scratch probe (1024² + 4096², closes U12).
    run_step "00-preflight" 120 "$BIN" preflight --model "$PACK" --ctx-size "$CTX" --slots 1 --max-resident-mem "$BUDGET"
    run_step "01-vision-canary" 900 "$BIN" generate --model "$PACK" --canary \
        --image "$REPO_ROOT/fixtures/prompts/ei-v1/img-digits.png" \
        --max-new 256 --ctx-size "$CTX" --chunk "$CHUNK" --max-resident-mem "$BUDGET"
    run_step "02-vision-agree" 2400 "$BIN" agree --model "$PACK" --capture "$CAP" --prompts "$PROMPTS" \
        --ctx-size "$CTX" --chunk "$CHUNK" --max-resident-mem "$BUDGET" \
        --chunk-check 16 --chunk-check-prompt img-chart --scratch-probe
elif [ "$WINDOW" = "w3" ]; then
    # W3 (T19): preflight, serve through HTTP (2 slots, full context, API key auth), conformance suite, clean stop.
    run_step "00-preflight" 120 "$BIN" preflight --model "$PACK" --ctx-size "$CTX" --slots "$SLOTS" --max-resident-mem "$BUDGET"
    KEYFILE="$OUT/api.key"
    umask 077
    python3 -c 'import secrets; print(secrets.token_hex(24))' >"$KEYFILE"
    chmod 600 "$KEYFILE"
    SRV_LOG="$OUT/01-serve.log"
    SRV_ARGS=(
        --serve --model "$PACK" --host 127.0.0.1 --port "$PORT"
        --ctx-size "$CTX" --max-concurrent "$SLOTS" --max-resident-mem "$BUDGET"
        --api-key-env HIVENGINE_API_KEY
    )
    if [ "$DRAFTER" = "off" ]; then
        SRV_ARGS+=(--no-drafter)
    fi
    HIVENGINE_API_KEY="$(cat "$KEYFILE")" "$BIN" "${SRV_ARGS[@]}" >"$SRV_LOG" 2>&1 &
    SRV_PID=$!
    cleanup_w3() {
        if kill -0 "$SRV_PID" 2>/dev/null; then
            kill -TERM "$SRV_PID" 2>/dev/null || true
            wait "$SRV_PID" 2>/dev/null || true
        fi
        rm -f "$KEYFILE"
        summary
    }
    trap cleanup_w3 EXIT
    echo "=== waiting for server (pid $SRV_PID) on 127.0.0.1:$PORT ==="
    python3 - "$PORT" "$SRV_PID" "$SRV_LOG" "$KEYFILE" <<'PY'
import os, sys, time, urllib.request
port, pid, log, keyfile = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
with open(keyfile, "r", encoding="utf-8") as fh:
    key = fh.read().strip()
t0 = time.monotonic()
deadline = t0 + 600
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print(f"ei_window.sh: server exited early; see {log}", file=sys.stderr)
        sys.exit(1)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=2) as r:
            if r.status == 200:
                print(f"server ready in {time.monotonic() - t0:.1f}s")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
print("ei_window.sh: server ready timeout", file=sys.stderr)
sys.exit(124)
PY
    W3_TIMEOUT="${HIVENGINE_W3_TIMEOUT:-5400}"
    W3_FULL_CTX="${HIVENGINE_FULL_CTX:-$CTX}"
    run_step "02-conformance" "$W3_TIMEOUT" python3 -I "$REPO_ROOT/tools/e4_conformance.py" \
        --url "http://127.0.0.1:$PORT" --key-file "$KEYFILE" \
        --profile inkling --image-dir "$REPO_ROOT/fixtures/prompts/ei-v1" \
        --full-ctx "$W3_FULL_CTX" --slots "$SLOTS"
    kill -TERM "$SRV_PID" 2>/dev/null || true
    SRV_RC=0
    wait "$SRV_PID" || SRV_RC=$?
    echo "INFO server_shutdown_exit=$SRV_RC" | tee -a "$OUT/02-conformance.log"
    if [ "$SRV_RC" -ne 0 ]; then
        echo "ei_window.sh: server exited non-zero on SIGTERM ($SRV_RC)" >&2
        exit 1
    fi
else
    # W4 (T20): preflight, then serve on loopback with dflash2/ active, run identity + acceptance + speed, stop cleanly.
    run_step "00-preflight" 120 "$BIN" preflight --model "$PACK" --ctx-size "$CTX" --slots 1 --max-resident-mem "$BUDGET"
    SRV_LOG="$OUT/01-serve.log"
    "$BIN" --serve --model "$PACK" --host 127.0.0.1 --port "$PORT" \
        --ctx-size "$CTX" --max-concurrent 1 --max-resident-mem "$BUDGET" >"$SRV_LOG" 2>&1 &
    SRV_PID=$!
    cleanup_srv() {
        if kill -0 "$SRV_PID" 2>/dev/null; then
            kill -TERM "$SRV_PID" 2>/dev/null || true
            wait "$SRV_PID" 2>/dev/null || true
        fi
        summary
    }
    trap cleanup_srv EXIT
    echo "=== waiting for server (pid $SRV_PID) on 127.0.0.1:$PORT ==="
    python3 - "$PORT" "$SRV_PID" "$SRV_LOG" <<'PY'
import os, sys, time, urllib.request, json
port, pid, log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print(f"ei_window.sh: server exited early; see {log}", file=sys.stderr)
        sys.exit(1)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                print("server ready")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
print("ei_window.sh: server ready timeout", file=sys.stderr)
sys.exit(124)
PY
    run_step "02-w4" 1800 python3 -I "$REPO_ROOT/tools/ei_w4.py" \
        --base-url "http://127.0.0.1:$PORT" --model auto --jsonl "$OUT/w4.jsonl"
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
fi
