#!/usr/bin/env bash
# Practice this repo's policy on the public tasks on a GPU box without Docker
# (e.g. the modal-h100 Devin outpost). Runs the public engine natively with EGL,
# serves our Policy class with rc_sdk, and drives both with the organisers' runner.
#
#   RC_PACK_DIR=/path/to/reality-check-practice tools/gpu_practice.sh WEIGHTS_DIR [runner args...]
#   tools/gpu_practice.sh /path/to/weights --seeds 0-3 --tasks bolt_to_tray
#
# Defaults: --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-1 --judged.
# This skips the judged image, mounts and checks; confirm with `practice run`
# (contestants/PRACTICE.md) before submitting. Not part of the submission.
set -euo pipefail

[[ $# -ge 1 ]] || { sed -n '2,11p' "$0" >&2; exit 2; }
weights=$(realpath "$1"); shift
policy_repo=$(cd "$(dirname "$0")/.." && pwd)
pack=${RC_PACK_DIR:?set RC_PACK_DIR to the unzipped contestant pack (reality-check-practice/, with contestants/SAFETY.md)}
logs=${RC_LOG_DIR:-$policy_repo/.practice}
mkdir -p "$logs"

[[ -f $pack/contestants/SAFETY.md ]] || { echo "$pack is an old pack (no contestants/SAFETY.md); use the latest zip" >&2; exit 2; }
echo "contestant pack $(cat "$pack/PUBLISHED_FROM" 2>/dev/null || echo unknown)"
(cd "$pack/engine" && uv sync -q)
(cd "$pack/runner" && uv sync -q)

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT

wait_ready() {
    for _ in $(seq 600); do
        curl -fsS --max-time 2 "http://127.0.0.1:$1/readyz" 2>/dev/null | grep -q '"ready": *true' && return
        kill -0 "$2" 2>/dev/null || { echo "service on :$1 exited; see $3" >&2; exit 1; }
        sleep 1
    done
    echo "service on :$1 not ready after 10 min; see $3" >&2; exit 1
}

(cd "$pack/engine" && exec env MUJOCO_GL=egl .venv/bin/python -u -m rc_engine) > "$logs/engine.log" 2>&1 &
pids+=($!); wait_ready 8090 "${pids[-1]}" "$logs/engine.log"

(cd "$policy_repo" && exec env PYTHONPATH="rc_sdk:." RC_WEIGHTS_DIR="$weights" python3 -u -m rc_sdk) > "$logs/policy.log" 2>&1 &
pids+=($!); wait_ready 8080 "${pids[-1]}" "$logs/policy.log"

[[ $# -gt 0 ]] || set -- --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-1 --judged
(cd "$pack/runner" && uv run python -m rc_runner.practice \
    --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 "$@") > "$logs/result.json"
echo "JSON result: $logs/result.json; logs in $logs"
