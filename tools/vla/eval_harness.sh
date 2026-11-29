#!/bin/bash
# Score a fine-tuned SmolVLA checkpoint with the organizers' harness on the TEST seeds (100-107).
#   tools/vla/eval_harness.sh <checkpoint_dir (pretrained_model)> <vlm_dir> [seeds]
# Run outside the Bash sandbox. Ports: engine $EP (default 8094, must already run), policy $PP (default 8084).
# MAX_STEPS=N caps each repetition (smoke tests only; reported numbers use no cap).
# Never tune on these seeds; dev seeds 0-7 are for debugging.
set -euo pipefail
CKPT=$1; VLM=$2; SEEDS=${3:-100-107}; EP=${EP:-8094}; PP=${PP:-8084}; TASKS=${TASKS:-bolt_to_tray,bolt_and_nut_to_fixture}
C=/Users/christian/reality-check/reality-check-contestants
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=${VLA_PY:-/private/tmp/claude-501/vla-env/bin/python}
W=$(mktemp -d /private/tmp/claude-501/vla-weights-XXXX)
ln -s "$(cd "$CKPT" && pwd)" "$W/vla"; ln -s "$(cd "$VLM" && pwd)" "$W/vlm"
OUT=/private/tmp/claude-501/vla-data/eval/$(date -u +%H%M%S); mkdir -p "$OUT"
cd "$R"
HF_HUB_OFFLINE=1 HF_HOME=$(mktemp -d) RC_VLA_DEVICE=${RC_VLA_DEVICE:-mps} PYTORCH_ENABLE_MPS_FALLBACK=1 \
  RC_WEIGHTS_DIR=$W PYTHONPATH=$R:$R/rc_sdk "$PY" -m rc_sdk --port $PP --policy policy.vla:VLAPolicy \
  > "$OUT/policy.log" 2>&1 &
PID=$!; trap 'kill $PID' EXIT
cd $C/runner
.venv/bin/python -m rc_runner.practice --engine http://127.0.0.1:$EP --policy http://127.0.0.1:$PP \
  --tasks $TASKS --seeds "$SEEDS" --judged --ready-timeout 300 ${MAX_STEPS:+--max-steps $MAX_STEPS} \
  --journal-dir "$OUT/journals" > "$OUT/result.json" 2> "$OUT/result.err"
tail -20 "$OUT/result.err"; echo "result: $OUT/result.json"
