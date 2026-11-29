#!/bin/bash
# Train-split rollouts of the scripted policy through the organizers' runner. Seeds 1000+ only.
# Small batches; a batch with a complete result JSON is skipped, so the script can be rerun.
cd /Users/christian/reality-check/reality-check-contestants/runner
D=/private/tmp/claude-501/vla-data
mkdir -p $D/results
run() { # task first last maxsteps
  tag=v2_$1_$2
  if python3 -c "import json,sys; json.load(open('$D/results/$tag.json'))['episodes']" 2>/dev/null; then return; fi
  rm -rf $D/journals/$tag
  .venv/bin/python -m rc_runner.practice --engine http://127.0.0.1:8094 --policy http://127.0.0.1:8084 \
    --tasks $1 --seeds $2-$3 --judged --max-steps $4 --warmup-acts 0 --journal-dir $D/journals/$tag \
    > $D/results/$tag.json 2> $D/results/$tag.err
  echo "$(date -u +%H:%M:%S) $tag exit $?"
}



# Policy: overnight/modular-v2 @ 44fada0 (orchestrator, 02:4x). Interleave tray and fixture batches.
for i in $(seq 0 19); do
  run bolt_to_tray $((1010 + 5*i)) $((1014 + 5*i)) 600
  run bolt_and_nut_to_fixture $((1000 + 4*i)) $((1003 + 4*i)) 1000
done
