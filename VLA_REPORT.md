# exp/vla report (07:15 UTC, late: engine 8094 died ~02:55, machine idle/overloaded until ~07:10)

Branch exp/vla, commits 9ddcce0 (data) and 710c01f (pipeline). Data: /private/tmp/claude-501/vla-data (not in git).

## Data
- Inventory and split rules: DATA.md on exp/vla. Videos, sim-check, dev 0-7 and test 100-107 are never trained on (builder refuses them).
- Recorder = scripted policy served by rc_sdk (tools/vla/recording_policy.py), driven by the organizers' runner (--judged, journals).
- Collected (train seeds, bolt_to_tray): 075cfdd seeds 1000-1022 -> 16 successes / 23; modular-v2 seeds 1010-1011 so far (identical outcomes to 075cfdd on the same seeds).
- Fixture (v2) batches had not started when the engine died. Restarted 07:14: tools/vla/rollout_v2.sh, tray + fixture interleaved, resumable.
- Split: val = seed%10==9 -> 1009, 1019 so far; train = the other 14. Fixture: 0.

## Pipeline status
- build_dataset.py -> LeRobot v3 dataset (10 Hz, 3x 180x320, state 7, action 7). Verified on a small subset.
- lerobot-train (lerobot 0.7.0, same as the judged image) 2-step CPU dry run: OK, checkpoint saved. CPU = 260 s/step -> GPU required.
- Offline load in the judged-image way: OK only if the repo carries vlm/ (SmolVLM2-500M config+processor+tokenizer) and the adapter sets vlm_model_name + tokenizer to /weights/vlm (policy/vla.py does). Load 19 s.
- Latency per 16-step chunk: CPU 7 s (too slow for 90 s budget), MPS 1.0 s (fits). Judged GPU likely faster.
- policy/vla.py adapter: recorder-identical downscale, 2 sim steps per model frame, gripper from output 7, every step through motion.clear() limits.
- Harness smoke test of the served dry checkpoint: NOT verified (stalled at readiness while the machine was down).

## Modal
- No token on this Mac (no ~/.modal.toml, no MODAL_* env, no CLI). Needs: `modal token new` from an account in maxjcleary's workspace,
  then `modal run tools/vla/modal_train.py::upload --ds <ds>` and `::train`. Paid GPU job: waiting for orchestrator OK.

## Estimate
- Will not beat the scripted policy before 12:30: the data only covers what the scripted policy already solves, and the model
  cannot be trained or evaluated until Modal is signed in. Deliverable = dataset + pipeline.

## Paused 07:30 UTC (orchestrator decision: CPU goes to scripted candidates)

Final state: bolt_to_tray 18 successes / 30 rollouts on train seeds (075cfdd 1000-1022, modular-v2 1010-1014; same
outcome per seed). Fixture: 0. `ds_v1` (built 07:22, 14 train / 2 val episodes, 1611 / 221 frames, 358 MB) is left at
`/private/tmp/claude-501/vla-data/ds_v1`, not uploaded anywhere. Engine, policy, runner and rollout script stopped.

## Commands to resume

Paths: `R=/private/tmp/claude-501/exp-vla` (this branch), `V=/private/tmp/claude-501/vla-policy-v2` (modular-v2 @ 44fada0
plus `tools/vla/recording_policy.py` copied in), `C=/Users/christian/reality-check/reality-check-contestants`,
`D=/private/tmp/claude-501/vla-data`. One engine and one policy, low priority. Run outside the Bash sandbox.

Local env (lerobot 0.7.0, the judged image's versions):

    uv venv --python 3.12 /private/tmp/claude-501/vla-env
    VIRTUAL_ENV=/private/tmp/claude-501/vla-env uv pip install "lerobot[smolvla,dataset,training]==0.7.0" \
      torch==2.14.1 torchvision==0.29.1 transformers==5.22.2 num2words==0.5.14 mujoco==4.0.1 scipy modal

More demos (resumable; skips finished batches):

    (cd $C/engine && MUJOCO_GL=cgl nice -n 15 .venv/bin/python -m rc_engine --port 8094) &
    (cd $V && RC_REC_DIR=$D/raw RC_REC_CHUNK=2 RC_WEIGHTS_DIR=$V/policy/modular PYTHONPATH=$V:$V/rc_sdk \
       nice -n 15 /private/tmp/claude-501/evalenv/bin/python -m rc_sdk --port 8084 \
       --policy tools.vla.recording_policy:RecordingPolicy) &
    nice -n 15 $R/tools/vla/rollout_v2.sh

Rebuild ds_v1 (or a newer version) from raw/ + journals/:

    cd $R && /private/tmp/claude-501/vla-env/bin/python -m tools.vla.build_dataset --data $D --out $D/ds_v1

Train on Modal (paid GPU; needs the orchestrator's OK):

    modal token new                     # an account in the team's Modal workspace
    cd $R
    /private/tmp/claude-501/vla-env/bin/modal run tools/vla/modal_train.py::upload --ds $D/ds_v1 --name v1
    /private/tmp/claude-501/vla-env/bin/modal run tools/vla/modal_train.py::train --run v1 --ds v1 --steps 20000 --batch-size 64
    /private/tmp/claude-501/vla-env/bin/modal volume get rc-vla runs/v1/checkpoints/last/pretrained_model $D/runs/v1

Evaluate with the organizers' harness on test seeds 100-107 (engine 8094 running, Mac GPU):

    $R/tools/vla/eval_harness.sh $D/runs/v1 $D/hf/vlm 100-107

Model repo layout for submission (do not upload without the orchestrator's OK): `vla/` = the checkpoint's
`pretrained_model/` files, `vlm/` = SmolVLM2-500M-Video-Instruct `*.json`, `*.txt`, `tokenizer*` (no weights);
manifest entry point `policy.vla:VLAPolicy`. Offline check:
`HF_HUB_OFFLINE=1 HF_HOME=$(mktemp -d) python -m tools.vla.offline_check --weights <dir> --device cpu`.
