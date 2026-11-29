"""Fine-tune SmolVLA on our scripted-policy dataset on Modal, with lerobot's own trainer.

Nothing here runs without a Modal token and the orchestrator's OK (it starts a paid GPU job).

  modal token new                                   # once, from an account in the team's workspace
  modal run tools/vla/modal_train.py::upload --ds /private/tmp/claude-501/vla-data/ds_v1
  modal run tools/vla/modal_train.py::train --run v1 --steps 20000 --batch-size 64
  modal volume get rc-vla runs/v1/checkpoints/last/pretrained_model ./vla_v1   # then assemble /weights

The Volume `rc-vla` holds  ds/<name>/{train,val}  and  runs/<run>/  (lerobot output_dir).
Nothing is pushed to the Hugging Face Hub from here (--policy.push_to_hub=false).
"""

from __future__ import annotations

import subprocess

import modal

APP = modal.App("rc-vla-train")
VOL = modal.Volume.from_name("rc-vla", create_if_missing=True)
HF_CACHE = modal.Volume.from_name("rc-vla-hf-cache", create_if_missing=True)

# Same library versions as the judged image (contestants/KNOWN-ISSUES.md, runtime/locks).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "lerobot[smolvla,dataset,training]==0.7.0",
        "torch==2.14.1",
        "torchvision==0.29.1",
        "transformers==5.22.2",
        "num2words==0.5.14",
    )
    .env({"HF_HOME": "/hf"})
)


@APP.function(image=image, volumes={"/vol": VOL}, timeout=1800)
def _ls(path: str = "/vol") -> str:
    return subprocess.run(["find", path, "-maxdepth", "3"], capture_output=True, text=True).stdout


@APP.local_entrypoint()
def upload(ds: str, name: str = "v1"):
    """Copy a local dataset dir (with train/ and val/) into the Volume at ds/<name>."""
    with VOL.batch_upload(force=True) as batch:
        batch.put_directory(ds, f"/ds/{name}")
    print(_ls.remote(f"/vol/ds/{name}"))


@APP.function(image=image, gpu=["H100", "A100-80GB", "A100", "L40S"], volumes={"/vol": VOL, "/hf": HF_CACHE},
              timeout=6 * 3600)
def _train(run: str, ds: str, steps: int, batch_size: int, save_freq: int, extra: list[str]):
    cmd = [
        "lerobot-train",
        "--policy.path=lerobot/smolvla_base",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/rc-scripted-{ds}",
        f"--dataset.root=/vol/ds/{ds}/train",
        f"--output_dir=/vol/runs/{run}",
        f"--job_name={run}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={save_freq}",
        "--log_freq=100",
        "--num_workers=8",
        *extra,
    ]
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    # Commit checkpoints as they appear so a timeout does not lose them.
    while proc.poll() is None:
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            VOL.commit()
    VOL.commit()
    if proc.returncode:
        raise RuntimeError(f"lerobot-train exited {proc.returncode}")
    return _ls.local(f"/vol/runs/{run}")


@APP.local_entrypoint()
def train(run: str = "v1", ds: str = "v1", steps: int = 20000, batch_size: int = 64, save_freq: int = 5000,
          extra: str = ""):
    print(_train.remote(run, ds, steps, batch_size, save_freq, extra.split() if extra else []))
