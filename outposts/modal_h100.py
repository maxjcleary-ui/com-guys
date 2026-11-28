"""Modal application for one Devin worker.

Generated once by modal-devin. This is application code and may be edited.
"""

import modal

from modal_devin import Worker

worker = Worker.from_env(
    'modal-h100',
    outpost_id='outpost_env-60f61a393e3d40feb014a5062bc730af',
    api_url='https://api.devin.ai',
)

app = modal.App(
    'modal-devin-modal-h100',
    tags={"service": "modal-devin"},
)
devin_secret = modal.Secret.from_name('devin-outposts-token')
wandb_secret = modal.Secret.from_name("wandb")
# Persistent storage for datasets, checkpoints and LoRA weights across sessions.
training_volume = modal.Volume.from_name("devin-training", create_if_missing=True)
# Persistent storage for training telemetry: logs, metrics, W&B offline runs, validation renders.
telemetry_volume = modal.Volume.from_name("devin-telemetry", create_if_missing=True)
controller_image = worker.controller_image()

base_image = (
    worker.base_image()
    # Add every application-specific build step here.
    # .apt_install("ripgrep")
    # .run_commands("git clone https://github.com/your-org/app /root/workspace/app")
    .env({"WANDB_DIR": "/root/telemetry/wandb", "TELEMETRY_DIR": "/root/telemetry"})
    .uv_pip_install(
        "torch",
        "torchvision",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
        "datasets",
        "bitsandbytes",
        "wandb",
        "modal",
    )
)

# Adds the modal-devin runtime after all user image customization.
image = worker.prepare_image(base_image)


@app.function(
    name="session",
    image=image,
    secrets=[devin_secret],
    timeout=worker.session_function_timeout_seconds,
)
def session(session_id: str) -> None:
    worker.run_session(
        session_id,
        app=app,
        image=image,
        gpu="H100",
        cpu=8,
        memory=65536,
        volumes={"/root/training": training_volume, "/root/telemetry": telemetry_volume},
        secrets=[wandb_secret],
    )


@app.function(
    name="scheduler",
    image=controller_image,
    secrets=[devin_secret],
    schedule=modal.Period(seconds=worker.settings.scheduler_interval_seconds),
    max_containers=1,
)
def scheduler() -> None:
    worker.dispatch_pending_sessions(session.spawn)
