"""Run the Reality Check simulator (rc_engine) on Modal, reachable over HTTPS.

Usage (from the repo root, after `pip install modal` and `modal setup`):

    modal serve tools/modal_engine.py     # dev: live while this terminal is open
    modal deploy tools/modal_engine.py    # stays up until you stop it
    modal deploy tools/modal_engine.py::debug_app    # separate engine with spectator cameras

Modal prints a URL like https://<you>--rc-engine-engine.modal.run
Check it with:  curl <URL>/healthz   and   curl <URL>/tasks

Point the practice runner (or your own data-generation script) at that URL
instead of http://127.0.0.1:8090.

Not part of the submitted policy. Judging ignores this file.
"""

import subprocess

import modal

# The organisers' public contestant pack. Pin a commit for reproducibility if you like.
PACK_REPO = "https://github.com/lucasucal/reality-check-contestants"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Same system libraries as engine/Dockerfile: EGL for GPU rendering, OSMesa as CPU fallback.
    .apt_install("git", "libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("uv")
    .run_commands(
        f"git clone --depth 1 {PACK_REPO} /src",
        "cp -r /src/engine /app",
        "cd /app && UV_PYTHON_DOWNLOADS=never uv sync --frozen --no-dev --no-install-project",
        "chmod +x /app/docker-entrypoint.sh",
    )
    .env(
        {
            "PATH": "/app/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONUNBUFFERED": "1",
            "RC_ENGINE_HOST": "0.0.0.0",
            "RC_ENGINE_PORT": "8090",
            "RC_EMBODIMENT": "ur12e_robotiq_2f140",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
        }
    )
)

app = modal.App("rc-engine", image=image)
debug_app = modal.App("rc-engine-debug", image=image.env({"RC_AUDIENCE_CAMERAS": "1"}))


def _start_engine():
    # The organisers' entrypoint probes EGL and falls back to OSMesa (CPU) if needed.
    subprocess.Popen(["sh", "/app/docker-entrypoint.sh"], cwd="/app")


@app.function(
    gpu=["L4", "A10G", "T4", "L40S"],  # first free GPU wins; EGL rendering is ~30x faster than CPU
    timeout=24 * 60 * 60,  # allow long data-generation sessions
    scaledown_window=15 * 60,
    max_containers=1,      # one engine; episodes keep state on the server
)
@modal.concurrent(max_inputs=32)
@modal.web_server(8090, startup_timeout=10 * 60)
def engine():
    _start_engine()


@debug_app.function(
    gpu=["L4", "A10G", "T4", "L40S"],
    timeout=24 * 60 * 60,
    scaledown_window=15 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(8090, startup_timeout=10 * 60)
def engine_debug():
    _start_engine()
