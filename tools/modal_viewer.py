"""Deploy the team's browser viewer with `modal deploy tools/modal_viewer.py`."""

from pathlib import Path

import modal

app = modal.App("rc-viewer")
volume = modal.Volume.from_name("rc-episode-videos", create_if_missing=True)
directory = Path("/episodes")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("fastapi>=0.115.6")
         .add_local_python_source("tools"))


@app.function(image=image, volumes={str(directory): volume})
@modal.asgi_app()
def viewer():
    from tools.episode_viewer import create_viewer

    return create_viewer(directory, reload=volume.reload)


@app.function(image=image, volumes={str(directory): volume}, max_containers=1)
def publish_episode(name: str, frame: bytes, video: bytes | None = None):
    from tools.episode_viewer import VIDEO_NAME

    if not VIDEO_NAME.fullmatch(name):
        raise ValueError("invalid recording name")
    volume.reload()
    temp = directory / "latest.jpg.partial"
    temp.write_bytes(frame)
    temp.replace(directory / "latest.jpg")
    if video is not None:
        path = directory / f"{name}.mp4"
        temp = path.with_suffix(".partial")
        temp.write_bytes(video)
        temp.replace(path)
    volume.commit()
