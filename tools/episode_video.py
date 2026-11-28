"""Capture spectator and policy cameras from any Reality Check engine episode."""

import base64
from io import BytesIO
import re
import subprocess
import time

from PIL import Image, ImageDraw, ImageOps

TILE = (320, 200)
CAMERAS = ("booth", "side", "orbit", "left", "wrist", "right")


def tiled_jpeg(payload, task, seed):
    images = payload["observation"]["images"]
    views = payload.get("views", {})
    cameras = [name for name in CAMERAS if name in images or name in views]
    if not cameras:
        raise ValueError("engine response has no camera frames")
    canvas = Image.new("RGB", (TILE[0] * 3, TILE[1] * ((len(cameras) + 2) // 3) + 36), "#111827")
    draw = ImageDraw.Draw(canvas)
    score = f'{payload["score"]:.2f}' if "score" in payload else "n/a"
    status = "success" if payload.get("success") else "finished" if payload.get("done") else "running"
    draw.text((12, 9), f'{task}   |   seed {seed}   |   step {payload["step"]}   |   score {score}   |   {status}',
              fill="white", font_size=17)
    for i, name in enumerate(cameras):
        x, y = i % 3 * TILE[0], i // 3 * TILE[1] + 36
        with Image.open(BytesIO(base64.b64decode(views.get(name) or images[name]))) as source:
            frame = ImageOps.contain(source.convert("RGB"), (TILE[0], TILE[1] - 20))
        canvas.paste(frame, (x + (TILE[0] - frame.width) // 2, y))
        draw.text((x + 10, y + TILE[1] - 18), name, fill="white")
    image = BytesIO()
    canvas.save(image, "JPEG", quality=85)
    return image.getvalue()


class EpisodeVideo:
    """Use as a context manager, passing each engine reset/step response to the instance."""

    def __init__(self, directory, task, seed, *, publish=False):
        if not re.fullmatch(r"[a-z0-9_]+", task):
            raise ValueError("expected a Reality Check task id")
        self.directory = directory
        self.task = task
        self.seed = seed
        self.name = self.path = self.partial = self.encoder = self.last = None
        self.last_step = 0
        self.next_update = 0
        self.publisher = None
        if publish:
            import modal

            self.publisher = modal.Function.from_name("rc-viewer", "publish_episode")

    def __enter__(self):
        return self

    def __call__(self, payload):
        image = tiled_jpeg(payload, self.task, self.seed)
        if self.encoder is None:
            episode_id = payload["episode_id"]
            if not re.fullmatch(r"[0-9a-f]{32}", episode_id):
                raise ValueError("unexpected engine episode id")
            self.name = f"{self.task}-seed-{self.seed}-{episode_id}"
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / (self.name + ".mp4")
            self.partial = self.path.with_suffix(".partial.mp4")
            self.encoder = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", "20",
                 "-vcodec", "mjpeg", "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.partial)], stdin=subprocess.PIPE)
        elif self.last is not None:
            for _ in range(payload["step"] - self.last_step):
                self.encoder.stdin.write(self.last)
        self.last, self.last_step = image, payload["step"]
        latest = self.directory / (self.name + ".jpg.partial")
        latest.write_bytes(image)
        latest.replace(self.directory / "latest.jpg")
        if self.publisher and not payload.get("done") and time.monotonic() >= self.next_update:
            self.publisher.remote(self.name, image)
            self.next_update = time.monotonic() + 1.5

    def __exit__(self, exc_type, exc, traceback):
        if self.encoder is None:
            return
        pipe_error = None
        try:
            if exc_type is None:
                for _ in range(20):
                    self.encoder.stdin.write(self.last)
        except BrokenPipeError as error:
            pipe_error = error
        try:
            self.encoder.stdin.close()
        except BrokenPipeError as error:
            pipe_error = error
        code = self.encoder.wait()
        if exc_type is None and code == 0 and pipe_error is None:
            self.partial.replace(self.path)
            if self.publisher:
                self.publisher.remote(self.name, self.last, self.path.read_bytes())
        else:
            self.partial.unlink(missing_ok=True)
            if exc_type is None:
                raise RuntimeError(f"ffmpeg exited with status {code}") from pipe_error
