"""Offline segmentation for the Find and Check stages of the policy loop.

Design contract (brief, Part 1): a heavyweight segmenter (SAM 3) is allowed to
run only inside Find and Check. Approach steering and the Act watchdog use a
cheap tracker instead. This module owns the heavyweight path only:

* ``SegmentationBackend`` — the interface a model implements. Production uses
  ``Sam3Backend``; tests use ``StubBackend``.
* ``Sam3Backend`` — loads SAM 3 strictly from the locally packaged weights
  directory (``RC_WEIGHTS_DIR``, mounted read-only at ``/weights`` in the
  judged image). It sets the Hugging Face offline flags before importing
  transformers, passes ``local_files_only=True``, and raises
  ``OfflineModelUnavailable`` — never a network fetch — when weights, torch,
  or transformers are missing.
* ``FindCheckSegmenter`` — runs the backend on the camera views and applies
  cross-view rejection: a candidate is kept only if a geometrically
  consistent candidate exists in the other side view. Specular reflections
  appear in one view only, so they fail this test.

Cross-view consistency uses normalised image coordinates, not calibration:
the brief says the side cameras are rough finders and must not be calibrated
for now. A real part seen by both side cameras shares its vertical position
and apparent size within tolerance; its horizontal position may differ
(free parallax). A reflection glints in one camera only and has no
counterpart in the other.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np


class OfflineModelUnavailable(RuntimeError):
    """Raised when a locally packaged model cannot be loaded without fetching."""


@dataclass
class MaskCandidate:
    """One segmented object in one camera view."""

    mask: np.ndarray  # HxW bool
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1, pixels
    score: float
    view: str
    label: str = "part"

    @property
    def centroid(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            x0, y0, x1, y1 = self.bbox
            return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        return (float(xs.mean()), float(ys.mean()))

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    def normalized(self) -> dict[str, float]:
        h, w = self.mask.shape
        cx, cy = self.centroid
        return {
            "cx": cx / w,
            "cy": cy / h,
            "w": (self.bbox[2] - self.bbox[0]) / w,
            "h": (self.bbox[3] - self.bbox[1]) / h,
            "area": self.area / (w * h),
        }


@dataclass
class SegmentationResult:
    """Accepted and rejected candidates for one Find/Check call."""

    accepted: list[MaskCandidate] = field(default_factory=list)
    rejected: list[tuple[MaskCandidate, str]] = field(default_factory=list)


class SegmentationBackend(Protocol):
    """The heavyweight segmenter interface used by Find and Check only."""

    name: str

    def load(self) -> None: ...

    def segment(self, image: np.ndarray, view: str,
                prompts: Sequence[str]) -> list[MaskCandidate]: ...


SIDE_VIEWS = ("left", "right")

# Cross-view tolerances in normalised units. The side cameras are
# uncalibrated, so horizontal parallax is unconstrained; vertical position
# and apparent size must agree.
MATCH_TOL_CY = 0.10
MATCH_TOL_SIZE_RATIO = 0.5  # candidate heights may differ by at most 50%


def _cross_view_consistent(a: MaskCandidate, b: MaskCandidate) -> bool:
    """True when two candidates in different side views plausibly see the same part."""
    na, nb = a.normalized(), b.normalized()
    if abs(na["cy"] - nb["cy"]) > MATCH_TOL_CY:
        return False
    ha, hb = max(na["h"], 1e-6), max(nb["h"], 1e-6)
    if abs(ha - hb) / max(ha, hb) > MATCH_TOL_SIZE_RATIO:
        return False
    return True


class FindCheckSegmenter:
    """Runs a SegmentationBackend inside Find and Check with cross-view rejection."""

    def __init__(self, backend: SegmentationBackend,
                 prompts: Sequence[str] = ("bolt", "washer", "nut")) -> None:
        self.backend = backend
        self.prompts = tuple(prompts)
        self.calls: list[tuple[str, str]] = []  # (stage, view) audit trail

    def _run(self, stage: str, images: dict[str, np.ndarray]) -> SegmentationResult:
        per_view: dict[str, list[MaskCandidate]] = {}
        for view in SIDE_VIEWS:
            if view not in images:
                continue
            self.calls.append((stage, view))
            per_view[view] = self.backend.segment(images[view], view, self.prompts)

        result = SegmentationResult()
        for view, cands in per_view.items():
            others = [c for v, cs in per_view.items() if v != view for c in cs]
            for cand in cands:
                if any(_cross_view_consistent(cand, o) for o in others):
                    result.accepted.append(cand)
                else:
                    result.rejected.append(
                        (cand, f"no consistent candidate in other side view ({view})"))
        return result

    def find(self, images: dict[str, np.ndarray]) -> SegmentationResult:
        """Locate candidate parts once, at the start of a step."""
        return self._run("find", images)

    def check(self, images: dict[str, np.ndarray]) -> SegmentationResult:
        """Re-measure the result after Act, for pass/fail against the goal."""
        return self._run("check", images)


class Sam3Backend:
    """SAM 3 loaded from the local weights snapshot only — never from the network.

    The judged image provides torch and transformers (>=5.22.2 ships SAM 3
    natively). Weights must sit under ``<weights_dir>/sam3/`` as a plain
    Hugging Face snapshot (config.json, model safetensors, processor files).
    """

    name = "sam3"

    def __init__(self, weights_dir: str | Path | None = None,
                 subfolder: str = "sam3", device: str | None = None) -> None:
        root = Path(weights_dir or os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        self.model_path = root / subfolder
        self.device = device
        self._model = None
        self._processor = None

    def load(self) -> None:
        if not self.model_path.is_dir():
            raise OfflineModelUnavailable(
                f"{self.model_path} is missing: package a SAM 3 HF snapshot under "
                f"{self.model_path.name}/ in the weights repo (nothing is fetched at startup)")
        # Enforce offline before transformers can touch the hub.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:  # judged image provides both
            raise OfflineModelUnavailable(
                f"SAM 3 runtime unavailable: {exc}") from exc

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = Sam3Processor.from_pretrained(
            str(self.model_path), local_files_only=True)
        self._model = Sam3Model.from_pretrained(
            str(self.model_path), local_files_only=True).to(device).eval()
        self.device = device
        print(f"[sam3] loaded {self.model_path} on {device} (offline)", flush=True)

    def segment(self, image: np.ndarray, view: str,
                prompts: Sequence[str]) -> list[MaskCandidate]:
        if self._model is None or self._processor is None:
            raise RuntimeError("Sam3Backend.load() has not run")
        import torch
        from PIL import Image

        pil = Image.fromarray(image.astype(np.uint8))
        out: list[MaskCandidate] = []
        for prompt in prompts:
            inputs = self._processor(images=pil, text=prompt,
                                     return_tensors="pt").to(self.device)
            with torch.inference_mode():
                res = self._model(**inputs)
            pp = self._processor.post_process_instance_segmentation(
                res, threshold=0.5, target_sizes=[pil.size[::-1]])[0]
            for mask, score in zip(pp["masks"], pp["scores"]):
                m = mask.detach().cpu().numpy().astype(bool)
                ys, xs = np.nonzero(m)
                if len(xs) == 0:
                    continue
                out.append(MaskCandidate(
                    mask=m,
                    bbox=(float(xs.min()), float(ys.min()),
                          float(xs.max() + 1), float(ys.max() + 1)),
                    score=float(score), view=view, label=prompt))
        return out


class StubBackend:
    """Colour-threshold segmenter for tests and offline development.

    Finds bright, roughly uniform blobs — the same weak signal the current
    brightness-based policy uses, so reflective failure frames exercise it.
    """

    name = "stub"

    def __init__(self, threshold: int = 160, min_area: int = 25) -> None:
        self.threshold = threshold
        self.min_area = min_area
        self.n_calls = 0

    def load(self) -> None:
        pass

    def segment(self, image: np.ndarray, view: str,
                prompts: Sequence[str]) -> list[MaskCandidate]:
        self.n_calls += 1
        gray = image.mean(axis=-1) if image.ndim == 3 else image
        bright = gray >= self.threshold
        seen = np.zeros(bright.shape, bool)
        cands: list[MaskCandidate] = []
        h, w = bright.shape
        for y in range(h):
            for x in range(w):
                if not bright[y, x] or seen[y, x]:
                    continue
                # flood fill the blob
                stack, pts = [(y, x)], []
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    pts.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and bright[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                if len(pts) < self.min_area:
                    continue
                m = np.zeros(bright.shape, bool)
                ys = [p[0] for p in pts]
                xs = [p[1] for p in pts]
                for p in pts:
                    m[p] = True
                cands.append(MaskCandidate(
                    mask=m,
                    bbox=(float(min(xs)), float(min(ys)),
                          float(max(xs) + 1), float(max(ys) + 1)),
                    score=1.0, view=view))
        return cands
