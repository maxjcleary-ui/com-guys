"""Tests for policy/segmentation.py — run with `python3 -m unittest` (stdlib only).

The StubBackend exercises the Find/Check interface, cross-view rejection and
the offline-loading contract without torch or GPU. Sam3Backend tests verify it
fails closed (OfflineModelUnavailable, no fetch) when weights are absent.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy.segmentation import (  # noqa: E402
    FindCheckSegmenter, MaskCandidate, OfflineModelUnavailable,
    Sam3Backend, StubBackend, _cross_view_consistent)


def _cand(view: str, cx: float, cy: float, w: float = 0.08, h: float = 0.08,
          img: tuple[int, int] = (64, 64)) -> MaskCandidate:
    H, W = img
    x0, y0 = int((cx - w / 2) * W), int((cy - h / 2) * H)
    x1, y1 = int((cx + w / 2) * W), int((cy + h / 2) * H)
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return MaskCandidate(mask=m, bbox=(x0, y0, x1, y1), score=1.0, view=view)


def _frame(seed: int, blobs: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    """Dark 128x128 frame with bright rectangles (x0, y0, x1, y1, value)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(20, 50, (128, 128, 3), dtype=np.uint8)
    for x0, y0, x1, y1, v in blobs:
        img[y0:y1, x0:x1] = v
    return img


class RecordingBackend(StubBackend):
    def __init__(self, per_view: dict[str, list[MaskCandidate]]) -> None:
        super().__init__()
        self.per_view = per_view


class TestCrossViewRejection(unittest.TestCase):
    def test_consistent_part_accepted_reflection_rejected(self):
        left = [_cand("left", 0.50, 0.40), _cand("left", 0.20, 0.85)]  # part + reflection
        right = [_cand("right", 0.62, 0.42)]  # same part, different cx (parallax)
        seg = FindCheckSegmenter(RecordingBackend({"left": left, "right": right}))
        # RecordingBackend.segment ignores the image; feed it via monkey-shaped dict
        seg.backend.segment = lambda img, view, prompts: {"left": left, "right": right}[view]
        res = seg.find({"left": np.zeros((64, 64, 3), np.uint8),
                        "right": np.zeros((64, 64, 3), np.uint8)})
        self.assertEqual(len(res.accepted), 2)  # left+right instances of the part
        self.assertEqual(len(res.rejected), 1)
        self.assertIs(res.rejected[0][0], left[1])
        self.assertIn("other side view", res.rejected[0][1])

    def test_vertical_mismatch_rejected(self):
        a = _cand("left", 0.5, 0.30)
        b = _cand("right", 0.5, 0.80)
        self.assertFalse(_cross_view_consistent(a, b))

    def test_size_mismatch_rejected(self):
        a = _cand("left", 0.5, 0.5, h=0.05)
        b = _cand("right", 0.5, 0.5, h=0.20)
        self.assertFalse(_cross_view_consistent(a, b))


class TestFindCheckOnly(unittest.TestCase):
    def test_backend_called_only_from_find_and_check(self):
        per_view = {"left": [], "right": []}
        backend = RecordingBackend(per_view)
        backend.segment = lambda img, view, prompts: per_view[view]
        seg = FindCheckSegmenter(backend)
        frames = {"left": np.zeros((8, 8, 3), np.uint8),
                  "right": np.zeros((8, 8, 3), np.uint8)}
        seg.find(frames)
        seg.check(frames)
        stages = {s for s, _ in seg.calls}
        self.assertEqual(stages, {"find", "check"})
        self.assertEqual(len(seg.calls), 4)  # two stages x two side views


class TestStubBackendOnSyntheticFrames(unittest.TestCase):
    def test_stub_finds_bolt_and_reflection_blobs(self):
        left = _frame(1, [(60, 40, 76, 56, 220), (10, 100, 26, 116, 230)])
        cands = StubBackend().segment(left, "left", ("part",))
        self.assertEqual(len(cands), 2)

    def test_reflective_failure_frame(self):
        """Reflection glints in the left view only and must be rejected."""
        left = _frame(2, [(60, 40, 76, 56, 220), (10, 100, 26, 116, 230)])
        right = _frame(3, [(74, 42, 90, 58, 220)])
        seg = FindCheckSegmenter(StubBackend())
        res = seg.find({"left": left, "right": right})
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(len(res.rejected), 1)
        self.assertEqual(res.rejected[0][0].view, "left")


class TestSam3Offline(unittest.TestCase):
    def test_missing_weights_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(OfflineModelUnavailable):
                Sam3Backend(weights_dir=d).load()

    def test_load_sets_offline_flags_before_import(self):
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "sam3").mkdir()
            try:
                Sam3Backend(weights_dir=d).load()
            except OfflineModelUnavailable:
                pass  # no torch/transformers on this box — fine, flags already set
            except Exception:
                pass  # weights incomplete — still must not fetch
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
