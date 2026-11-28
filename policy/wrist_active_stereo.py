"""Two-stage offline wrist-camera active-stereo pose refinement prototype.

Stage 1: Conservative coarse 3D target from side cameras (left/right live+goal RGB,
         nominal cell geometry, locally packaged SAM2) — no symmetric silhouette gate.
Stage 2: Active-stereo refinement from two safe wrist-camera inspection poses:
         - Camera geometry from UR12e joint proprioception (FK) + fixed camera-in-hand mount
         - Offline RGB segmentation from locally packaged Grounding DINO Tiny + SAM 2.1 Tiny
         - Explicit occlusion detection (fixture, gripper, image border)
         - Two-view plane-intersection 3D axis + visibility-aware asymmetric projection fitting
         - Propagated 3D centre covariance, depth std, axis std, grasp point, and abstention

Runtime constraints:
- No simulator ground truth at runtime (ground truth is evaluation-only).
- No table texture references.
- No internet or CAD mesh lookup at inference (local_files_only=True).
- Does not modify controller behaviour.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

from policy.wrist_kinematics import (
    IMAGE_SIZE,
    TABLE_Z,
    Camera,
    gripper_occluder_mask,
    nominal_side_cameras,
    triangulate_rays,
)

SIDES = ("left", "right")
WRIST_VIEWS = ("pose1", "pose2")

# Simple parametric fastener dimensions (m) — no CAD meshes loaded at inference.
# Bolts: M30x100 (length 0.1187 m, shank R 0.015 m, head R 0.025 m, head H 0.0187 m).
# Washers: M33 (outer R 0.030 m, inner bore R 0.017 m, thickness 0.005 m).
BOLT_PARAMS = dict(total_len=0.1187, shank_r=0.015, head_r=0.025, head_h=0.0187)
WASHER_PARAMS = dict(outer_r=0.030, inner_r=0.017, thickness=0.005)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / union if union else 0.0


def parse_target_kind(instruction: str) -> str:
    words = instruction.lower()
    if re.search(r"\b(?:bolts?|screws?)\b", words):
        return "bolt"
    if re.search(r"\bwashers?\b", words):
        return "washer"
    raise ValueError(f"unsupported instruction target kind: {instruction!r}")


# ---------------------------------------------------------------------------
# Local offline models (SAM 2.1 Hiera Tiny + Grounding DINO Tiny)
# ---------------------------------------------------------------------------


class LocalVisionModels:
    """Loads locally packaged SAM 2.1 Tiny and Grounding DINO Tiny with local_files_only=True."""

    def __init__(self, weights_dir: Path, *, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.weights_dir = Path(weights_dir).resolve()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

        sam_path = self.weights_dir / "sam2.1-hiera-tiny"
        dino_path = self.weights_dir / "grounding-dino-tiny"
        if not sam_path.is_dir():
            raise FileNotFoundError(f"Missing local SAM2 weights at {sam_path}")
        if not dino_path.is_dir():
            raise FileNotFoundError(f"Missing local Grounding DINO weights at {dino_path}")

        self.sam_processor = Sam2Processor.from_pretrained(sam_path, local_files_only=True)
        self.sam_model = Sam2Model.from_pretrained(
            sam_path, local_files_only=True, use_safetensors=True, dtype=self.dtype
        ).to(self.device).eval()

        self.dino_processor = AutoProcessor.from_pretrained(dino_path, local_files_only=True)
        self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            dino_path, local_files_only=True, use_safetensors=True, dtype=self.dtype
        ).to(self.device).eval()

    @torch.inference_mode()
    def sam2_predict_boxes(
        self, images: list[Image.Image], boxes_per_image: list[list[list[float]]]
    ) -> list[list[tuple[tuple[float, float, float, float], float, np.ndarray]]]:
        """Run SAM2 with multiple box prompts per image; returns list of (box, iou_score, bool_mask)."""
        results: list[list[tuple[tuple[float, float, float, float], float, np.ndarray]]] = [[] for _ in images]
        active = [i for i, b in enumerate(boxes_per_image) if b]
        if not active:
            return results
        max_boxes = max(len(boxes_per_image[i]) for i in active)
        padded = [boxes_per_image[i] + [boxes_per_image[i][0]] * (max_boxes - len(boxes_per_image[i])) for i in active]
        inputs = self.sam_processor(
            images=[images[i] for i in active],
            input_boxes=padded,
            return_tensors="pt",
        ).to(device=self.device, dtype=self.dtype)
        orig_sizes = inputs.pop("original_sizes").cpu()
        outputs = self.sam_model(**inputs, multimask_output=True)
        for row, idx in enumerate(active):
            n = len(boxes_per_image[idx])
            logits = outputs.pred_masks[row, :n]
            masks = (
                torch.nn.functional.interpolate(
                    logits, size=tuple(orig_sizes[row].tolist()), mode="bilinear", align_corners=False
                )
                .gt(0)
                .cpu()
                .numpy()
            )
            scores = outputs.iou_scores[row, :n].float().cpu().tolist()
            out_list = []
            for box, m_set, s_set in zip(boxes_per_image[idx], masks, scores):
                for sc, mk in zip(s_set, m_set):
                    out_list.append((tuple(float(v) for v in box), float(sc), mk.astype(bool)))
            results[idx] = out_list
        return results

    @torch.inference_mode()
    def dino_detect(
        self, images: list[Image.Image], prompt: str, *, threshold: float = 0.22
    ) -> list[list[tuple[list[float], float]]]:
        """Run Grounding DINO Tiny locally; returns list of (box_xyxy, score) per image."""
        if not images:
            return []
        sizes = [(img.height, img.width) for img in images]
        text_prompt = prompt if prompt.endswith(".") else f"{prompt}."
        inputs = self.dino_processor(
            images=images, text=[text_prompt] * len(images), return_tensors="pt"
        ).to(device=self.device, dtype=self.dtype)
        outputs = self.dino_model(**inputs)
        parsed = self.dino_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, target_sizes=sizes
        )
        out: list[list[tuple[list[float], float]]] = [[] for _ in images]
        for i, det in enumerate(parsed):
            h, w = sizes[i]
            boxes = det["boxes"].float().cpu()
            if len(boxes) == 0:
                continue
            boxes[:, 0::2].clamp_(0, w)
            boxes[:, 1::2].clamp_(0, h)
            valid = (boxes[:, 0] < boxes[:, 2] - 2) & (boxes[:, 1] < boxes[:, 3] - 2)
            boxes = boxes[valid]
            scores = det["scores"].float().cpu()[valid]
            if len(boxes):
                keep = nms(boxes, scores, 0.5)
                out[i] = [(b, float(s)) for b, s in zip(boxes[keep].tolist(), scores[keep].tolist())]
        return out


# ---------------------------------------------------------------------------
# Stage 1: Conservative side-camera coarse target (no symmetric silhouette gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoarseTarget:
    status: str  # "ok" or "abstain_coarse_missing"
    xyz_base: np.ndarray | None = None
    search_radius_m: float = 0.11
    ray_gap_m: float | None = None
    score: float | None = None
    left_mask: np.ndarray | None = None
    right_mask: np.ndarray | None = None


def _side_change_boxes(live_img: Image.Image, goal_img: Image.Image, cam: Camera):
    rgb = np.asarray(live_img)
    goal_rgb = np.asarray(goal_img)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    luma_delta = (
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
        - cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    )
    mag = cv2.absdiff(rgb, goal_rgb).max(axis=2)
    neutral = hsv[..., 1] < 110
    metal = (luma_delta > 16) & neutral & (hsv[..., 2] > 95)

    # Conservative workspace ROI projected via nominal side camera
    ws = np.array(list(product((0.48, 0.96), (-0.45, -0.07), (TABLE_Z, TABLE_Z + 0.16))))
    hull = cv2.convexHull(np.rint(cam.project(ws)).astype(np.int32))
    roi = np.zeros(luma_delta.shape, np.uint8)
    cv2.fillConvexPoly(roi, hull, 1)
    roi = cv2.dilate(roi, np.ones((27, 27), np.uint8))

    options = []
    for sig, k, min_a in ((metal, 3, 9), (mag > 20, 5, 14), (mag > 10, 3, 18)):
        closed = cv2.morphologyEx(np.uint8(sig) & roi, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        for i in range(1, n_cc):
            x, y, w, h, area = stats[i]
            if area < min_a or max(w, h) > 155:
                continue
            comp = labels[y : y + h, x : x + w] == i
            strong = mag[y : y + h, x : x + w][comp].clip(0, 80)
            signed = luma_delta[y : y + h, x : x + w][comp]
            rank = float(np.sqrt(area) * (strong.mean() + 12.0 * (signed > 8).mean()))
            options.append((rank, x, y, w, h))

    boxes: list[list[float]] = []
    for _, x, y, w, h in sorted(options, reverse=True):
        for pad in (3, 9):
            b = [
                float(max(0, x - pad)),
                float(max(0, y - pad)),
                float(min(live_img.width, x + w + pad)),
                float(min(live_img.height, y + h + pad)),
            ]
            if not any(max(abs(a - c) for a, c in zip(b, old)) <= 2.0 for old in boxes):
                boxes.append(b)
            if len(boxes) >= 16:
                return mag, luma_delta, neutral, boxes
    return mag, luma_delta, neutral, boxes


def stage1_coarse_target(
    models: LocalVisionModels,
    side_live: dict[str, Image.Image],
    side_goal: dict[str, Image.Image],
) -> CoarseTarget:
    """Conservative Stage-1 coarse 3D target from side cameras (no symmetric silhouette gate)."""
    cams = nominal_side_cameras(side_live["left"].size)
    changes = {s: _side_change_boxes(side_live[s], side_goal[s], cams[s]) for s in SIDES}
    raw_masks = models.sam2_predict_boxes(
        [side_live["left"], side_live["right"]],
        [changes["left"][3], changes["right"][3]],
    )

    ranked: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    for idx, side in enumerate(SIDES):
        mag, luma_delta, neutral, _ = changes[side]
        feats = []
        for _, score, mk in raw_masks[idx]:
            ys, xs = np.nonzero(mk)
            if not (12 <= len(xs) <= 4500) or max(int(np.ptp(xs)), int(np.ptp(ys))) > 145:
                continue
            m_vals = mag[ys, xs]
            s_vals = luma_delta[ys, xs]
            active = float((m_vals >= 12).mean())
            if active < 0.30:
                continue
            val = (
                1.7 * active
                + 0.8 * float((m_vals >= 25).mean())
                + 0.36 * float((s_vals > 8).mean())
                + 0.18 * float(neutral[ys, xs].mean())
                + 0.65 * float(np.clip(score, 0.0, 1.0))
                + 0.45 * min(1.0, float(((m_vals >= 25) & (s_vals > 8)).sum()) / 500.0)
            )
            feats.append((val, np.array([xs.mean() + 0.5, ys.mean() + 0.5], dtype=float), mk))
        unique: list[tuple[float, np.ndarray, np.ndarray]] = []
        for item in sorted(feats, key=lambda r: r[0], reverse=True):
            if all(mask_iou(item[2], old[2]) < 0.85 for old in unique):
                unique.append(item)
            if len(unique) >= 8:
                break
        ranked[side] = unique

    best = None
    for (ls, luv, lmk), (rs, ruv, rmk) in product(ranked["left"], ranked["right"]):
        pts, gaps, angles = triangulate_rays(cams["left"], cams["right"], luv[None], ruv[None])
        xyz, gap, ang = pts[0], float(gaps[0]), float(angles[0])
        if cams["left"].depth(xyz) <= 0 or cams["right"].depth(xyz) <= 0:
            continue
        if gap > 0.115 or ang < 8.0:
            continue
        if not (0.48 <= xyz[0] <= 0.97 and -0.46 <= xyz[1] <= -0.06 and TABLE_Z - 0.05 <= xyz[2] <= TABLE_Z + 0.18):
            continue
        pair_score = ls + rs - 8.0 * gap
        if pair_score >= 2.2 and (best is None or pair_score > best[0]):
            best = (pair_score, xyz, gap, lmk, rmk)

    if best is None:
        return CoarseTarget(status="abstain_coarse_missing")

    pair_score, xyz, gap, lmk, rmk = best
    # Clamp Z conservatively into physical resting range for aiming the wrist camera
    xyz_clamped = np.array([xyz[0], xyz[1], float(np.clip(xyz[2], TABLE_Z, TABLE_Z + 0.12))], dtype=float)
    return CoarseTarget(
        status="ok",
        xyz_base=xyz_clamped,
        search_radius_m=0.11,
        ray_gap_m=gap,
        score=float(pair_score),
        left_mask=lmk,
        right_mask=rmk,
    )


# ---------------------------------------------------------------------------
# Stage 2A: Explicit Occlusion Detection (no simulator truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OcclusionReport:
    occluder_map: np.ndarray  # H x W bool (fixture | gripper | border)
    fixture_map: np.ndarray  # H x W bool
    gripper_map: np.ndarray  # H x W bool
    border_map: np.ndarray  # H x W bool
    occluded_boundary_frac: float
    fixture_touch_frac: float
    gripper_touch_frac: float
    border_touch_frac: float
    occluders: tuple[str, ...]
    is_occluded: bool
    heavily_occluded: bool


def build_occluder_maps(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute observable occluder maps from RGB + known static gripper footprint."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Cyan-blue printed fixture (FIXTURE_RGBA ~ (0.27, 0.79, 0.95) -> OpenCV H in [85, 115])
    fixture_raw = (hsv[..., 0] >= 82) & (hsv[..., 0] <= 118) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 65)
    fixture_map = cv2.morphologyEx(fixture_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)

    gripper_map = gripper_occluder_mask((w, h))

    border_map = np.zeros((h, w), dtype=bool)
    border_map[:3, :] = True
    border_map[-3:, :] = True
    border_map[:, :3] = True
    border_map[:, -3:] = True

    occluder_map = fixture_map | gripper_map | border_map
    return occluder_map, fixture_map, gripper_map, border_map


def detect_occlusion(rgb: np.ndarray, mask: np.ndarray) -> OcclusionReport:
    """Explicitly measure mask boundary occlusion against fixture, gripper, and image border."""
    occluder_map, fixture_map, gripper_map, border_map = build_occluder_maps(rgb)
    m_u8 = mask.astype(np.uint8)
    eroded = cv2.erode(m_u8, np.ones((3, 3), np.uint8))
    boundary = (m_u8 - eroded) > 0
    n_b = int(np.count_nonzero(boundary))
    if n_b == 0:
        return OcclusionReport(
            occluder_map, fixture_map, gripper_map, border_map,
            1.0, 0.0, 0.0, 0.0, ("empty",), True, True,
        )

    k5 = np.ones((5, 5), np.uint8)
    fix_near = cv2.dilate(fixture_map.astype(np.uint8), k5) > 0
    grip_near = cv2.dilate(gripper_map.astype(np.uint8), k5) > 0
    bord_near = cv2.dilate(border_map.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    fix_frac = float(np.count_nonzero(boundary & fix_near)) / n_b
    grip_frac = float(np.count_nonzero(boundary & grip_near)) / n_b
    bord_frac = float(np.count_nonzero(boundary & bord_near)) / n_b
    occ_frac = float(np.count_nonzero(boundary & (fix_near | grip_near | bord_near))) / n_b

    occs = []
    if fix_frac >= 0.05:
        occs.append("fixture")
    if grip_frac >= 0.05:
        occs.append("gripper")
    if bord_frac >= 0.03:
        occs.append("border")

    return OcclusionReport(
        occluder_map=occluder_map,
        fixture_map=fixture_map,
        gripper_map=gripper_map,
        border_map=border_map,
        occluded_boundary_frac=occ_frac,
        fixture_touch_frac=fix_frac,
        gripper_touch_frac=grip_frac,
        border_touch_frac=bord_frac,
        occluders=tuple(occs),
        is_occluded=bool(occ_frac >= 0.06 or len(occs) > 0),
        heavily_occluded=bool(occ_frac >= 0.58 or bord_frac >= 0.25),
    )


# ---------------------------------------------------------------------------
# Stage 2B: Offline Wrist RGB Segmentation (Grounding DINO + SAM2 + ROI cues)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WristCandidate:
    mask: np.ndarray
    box_xyxy: tuple[float, float, float, float]
    score: float
    source: str  # "dino+sam2" or "roi+sam2"
    centroid_uv: np.ndarray
    area_px: int
    major_px: float
    minor_px: float


def _projected_coarse_roi(cam: Camera, coarse_xyz: np.ndarray, radius_m: float = 0.11) -> tuple[int, int, int, int]:
    """Project a 3D cube of side 2*radius_m around coarse_xyz into the wrist image."""
    offs = np.array(list(product((-radius_m, radius_m), repeat=3)), dtype=float)
    pts = coarse_xyz[None, :] + offs
    uv = cam.project(pts)
    w, h = cam.image_size
    x0 = int(np.clip(np.floor(uv[:, 0].min()), 0, w - 1))
    y0 = int(np.clip(np.floor(uv[:, 1].min()), 0, h - 1))
    x1 = int(np.clip(np.ceil(uv[:, 0].max()), x0 + 1, w))
    y1 = int(np.clip(np.ceil(uv[:, 1].max()), y0 + 1, h))
    return x0, y0, x1, y1


def _roi_foreground_boxes(
    rgb: np.ndarray, roi_xyxy: tuple[int, int, int, int], occluder_map: np.ndarray
) -> list[list[float]]:
    """Generate supplementary bright-neutral PLA object boxes inside the projected coarse ROI."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = roi_xyxy
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Grey PLA fasteners are bright (V) and low-saturation (S < 65) compared to darker wood grain & blue fixture
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    valid = roi_mask & (~occluder_map)
    if not valid.any():
        return []

    v_vals = hsv[..., 2][valid]
    s_vals = hsv[..., 1][valid]
    v_med = float(np.median(v_vals))
    boxes: list[list[float]] = []
    for v_thresh in (max(125.0, v_med + 32.0), max(105.0, v_med + 18.0)):
        fg = valid & (hsv[..., 1] < 65) & (hsv[..., 2] >= v_thresh)
        closed = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        for i in range(1, n_cc):
            bx, by, bw, bh, area = stats[i]
            if area < 120 or max(bw, bh) > 280 or min(bw, bh) < 10:
                continue
            for pad in (6, 16):
                b = [
                    float(max(0, bx - pad)),
                    float(max(0, by - pad)),
                    float(min(w, bx + bw + pad)),
                    float(min(h, by + bh + pad)),
                ]
                if not any(max(abs(a - c) for a, c in zip(b, old)) <= 5.0 for old in boxes):
                    boxes.append(b)
    return boxes[:12]


def _mask_pca_extents(mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs.astype(float) + 0.5, ys.astype(float) + 0.5))
    mean = pts.mean(axis=0)
    if len(pts) < 4:
        return mean, 1.0, 1.0
    centered = pts - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vh.T
    major = float(np.percentile(proj[:, 0], 99) - np.percentile(proj[:, 0], 1))
    minor = float(np.percentile(proj[:, 1], 99) - np.percentile(proj[:, 1], 1))
    return mean, max(major, 1.0), max(minor, 1.0)


def segment_wrist_views(
    models: LocalVisionModels,
    wrist_images: dict[str, Image.Image],
    wrist_cams: dict[str, Camera],
    coarse_xyz: np.ndarray,
    kind: str,
) -> dict[str, list[WristCandidate]]:
    """Segment candidate fastener masks in both wrist views using local Grounding DINO + SAM2."""
    prompt = "bolt . screw . metal cylinder . fastener" if kind == "bolt" else "washer . metal ring . disc"
    imgs = [wrist_images[v] for v in WRIST_VIEWS]
    dino_res = models.dino_detect(imgs, prompt, threshold=0.18)

    all_boxes: list[list[list[float]]] = []
    all_sources: list[list[tuple[str, float]]] = []
    occluders_by_view: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for idx, view in enumerate(WRIST_VIEWS):
        rgb = np.asarray(imgs[idx])
        occ_map, fix_map, grip_map, _ = build_occluder_maps(rgb)
        occluders_by_view[view] = (fix_map, grip_map)
        roi = _projected_coarse_roi(wrist_cams[view], coarse_xyz, radius_m=0.12)
        rx0, ry0, rx1, ry1 = roi

        boxes: list[list[float]] = []
        meta: list[tuple[str, float]] = []
        for b, sc in dino_res[idx]:
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            bw, bh = b[2] - b[0], b[3] - b[1]
            if max(bw, bh) > 300 or min(bw, bh) < 10:
                continue
            # Reject detections centered inside the gripper footprint or completely outside coarse ROI
            if grip_map[int(np.clip(cy, 0, rgb.shape[0] - 1)), int(np.clip(cx, 0, rgb.shape[1] - 1))]:
                continue
            if b[2] < rx0 or b[0] > rx1 or b[3] < ry0 or b[1] > ry1:
                continue
            boxes.append(b)
            meta.append(("dino+sam2", sc))

        for b in _roi_foreground_boxes(rgb, roi, occ_map):
            if not any(max(abs(a - c) for a, c in zip(b, old)) <= 6.0 for old in boxes):
                boxes.append(b)
                meta.append(("roi+sam2", 0.35))

        all_boxes.append(boxes[:16])
        all_sources.append(meta[:16])

    sam_out = models.sam2_predict_boxes(imgs, all_boxes)

    candidates: dict[str, list[WristCandidate]] = {}
    for idx, view in enumerate(WRIST_VIEWS):
        rgb = np.asarray(imgs[idx])
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        fix_map, grip_map = occluders_by_view[view]
        scored: list[WristCandidate] = []
        # Each box produces 3 multimask outputs
        for j, (box, sam_iou, raw_mask) in enumerate(sam_out[idx]):
            src, det_sc = all_sources[idx][j // 3]
            # Strip known gripper pixels and cyan-blue fixture bleed
            mk = raw_mask & (~grip_map) & (~fix_map)
            area = int(np.count_nonzero(mk))
            if not (220 <= area <= 28000):
                continue
            # Strip dark cast-shadow lobes attached to bright neutral-grey fasteners
            ys0, xs0 = np.nonzero(mk)
            v_p75 = float(np.percentile(hsv[ys0, xs0, 2], 75))
            if v_p75 >= 115.0:
                shadow_thr = min(74.0, 0.48 * v_p75)
                non_shadow = mk & (hsv[..., 2] >= shadow_thr)
                ns_area = int(np.count_nonzero(non_shadow))
                if ns_area >= max(220, int(0.45 * area)):
                    mk = non_shadow
                    area = ns_area
            # Keep largest connected component if SAM leaked tiny specks
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8))
            if n_cc > 2:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                if stats[largest, cv2.CC_STAT_AREA] >= 0.65 * area:
                    mk = labels == largest
                    area = int(stats[largest, cv2.CC_STAT_AREA])

            # Check neutral-grey PLA appearance (reject shadows / dark table patches)
            ys, xs = np.nonzero(mk)
            mean_v = float(hsv[ys, xs, 2].mean())
            mean_s = float(hsv[ys, xs, 1].mean())
            if mean_v < 90.0 or mean_s > 95.0:
                continue
            centroid, major, minor = _mask_pca_extents(mk)
            if max(major, minor) > 290.0:
                continue

            # Washer should have a hollow interior or near-circular aspect ratio
            aspect = major / max(minor, 1.0)
            if kind == "washer" and aspect > 2.2:
                continue

            bright_bonus = np.clip((mean_v - 100.0) / 100.0, 0.0, 1.0)
            neutral_bonus = np.clip((80.0 - mean_s) / 80.0, 0.0, 1.0)
            src_bonus = 0.25 if src == "dino+sam2" else 0.0
            total_sc = float(0.8 * sam_iou + 0.5 * det_sc + 0.45 * bright_bonus + 0.35 * neutral_bonus + src_bonus)
            scored.append(
                WristCandidate(
                    mask=mk,
                    box_xyxy=box,
                    score=total_sc,
                    source=src,
                    centroid_uv=centroid,
                    area_px=area,
                    major_px=major,
                    minor_px=minor,
                )
            )

        unique: list[WristCandidate] = []
        for cand in sorted(scored, key=lambda c: c.score, reverse=True):
            if all(mask_iou(cand.mask, old.mask) < 0.82 for old in unique):
                unique.append(cand)
            if len(unique) >= 8:
                break
        candidates[view] = unique

    return candidates


# ---------------------------------------------------------------------------
# Stage 2C: Epipolar Geometry + Occlusion-Aware Active-Stereo Fitting
# ---------------------------------------------------------------------------


def _epipolar_overlap(cam_a: Camera, mask_a: np.ndarray, cam_b: Camera, mask_b: np.ndarray) -> float:
    """Fraction of sampled pixels in mask_a whose epipolar ray in cam_b intersects mask_b."""
    ys, xs = np.nonzero(mask_a)
    if len(xs) == 0:
        return 0.0
    step = max(1, len(xs) // 40)
    uv_a = np.column_stack((xs[::step] + 0.5, ys[::step] + 0.5))
    rays = cam_a.rays(uv_a)
    # Sample depths along each ray in [0.18, 0.72] m and check projection onto mask_b
    depths = np.linspace(0.20, 0.68, 25)
    h, w = mask_b.shape
    dilated_b = cv2.dilate(mask_b.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    hits = 0
    for ray in rays:
        pts = cam_a.center[None, :] + depths[:, None] * ray[None, :]
        uv_b = cam_b.project(pts)
        u_i = np.rint(uv_b[:, 0] - 0.5).astype(int)
        v_i = np.rint(uv_b[:, 1] - 0.5).astype(int)
        in_b = (u_i >= 0) & (u_i < w) & (v_i >= 0) & (v_i < h)
        if np.any(in_b) and np.any(dilated_b[v_i[in_b], u_i[in_b]]):
            hits += 1
    return float(hits) / len(rays)


def _extract_2d_medial_axis(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Distance-transform-weighted 2D principal axis of a bolt mask.

    Returns (center_uv, dir_uv, end_neg_uv, end_pos_uv, width_neg_px, width_pos_px).
    """
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs.astype(float) + 0.5, ys.astype(float) + 0.5))
    w = np.maximum(dt[ys, xs], 0.5) ** 1.5
    w /= w.sum()
    mean = (pts * w[:, None]).sum(axis=0)
    centered = pts - mean
    cov = (centered * w[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    d = eigvecs[:, 1]
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]], dtype=float)

    t = centered @ d
    s = centered @ perp
    t_lo, t_hi = float(np.percentile(t, 1.5)), float(np.percentile(t, 98.5))
    end_neg = mean + t_lo * d
    end_pos = mean + t_hi * d

    # Measure perpendicular width near each end (12%-30% from each end) to identify hex head vs shank tip
    span = max(t_hi - t_lo, 1.0)
    neg_band = (t >= t_lo + 0.05 * span) & (t <= t_lo + 0.28 * span)
    pos_band = (t >= t_hi - 0.28 * span) & (t <= t_hi - 0.05 * span)
    w_neg = float(np.percentile(s[neg_band], 95) - np.percentile(s[neg_band], 5)) if np.count_nonzero(neg_band) >= 5 else 0.0
    w_pos = float(np.percentile(s[pos_band], 95) - np.percentile(s[pos_band], 5)) if np.count_nonzero(pos_band) >= 5 else 0.0
    return mean, d, end_neg, end_pos, w_neg, w_pos


def _plane_from_2d_line(cam: Camera, p_uv: np.ndarray, d_uv: np.ndarray) -> np.ndarray:
    """Unit normal of the 3D back-projected plane passing through cam.center and the 2D line."""
    r1 = cam.rays((p_uv - 20.0 * d_uv)[None])[0]
    r2 = cam.rays((p_uv + 20.0 * d_uv)[None])[0]
    n = np.cross(r1, r2)
    norm = float(np.linalg.norm(n))
    return n / max(norm, 1e-12)


def _intersect_two_planes(
    c1: np.ndarray, n1: np.ndarray, c2: np.ndarray, n2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Intersect plane (c1, n1) and plane (c2, n2) -> (point_on_line, unit_dir, plane_angle_deg)."""
    d = np.cross(n1, n2)
    sin_ang = float(np.linalg.norm(d))
    angle_deg = float(np.rad2deg(np.arcsin(np.clip(sin_ang, 0.0, 1.0))))
    if sin_ang < 1e-6:
        return 0.5 * (c1 + c2), np.array([0.0, 0.0, 1.0]), 0.0
    d /= sin_ang
    # Solve n1·x = n1·c1, n2·x = n2·c2, d·x = d·(0.5*(c1+c2))
    a_mat = np.vstack((n1, n2, d))
    rhs = np.array([np.dot(n1, c1), np.dot(n2, c2), np.dot(d, 0.5 * (c1 + c2))], dtype=float)
    p0 = np.linalg.solve(a_mat, rhs)
    return p0, d, angle_deg


def _ray_closest_to_line(ray_o: np.ndarray, ray_d: np.ndarray, line_p: np.ndarray, line_d: np.ndarray) -> tuple[float, float]:
    """Find parameter t along line (line_p + t * line_d) closest to ray (ray_o + s * ray_d)."""
    m = np.column_stack((line_d, -ray_d))
    t, s = np.linalg.lstsq(m, ray_o - line_p, rcond=None)[0]
    return float(t), float(s)


# Precomputed circle points for fast parametric cylinder/disc rendering (NO CAD meshes!)
_CIRCLE24 = np.column_stack((np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)),
                             np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))))


def _bolt_sample_points(center: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 3D surface vertices of parametric shank and head cylinders (axis points tip -> head)."""
    a = axis / max(float(np.linalg.norm(axis)), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    radial = _CIRCLE24 @ np.vstack((u, v))

    half = BOLT_PARAMS["total_len"] / 2.0
    neck = half - BOLT_PARAMS["head_h"]
    sr = BOLT_PARAMS["shank_r"]
    hr = BOLT_PARAMS["head_r"]

    shank = np.vstack((
        center + (-half) * a + sr * radial,
        center + neck * a + sr * radial,
    ))
    head = np.vstack((
        center + neck * a + hr * radial,
        center + half * a + hr * radial,
    ))
    return shank, head


def _washer_sample_points(center: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 3D outer and inner ring vertices of a parametric washer disc."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.95 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    radial = _CIRCLE24 @ np.vstack((u, v))
    hz = WASHER_PARAMS["thickness"] / 2.0
    outer = np.vstack((center - hz * n + WASHER_PARAMS["outer_r"] * radial,
                       center + hz * n + WASHER_PARAMS["outer_r"] * radial))
    inner = np.vstack((center - hz * n + WASHER_PARAMS["inner_r"] * radial,
                       center + hz * n + WASHER_PARAMS["inner_r"] * radial))
    return outer, inner


def _render_bolt_mask_roi(cam: Camera, center: np.ndarray, axis: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = roi
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shank, head = _bolt_sample_points(center, axis)
    for pts in (shank, head):
        if np.any(cam.depth(pts) <= 0.05):
            return out
        uv = cam.project(pts) - np.array([x0, y0], dtype=float)
        hull = cv2.convexHull(np.rint(uv - 0.5).astype(np.int32))
        cv2.fillConvexPoly(out, hull, 1)
    return out > 0


def _render_washer_mask_roi(cam: Camera, center: np.ndarray, normal: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = roi
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    outer, inner = _washer_sample_points(center, normal)
    if np.any(cam.depth(outer) <= 0.05):
        return out > 0
    uv_o = cam.project(outer) - np.array([x0, y0], dtype=float)
    uv_i = cam.project(inner) - np.array([x0, y0], dtype=float)
    cv2.fillConvexPoly(out, cv2.convexHull(np.rint(uv_o - 0.5).astype(np.int32)), 1)
    cv2.fillConvexPoly(out, cv2.convexHull(np.rint(uv_i - 0.5).astype(np.int32)), 0)
    return out > 0


def visibility_aware_iou(pred_mask: np.ndarray, obs_mask: np.ndarray, occluder_map: np.ndarray) -> float:
    """Asymmetric visibility-aware IoU: predicted pixels inside occluder_map incur ZERO penalty!

    Only evaluates over visible (unoccluded) pixels: visible = ~occluder_map.
    This replaces the invalid symmetric full-outline silhouette gate.
    """
    vis = ~occluder_map
    p_vis = pred_mask & vis
    o_vis = obs_mask & vis
    union = int(np.count_nonzero(p_vis | o_vis))
    return float(np.count_nonzero(p_vis & o_vis)) / union if union else 0.0


def _crop_roi_for_mask(mask: np.ndarray, pad: int = 45) -> tuple[int, int, int, int]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, w, h
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad + 1),
        min(h, int(ys.max()) + pad + 1),
    )


# Precomputed 36 support directions for occlusion-aware asymmetric silhouette fitting
_SUP_ANGLES = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
_SUP_DIRS = np.stack((np.cos(_SUP_ANGLES), np.sin(_SUP_ANGLES)), axis=0)  # 2 x 36


def _occluded_directional_targets(
    mask: np.ndarray, occluder_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 36 directional supports of `mask` and which directions touch `occluder_map`.

    For unoccluded directions, the observed extreme point is a true free silhouette tangent
    (two-sided equality). For occluded directions, the true object may extend behind the
    occluder (one-sided inequality: zero penalty for extending into the occluder!).
    """
    ys, xs = np.nonzero(mask)
    pts = np.column_stack((xs.astype(float) + 0.5, ys.astype(float) + 0.5))
    proj = pts @ _SUP_DIRS  # N x 36
    idx = np.argmax(proj, axis=0)  # 36
    # +0.5 px accounts for the continuous pixel boundary beyond pixel center (x+0.5, y+0.5)
    sup_vals = proj[idx, np.arange(len(_SUP_ANGLES))] + 0.5
    ext_pts = pts[idx]  # 36 x 2
    occ_dil = cv2.dilate(occluder_map.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    h, w = mask.shape
    ui = np.clip(np.rint(ext_pts[:, 0] - 0.5).astype(int), 0, w - 1)
    vi = np.clip(np.rint(ext_pts[:, 1] - 0.5).astype(int), 0, h - 1)
    is_occ_dir = occ_dil[vi, ui]
    return sup_vals, is_occ_dir


def _asymmetric_support_residual(
    pred_uv: np.ndarray,
    target_sup: np.ndarray,
    is_occ_dir: np.ndarray,
    *,
    mid_weight: float = 2.0,
    width_weight: float = 0.35,
) -> np.ndarray:
    """Occlusion-aware support residual decoupled into scale-invariant midpoint and width.

    - For opposite direction pairs (k, k+18) that are both unoccluded:
      * midpoint residual 0.5*(diff[k] - diff[k+18]) is invariant to uniform model/mask size
        mismatch or chamfering, letting two-view stereo parallax drive 3D depth.
      * width residual 0.5*(diff[k] + diff[k+18]) is down-weighted so monocular scale cannot
        override stereo disparity.
    - When either direction is occluded, falls back to one-sided asymmetric residuals with
      zero penalty for extending behind the occluder.
    """
    pred_sup = np.max(pred_uv @ _SUP_DIRS, axis=0)
    diff = pred_sup - target_sup
    asym = np.where(is_occ_dir & (diff > 0.0), 0.0, diff)
    half = len(_SUP_ANGLES) // 2
    out = np.empty_like(diff)
    for k in range(half):
        k2 = k + half
        if not is_occ_dir[k] and not is_occ_dir[k2]:
            out[k] = mid_weight * 0.5 * (diff[k] - diff[k2])
            out[k2] = width_weight * 0.5 * (diff[k] + diff[k2])
        else:
            out[k] = asym[k]
            out[k2] = asym[k2]
    return out


def _fit_bolt_active_stereo(
    cams: dict[str, Camera],
    masks: dict[str, np.ndarray],
    occs: dict[str, OcclusionReport],
    coarse_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, dict[str, float]]:
    """Occlusion-aware two-view active-stereo bolt pose fitting.

    Returns (center, signed_axis_tip_to_head, vis_iou, reproj_rmse_px, plane_angle_deg, ray_angle_deg, diag).
    """
    c1, c2 = cams["pose1"], cams["pose2"]
    m1, m2 = masks["pose1"], masks["pose2"]
    o1, o2 = occs["pose1"], occs["pose2"]

    # 1. Extract 2D medial axes & endpoints
    cen1, d1, en1, ep1, wn1, wp1 = _extract_2d_medial_axis(m1)
    cen2, d2, en2, ep2, wn2, wp2 = _extract_2d_medial_axis(m2)

    # 2. Exact 3D axis line via two-view plane intersection (occlusion-invariant!)
    n1 = _plane_from_2d_line(c1, cen1, d1)
    n2 = _plane_from_2d_line(c2, cen2, d2)
    p_line, d_line, plane_ang = _intersect_two_planes(c1.center, n1, c2.center, n2)

    # Triangulate mask centroids for baseline ray angle & fallback center
    tri_pts, tri_gaps, tri_angles = triangulate_rays(c1, c2, cen1[None], cen2[None])
    c_tri = tri_pts[0]
    ray_ang = float(tri_angles[0])

    # Build candidate initializations (center, axis)
    seeds: list[tuple[np.ndarray, np.ndarray]] = []
    if plane_ang >= 6.0:
        ts = []
        for cam, en, ep, occ in ((c1, en1, ep1, o1), (c2, en2, ep2, o2)):
            occ_dil = cv2.dilate(occ.occluder_map.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            for end_uv in (en, ep):
                ui = int(np.clip(round(end_uv[0] - 0.5), 0, m1.shape[1] - 1))
                vi = int(np.clip(round(end_uv[1] - 0.5), 0, m1.shape[0] - 1))
                if not occ_dil[vi, ui]:
                    t_val, s_val = _ray_closest_to_line(cam.center, cam.rays(end_uv[None])[0], p_line, d_line)
                    if s_val > 0.15:
                        ts.append(t_val)
        if len(ts) >= 2:
            t_mid = 0.5 * (min(ts) + max(ts))
            c_line = p_line + t_mid * d_line
        else:
            t_c, _ = _ray_closest_to_line(c1.center, c1.rays(cen1[None])[0], p_line, d_line)
            c_line = p_line + t_c * d_line
        seeds.append((c_line, d_line))
        seeds.append((c_line, -d_line))

    # Fallback seeds (standing vertical + horizontal + leaning) for near-epipolar bolts
    seeds.append((c_tri, np.array([0.0, 0.0, -1.0])))
    for ang_deg in range(0, 180, 30):
        rad = np.deg2rad(ang_deg)
        a_h = np.array([np.cos(rad), np.sin(rad), 0.0])
        seeds.append((np.array([c_tri[0], c_tri[1], TABLE_Z + 0.020]), a_h))
        seeds.append((np.array([c_tri[0], c_tri[1], TABLE_Z + 0.020]), -a_h))
    for lean_dir in ([0.0, -0.5, -0.86], [0.15, -0.5, -0.85], [-0.15, -0.5, -0.85]):
        a_l = np.array(lean_dir, dtype=float)
        a_l /= np.linalg.norm(a_l)
        seeds.append((np.array([c_tri[0], c_tri[1], TABLE_Z + 0.063]), a_l))

    rois = {v: _crop_roi_for_mask(masks[v], pad=40) for v in WRIST_VIEWS}
    obs_crops = {v: masks[v][rois[v][1] : rois[v][3], rois[v][0] : rois[v][2]] for v in WRIST_VIEWS}
    occ_crops = {v: occs[v].occluder_map[rois[v][1] : rois[v][3], rois[v][0] : rois[v][2]] for v in WRIST_VIEWS}
    sup_targets = {v: _occluded_directional_targets(masks[v], occs[v].occluder_map) for v in WRIST_VIEWS}

    def eval_vis_iou(center: np.ndarray, axis: np.ndarray) -> tuple[float, float, float]:
        ious = []
        for v in WRIST_VIEWS:
            pred = _render_bolt_mask_roi(cams[v], center, axis, rois[v])
            ious.append(visibility_aware_iou(pred, obs_crops[v], occ_crops[v]))
        return 0.5 * (ious[0] + ious[1]), ious[0], ious[1]

    ranked_seeds = []
    for c0, a0 in seeds:
        if np.linalg.norm(c0 - coarse_xyz) > 0.25 or c0[2] < TABLE_Z - 0.04 or c0[2] > TABLE_Z + 0.20:
            continue
        mean_iou, _, _ = eval_vis_iou(c0, a0)
        ranked_seeds.append((mean_iou, c0, a0))
    ranked_seeds.sort(key=lambda r: r[0], reverse=True)

    def unpack_pose(x: np.ndarray, a_init: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = x[:3]
        a0 = a_init / np.linalg.norm(a_init)
        ref = np.array([0.0, 0.0, 1.0]) if abs(a0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(a0, ref)
        u /= np.linalg.norm(u)
        v = np.cross(a0, u)
        a = a0 + x[3] * u + x[4] * v
        a /= np.linalg.norm(a)
        return c, a

    def fit_residual(x: np.ndarray, a_init: np.ndarray) -> np.ndarray:
        c, a = unpack_pose(x, a_init)
        shank, head = _bolt_sample_points(c, a)
        pts3d = np.vstack((shank, head))
        res_list = []
        for v in WRIST_VIEWS:
            uv = cams[v].project(pts3d)
            t_sup, is_occ = sup_targets[v]
            res_list.append(_asymmetric_support_residual(uv, t_sup, is_occ))
        return np.concatenate(res_list)

    best_pose = None
    for _, c0, a0 in ranked_seeds[:5]:
        x0 = np.r_[c0, 0.0, 0.0]
        try:
            sol = least_squares(
                fit_residual,
                x0,
                args=(a0,),
                jac="3-point",
                max_nfev=80,
                loss="soft_l1",
                f_scale=2.5,
            )
            c_ref, a_ref = unpack_pose(sol.x, a0)
        except Exception:
            c_ref, a_ref = c0, a0
        v_iou, i1, i2 = eval_vis_iou(c_ref, a_ref)
        sup_cost = float(np.sqrt(np.mean(np.square(fit_residual(np.r_[c_ref, 0.0, 0.0], a_ref)))))
        # Combined objective favors high visibility-aware IoU and low asymmetric support error
        score = v_iou - 0.025 * sup_cost
        if best_pose is None or score > best_pose[0]:
            best_pose = (score, v_iou, i1, i2, c_ref, a_ref, sup_cost)

    assert best_pose is not None
    _, best_vis_iou, iou1, iou2, center, axis, sup_rmse = best_pose

    # 3. Signed head-vs-tip disambiguation (axis convention: tip -> head)
    if abs(axis[2]) > 0.45:
        if axis[2] > 0:
            axis = -axis
            best_vis_iou, iou1, iou2 = eval_vis_iou(center, axis)
    else:
        # Compare both signs via asymmetric support cost + visibility-aware IoU + width vote
        c_pos_res = float(np.sqrt(np.mean(np.square(fit_residual(np.r_[center, 0.0, 0.0], axis)))))
        c_neg_res = float(np.sqrt(np.mean(np.square(fit_residual(np.r_[center, 0.0, 0.0], -axis)))))
        score_pos, _, _ = eval_vis_iou(center, axis)
        score_neg, _, _ = eval_vis_iou(center, -axis)
        half = BOLT_PARAMS["total_len"] / 2.0
        p_head_cand = center + 0.85 * half * axis
        width_vote = 0.0
        for cam, (cen, d_uv, en, ep, wn, wp) in (
            (c1, (cen1, d1, en1, ep1, wn1, wp1)),
            (c2, (cen2, d2, en2, ep2, wn2, wp2)),
        ):
            uv_h = cam.project(p_head_cand)
            if np.linalg.norm(uv_h - ep) < np.linalg.norm(uv_h - en):
                width_vote += wp - wn
            else:
                width_vote += wn - wp
        if (score_neg - 0.025 * c_neg_res) > (score_pos - 0.025 * c_pos_res) + 0.015 or (
            abs((score_neg - score_pos)) <= 0.02 and width_vote < -1.5
        ):
            axis = -axis
            best_vis_iou, iou1, iou2 = eval_vis_iou(center, axis)
            sup_rmse = c_neg_res

    diag = dict(
        vis_iou_pose1=iou1,
        vis_iou_pose2=iou2,
        support_rmse_px=sup_rmse,
        centroid_ray_gap_mm=float(tri_gaps[0] * 1000.0),
    )
    return center, axis, best_vis_iou, sup_rmse, plane_ang, ray_ang, diag


def _fit_washer_active_stereo(
    cams: dict[str, Camera],
    masks: dict[str, np.ndarray],
    occs: dict[str, OcclusionReport],
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, float]]:
    """Occlusion-aware two-view active-stereo washer pose fitting."""
    c1, c2 = cams["pose1"], cams["pose2"]
    m1, m2 = masks["pose1"], masks["pose2"]
    ys1, xs1 = np.nonzero(m1)
    ys2, xs2 = np.nonzero(m2)
    uv1 = np.array([xs1.mean() + 0.5, ys1.mean() + 0.5], dtype=float)
    uv2 = np.array([xs2.mean() + 0.5, ys2.mean() + 0.5], dtype=float)

    pts, gaps, angles = triangulate_rays(c1, c2, uv1[None], uv2[None])
    c_init = pts[0]
    ray_ang = float(angles[0])
    normal = np.array([0.0, 0.0, 1.0], dtype=float)

    rois = {v: _crop_roi_for_mask(masks[v], pad=35) for v in WRIST_VIEWS}
    obs_crops = {v: masks[v][rois[v][1] : rois[v][3], rois[v][0] : rois[v][2]] for v in WRIST_VIEWS}
    occ_crops = {v: occs[v].occluder_map[rois[v][1] : rois[v][3], rois[v][0] : rois[v][2]] for v in WRIST_VIEWS}
    sup_targets = {v: _occluded_directional_targets(masks[v], occs[v].occluder_map) for v in WRIST_VIEWS}

    def res(xyz: np.ndarray) -> np.ndarray:
        outer, _ = _washer_sample_points(xyz, normal)
        return np.concatenate([
            _asymmetric_support_residual(cams[v].project(outer), *sup_targets[v])
            for v in WRIST_VIEWS
        ])

    try:
        sol = least_squares(res, c_init, jac="3-point", max_nfev=60, loss="soft_l1", f_scale=2.0)
        center = sol.x
    except Exception:
        center = c_init

    ious = []
    for v in WRIST_VIEWS:
        pred = _render_washer_mask_roi(cams[v], center, normal, rois[v])
        ious.append(visibility_aware_iou(pred, obs_crops[v], occ_crops[v]))
    vis_iou = 0.5 * (ious[0] + ious[1])
    sup_rmse = float(np.sqrt(np.mean(np.square(res(center)))))
    diag = dict(
        vis_iou_pose1=ious[0],
        vis_iou_pose2=ious[1],
        support_rmse_px=sup_rmse,
        centroid_ray_gap_mm=float(gaps[0] * 1000.0),
    )
    return center, normal, vis_iou, sup_rmse, ray_ang, diag


# ---------------------------------------------------------------------------
# Uncertainty / Covariance Propagation
# ---------------------------------------------------------------------------


def _propagate_covariance(
    cams: dict[str, Camera],
    center: np.ndarray,
    axis: np.ndarray,
    kind: str,
    occs: dict[str, OcclusionReport],
    plane_angle_deg: float | None = None,
    fit_rmse_px: float | None = None,
    base_pixel_sigma: float = 1.0,
    cam_pos_sigma_m: float = 0.0006,
    cam_rot_sigma_rad: float = np.deg2rad(0.12),
) -> tuple[np.ndarray, float, dict[str, float], float]:
    """Analytical covariance propagation from segmentation pixel noise + camera-in-hand/FK noise.

    Returns (center_cov_3x3, center_std_m, depth_std_m_per_view, axis_std_deg).
    """
    eff_base_px = base_pixel_sigma if fit_rmse_px is None else float(np.clip(fit_rmse_px, 0.75, 4.0))
    # Inflate effective pixel sigma smoothly with boundary occlusion fraction
    sigmas_px = {
        v: eff_base_px * (1.0 + 1.5 * occs[v].occluded_boundary_frac)
        for v in WRIST_VIEWS
    }
    # 2x3 projection Jacobian d(uv)/d(xyz) for each wrist camera
    j_rows = []
    w_inv = []
    eps = 1e-4
    for v in WRIST_VIEWS:
        cam = cams[v]
        uv0 = cam.project(center)
        jac = np.column_stack([(cam.project(center + eps * e) - uv0) / eps for e in np.eye(3)])
        j_rows.append(jac)
        # Effective angular noise from cam_rot_sigma_rad projects to focal * cam_rot_sigma_rad px
        # and cam_pos_sigma_m projects to focal * cam_pos_sigma_m / depth px
        d_m = max(float(cam.depth(center)), 0.15)
        eff_px = np.hypot(
            sigmas_px[v],
            np.hypot(cam.focal * cam_rot_sigma_rad, cam.focal * cam_pos_sigma_m / d_m),
        )
        w_inv.extend([1.0 / (eff_px**2), 1.0 / (eff_px**2)])

    j_mat = np.vstack(j_rows)  # 4 x 3
    info = j_mat.T @ (np.array(w_inv)[:, None] * j_mat)
    cov_c = np.linalg.pinv(info) + np.eye(3) * (cam_pos_sigma_m**2)
    center_std = float(np.sqrt(max(0.0, float(np.linalg.eigvalsh(cov_c)[-1]))))

    depth_std = {}
    for v in WRIST_VIEWS:
        cam = cams[v]
        fwd = -cam.rotation[:, 2]
        var_d = float(fwd @ cov_c @ fwd) + cam_pos_sigma_m**2
        depth_std[v] = float(np.sqrt(max(0.0, var_d)))

    if kind == "bolt":
        # Axis uncertainty scales with pixel sigma / projected bolt length and 1/sin(plane_angle)
        d_mean = 0.5 * (float(cams["pose1"].depth(center)) + float(cams["pose2"].depth(center)))
        proj_len_px = max(25.0, cams["pose1"].focal * BOLT_PARAMS["total_len"] / max(d_mean, 0.2))
        ang_sin = max(np.sin(np.deg2rad(plane_angle_deg or 20.0)), 0.15)
        s_px = 0.5 * (sigmas_px["pose1"] + sigmas_px["pose2"])
        axis_std_rad = np.hypot((2.0 * s_px) / (proj_len_px * ang_sin), cam_rot_sigma_rad)
        axis_std_deg = float(np.rad2deg(axis_std_rad))
    else:
        axis_std_deg = 2.0  # flat washer resting on table

    return cov_c, center_std, depth_std, axis_std_deg


# ---------------------------------------------------------------------------
# Full Stage 2 Estimator Output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveStereoEstimate:
    status: str  # "ok" or "abstain_*"
    kind: str
    center_base_m: np.ndarray | None = None
    axis_base: np.ndarray | None = None  # unit vector: tip->head for bolt, surface normal for washer
    grasp_point_base_m: np.ndarray | None = None
    head_point_base_m: np.ndarray | None = None
    tip_point_base_m: np.ndarray | None = None
    depth_m: dict[str, float] | None = None
    height_above_table_m: float | None = None
    center_cov_m2: np.ndarray | None = None
    center_std_m: float | None = None
    depth_std_m: dict[str, float] | None = None
    axis_std_deg: float | None = None
    visibility_iou: float | None = None
    reprojection_rmse_px: float | None = None
    ray_angle_deg: float | None = None
    plane_angle_deg: float | None = None
    occlusions: dict[str, OcclusionReport] = field(default_factory=dict)
    selected_masks: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status == "ok"


def refine_from_wrist_views(
    models: LocalVisionModels,
    wrist_images: dict[str, Image.Image],
    wrist_cams: dict[str, Camera],
    coarse: CoarseTarget,
    kind: str,
    *,
    min_vis_iou: float = 0.42,
    max_reproj_px: float = 12.0,
    min_ray_angle_deg: float = 8.0,
    max_center_std_m: float = 0.018,
    max_axis_std_deg: float = 22.0,
) -> ActiveStereoEstimate:
    """Stage 2: segment both wrist RGB views, detect occlusion, triangulate/fit, and gate."""
    if coarse.status != "ok" or coarse.xyz_base is None:
        return ActiveStereoEstimate(status="abstain_coarse_missing", kind=kind)

    cands = segment_wrist_views(models, wrist_images, wrist_cams, coarse.xyz_base, kind)
    if not cands["pose1"] or not cands["pose2"]:
        return ActiveStereoEstimate(status="abstain_mask_missing", kind=kind)

    c1, c2 = wrist_cams["pose1"], wrist_cams["pose2"]
    rgb1 = np.asarray(wrist_images["pose1"])
    rgb2 = np.asarray(wrist_images["pose2"])

    # Select best cross-view pair using exact FK epipolar consistency + metric 3D size (rejects clutter nuts!)
    best_pair = None
    for cand1, cand2 in product(cands["pose1"][:6], cands["pose2"][:6]):
        pts, gaps, angs = triangulate_rays(c1, c2, cand1.centroid_uv[None], cand2.centroid_uv[None])
        xyz, gap, ang = pts[0], float(gaps[0]), float(angs[0])
        if c1.depth(xyz) <= 0.15 or c2.depth(xyz) <= 0.15 or ang < min_ray_angle_deg:
            continue
        dist_coarse = float(np.linalg.norm(xyz[:2] - coarse.xyz_base[:2]))
        if gap > 0.065 or dist_coarse > 0.13:
            continue
        if not (TABLE_Z - 0.04 <= xyz[2] <= TABLE_Z + 0.16):
            continue

        # Estimate metric 3D physical major extent from pixel extent and triangulated depth
        d1 = float(c1.depth(xyz))
        d2 = float(c2.depth(xyz))
        ext1_m = cand1.major_px * d1 / c1.focal
        ext2_m = cand2.major_px * d2 / c2.focal
        max_ext_m = max(ext1_m, ext2_m)
        # Clutter nuts are 18-36 mm; M30x100 bolt is 46-120 mm apparent length; M33 washer is 60 mm OD
        if kind == "bolt" and not (0.036 <= max_ext_m <= 0.165):
            continue
        if kind == "washer" and not (0.040 <= max_ext_m <= 0.095):
            continue

        epi_12 = _epipolar_overlap(c1, cand1.mask, c2, cand2.mask)
        epi_21 = _epipolar_overlap(c2, cand2.mask, c1, cand1.mask)
        epi_score = 0.5 * (epi_12 + epi_21)
        if epi_score < 0.35:
            continue

        # Size preference toward target class nominal scale
        target_ext = 0.095 if kind == "bolt" else 0.060
        size_penalty = abs(max_ext_m - target_ext) * 6.0
        pair_score = cand1.score + cand2.score + 2.0 * epi_score - 18.0 * gap - 5.0 * dist_coarse - size_penalty
        if best_pair is None or pair_score > best_pair[0]:
            best_pair = (pair_score, cand1, cand2, epi_score, max_ext_m)

    if best_pair is None:
        return ActiveStereoEstimate(status="abstain_weak_stereo", kind=kind)

    _, cand1, cand2, epi_score, est_ext_m = best_pair
    sel_masks = {"pose1": cand1.mask, "pose2": cand2.mask}
    occs = {
        "pose1": detect_occlusion(rgb1, cand1.mask),
        "pose2": detect_occlusion(rgb2, cand2.mask),
    }

    if occs["pose1"].heavily_occluded and occs["pose2"].heavily_occluded:
        return ActiveStereoEstimate(
            status="abstain_heavily_occluded",
            kind=kind,
            occlusions=occs,
            selected_masks=sel_masks,
            diagnostics=dict(epipolar_overlap=epi_score, est_extent_mm=est_ext_m * 1000.0),
        )

    if kind == "bolt":
        center, axis, vis_iou, reproj_rmse, plane_ang, ray_ang, diag = _fit_bolt_active_stereo(
            wrist_cams, sel_masks, occs, coarse.xyz_base
        )
        half = BOLT_PARAMS["total_len"] / 2.0
        head_pt = center + half * axis
        tip_pt = center - half * axis
        # Grasp point on cylindrical shank (15 mm toward tip from mid-length)
        grasp_pt = center - 0.015 * axis
    else:
        center, axis, vis_iou, reproj_rmse, ray_ang, diag = _fit_washer_active_stereo(
            wrist_cams, sel_masks, occs
        )
        plane_ang = None
        head_pt = None
        tip_pt = None
        grasp_pt = center.copy()

    diag.update(epipolar_overlap=epi_score, est_extent_mm=est_ext_m * 1000.0)
    cov_c, center_std, depth_std, axis_std_deg = _propagate_covariance(
        wrist_cams, center, axis, kind, occs, plane_angle_deg=plane_ang, fit_rmse_px=reproj_rmse
    )
    depth_m = {v: float(wrist_cams[v].depth(center)) for v in WRIST_VIEWS}
    height_m = float(center[2] - TABLE_Z)

    status = "ok"
    if ray_ang < min_ray_angle_deg or any(d <= 0.12 for d in depth_m.values()):
        status = "abstain_weak_stereo"
    elif vis_iou < min_vis_iou or reproj_rmse > max_reproj_px:
        status = "abstain_reprojection"
    elif center_std > max_center_std_m or (kind == "bolt" and axis_std_deg > max_axis_std_deg):
        status = "abstain_uncertain"

    return ActiveStereoEstimate(
        status=status,
        kind=kind,
        center_base_m=center,
        axis_base=axis,
        grasp_point_base_m=grasp_pt,
        head_point_base_m=head_pt,
        tip_point_base_m=tip_pt,
        depth_m=depth_m,
        height_above_table_m=height_m,
        center_cov_m2=cov_c,
        center_std_m=center_std,
        depth_std_m=depth_std,
        axis_std_deg=axis_std_deg,
        visibility_iou=vis_iou,
        reprojection_rmse_px=reproj_rmse,
        ray_angle_deg=ray_ang,
        plane_angle_deg=plane_ang,
        occlusions=occs,
        selected_masks=sel_masks,
        diagnostics=diag,
    )
