"""Localize a requested loose fastener with independent goal-tray evidence."""

from dataclasses import replace

import cv2
import numpy as np

from .bolt_skill import BOLTS
from .fixture_skill import NUTS, fit_nuts, foreground, hex_prism, nut_templates
from .grounding import size_relation
from .motion import TABLE_Z
from .upright import fit_edge_nuts, upright_bolt
from .vision import (ANGLES, CAMERAS, TRAY_CENTER, TRAY_FLOOR, Camera, Part, Scene, Template, box, decode,
                     localize_fixture, localize_part, yaw_matrix)


def tray_evidence(cameras, current, goals, fixture):
    rotation = yaw_matrix(fixture[2])
    corners = box((-.119, -.030), (-.109, .109), (.004, .065))
    corners[:, :2] = corners[:, :2] @ rotation.T + fixture[:2]
    corners[:, 2] += TABLE_Z
    templates = []
    for camera, a, b in zip(cameras, current, goals):
        hull = cv2.convexHull(camera.project(corners).astype(np.float32))
        contours = [
            contour for contour in foreground(b, a, min_area=12)
            if cv2.pointPolygonTest(hull, tuple(contour[:, 0].mean(axis=0)), False) >= 0
        ]
        mask = np.zeros(a.shape[:2], np.uint8)
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
        templates.append(Template(camera, mask, 24) if cv2.countNonZero(mask) >= 25 else None)
    return templates


def resolve_round_part(candidates, template, tray, yaw):
    if template is None or {p.kind for p, _ in candidates} != {"washer", "nut"}:
        return candidates
    radial = .030 * np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros_like(ANGLES)))
    offsets = np.linspace(-.024, .024, 5)
    centers = [tray + [x, y, 0.] for x in offsets for y in offsets]
    washer_score = max(template.score([np.vstack((p + radial, p + radial + [0., 0., .005]))])
                       for p in centers)
    nut_score = max(template.score([hex_prism(p + [0., 0., thickness / 2], yaw + angle, flats, thickness)])
                    for flats, thickness, _ in NUTS.values() for p in centers for angle in (0., np.pi / 6))
    if abs(nut_score - washer_score) < .09:
        return candidates
    kind = "nut" if nut_score > washer_score else "washer"
    return [(part, size) for part, size in candidates if part.kind == kind]


def nut_candidates(lying, edge, requested_size):
    """Tray nut candidates: the lying fits within .03 of the best, or one nut on its edge.

    Every size hypothesis lands on the same changed region, so co-located fits are one nut: keep the
    requested size, else the best fit. A nut on a side flat must beat the best lying fit clearly.
    """
    best_lying = max((fit[0] for fit in lying.values()), default=0.)
    best_edge = max((fit[0] for fit in edge.values()), default=0.)
    if best_edge > best_lying + .08:
        fits, pose = edge, "on_edge"
    else:
        fits, pose = {m: f for m, f in lying.items() if best_lying - f[0] <= .03}, "lying"
    if not fits:
        return []
    centers = np.array([f[1][:2] for f in fits.values()])
    if requested_size is None or requested_size in fits:
        if np.ptp(centers, axis=0).max() < .025:
            size = requested_size if requested_size in fits else max(fits, key=lambda m: fits[m][0])
            fits = {size: fits[size]}
    output = []
    for size, (score, center, yaw) in fits.items():
        if pose == "on_edge":
            # Grip across the two faces: the gripper's x axis level and across the nut's axis.
            axis = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        else:
            axis = np.array([np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2), 0.])
        output.append((Part("nut", center, axis, pose), size))
    return output


def tray_target(images, goal, requests, exclude=frozenset()):
    cameras = [Camera(*args) for args in CAMERAS]
    if any(cam.name not in images or cam.name not in goal for cam in cameras):
        return None
    current = [decode(images[cam.name]) for cam in cameras]
    goals = [decode(goal[cam.name]) for cam in cameras]
    if any(im is None or im.shape != (360, 640, 3) for im in current + goals):
        return None
    fixture = localize_fixture(cameras, goals)
    if fixture is None:
        return None
    left, right = tray_evidence(cameras, current, goals, fixture)
    if left is None and right is None:
        return None
    rotation = yaw_matrix(fixture[2])
    tray = np.r_[fixture[:2] + rotation @ TRAY_CENTER, TRAY_FLOOR]

    nuts = None
    for request in requests:
        requested_kind, requested_size, position = request
        candidates = []
        if requested_kind in (None, "washer") and requested_size in (None, 33) and "washer" not in exclude:
            washer = localize_part(cameras, current, goals, "washer")
            if washer is not None:
                candidates.append((washer, 33))
        relation = size_relation(position)
        if requested_kind in (None, "bolt") and "bolt" not in exclude:
            # The changed region is the part that moves (a decoy looks the same in the goal views), so every
            # bolt-size fit lands on that one part: keep the size that explains it best. Retry with one side
            # camera when the other misses the change (occluded, or the second bolt in its way).
            # Only when the text names a bolt: for a generic noun a loose fit would also land on a nut or washer.
            named = requested_kind == "bolt"
            sizes = [requested_size] if requested_size in BOLTS else list(BOLTS) if named else [30]
            fits = []
            for single_view in ((False, True) if named else (False,)):
                for size in sizes:
                    fit = localize_part(cameras, current, goals, "bolt", BOLTS[size][:4],
                                        single_view=single_view, with_score=True)
                    if fit is not None:
                        part = replace(fit[0], views=1) if single_view else fit[0]
                        fits.append((fit[1], size, part))
                if fits:
                    break
            if fits:
                _, size, bolt = max(fits, key=lambda item: item[0])
                candidates.append((bolt, size))
            else:
                # Not lying: one standing or leaning bolt of the requested (or any single) size.
                # Requested size first, else the tray's usual M30 down to the M16: the first that fits wins.
                sizes = [requested_size] if requested_size in BOLTS else sorted(BOLTS, reverse=True)
                for size in sizes:
                    bolt = upright_bolt(cameras, current, goals, fixture, None, size)
                    if bolt is not None:
                        candidates.append((bolt, size))
                        break
        if requested_kind in (None, "nut") and "nut" not in exclude:
            if nuts is None:
                masks = nut_templates(cameras, current, goals)
                nuts = fit_nuts(cameras, masks), fit_edge_nuts(cameras, masks)
            candidates.extend(nut_candidates(*nuts, requested_size))
        if requested_kind is None and relation is None:
            candidates = resolve_round_part(candidates, left or right, tray, fixture[2])
        if relation is not None and len(candidates) > 1:
            # Relative size: the extreme sizes are the ones that must be present, so pick min or max.
            pick = max if relation == "largest" else min
            candidates = [pick(candidates, key=lambda item: item[1])]
        if len(candidates) != 1:
            continue
        part, size = candidates[0]
        if (requested_size is not None and requested_size != size) or (
            position is not None and relation is None and requested_kind is None
        ):
            continue
        scene = Scene(part, tray, np.r_[rotation[:, 1], 0.])
        return scene, size, request
    return None
