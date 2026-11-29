"""Close-up localisation from the wrist camera.

The side cameras move between episodes (a few cm, a degree or two), so their estimates of the fixture and
of loose parts are only good to 1-2 cm. The wrist camera is rigid to the flange, so a top-down patch
rectified from it is metric to about a millimetre. This module refines the fixture pose from its three
bore mouths and a lying nut's centre and flat direction from its silhouette.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .motion import TABLE_Z
from .vision import Camera, decode, yaw_matrix

BLOCK_TOP = TABLE_Z + .115
BORE_CHAMFER = .008
# Fixture-local bore centres (m) and bore diameters (m); the mouth chamfer adds 8 mm to the radius.
BORES = {16: ((.0072, .0035), .020), 24: ((.0072, .0860), .028), 30: ((.0072, -.0825), .035)}


def wrist_camera(proprio):
    rotation = Rotation.from_quat(proprio["ee_quat"], scalar_first=True).as_matrix()
    position = np.asarray(proprio["ee_pos"]) + rotation @ [-.1103, .014, -.0665]
    axes = np.hstack((rotation @ [0., -1., 0.], rotation @ [-.92388, 0., .38268]))
    camera = Camera("wrist", position, axes)
    camera.focal = 180. / np.tan(np.deg2rad(61.1 / 2))
    return camera


def rectify(image, proprio, center, height, half=60):
    """A (2*half+1)-pixel square top-down patch at 1 mm per pixel on the plane z=height, centred on center.
    Returns (patch, valid) where valid marks pixels that fall inside the camera frame."""
    if isinstance(image, str):
        image = decode(image)
    if image is None:
        return None, None
    camera = wrist_camera(proprio)
    grid = (np.arange(2 * half + 1) - half) * .001
    x, y = np.meshgrid(center[0] + grid, center[1] + grid)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, height)))
    pixels = camera.project(points).astype(np.float32).reshape(*x.shape, 2)
    patch = cv2.remap(image, pixels, None, cv2.INTER_LINEAR)
    h, w = image.shape[:2]
    valid = (pixels[..., 0] >= 2) & (pixels[..., 0] <= w - 3) & (pixels[..., 1] >= 2) & (pixels[..., 1] <= h - 3)
    return patch, valid


def find_bore(image, proprio, guess, diameter, reach=40):
    """Centre (x, y) of a bore mouth within reach mm of guess on the block's top face, with its filter peak."""
    radius = 500 * diameter + 8
    pad = int(np.ceil(radius)) + 6
    half = reach + pad
    patch, valid = rectify(image, proprio, guess, BLOCK_TOP, half)
    if patch is None:
        return None
    span = np.arange(-pad, pad + 1)
    r = np.hypot(span[:, None], span[None, :])
    inside = (r < radius - 2) & (r > radius - 7)
    outside = (r > radius + 1) & (r < radius + 5)
    kernel = outside.astype(np.float32) / outside.sum() - inside.astype(np.float32) / inside.sum()
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    score = cv2.filter2D(gray, -1, kernel)
    # The ring must sit on the cyan top face and be fully inside the camera frame.
    cyan = (patch[:, :, 0].astype(np.float32) - patch[:, :, 2] > 25).astype(np.float32)
    ring = outside.astype(np.float32) / outside.sum()
    on_block = cv2.filter2D(cyan, -1, ring)
    seen = cv2.filter2D(valid.astype(np.float32), -1, ring)
    score[(on_block < .78) | (seen < .999)] = -1e3
    window = score[pad:pad + 2 * reach + 1, pad:pad + 2 * reach + 1]
    _, peak, _, (x, y) = cv2.minMaxLoc(window)
    if peak < 13:
        return None
    return np.array(guess[:2]) + (np.array([x, y]) - reach) * .001, float(peak)


def refine_fixture(image, proprio, fixture):
    """Fixture pose (x, y, yaw) from the bore mouths seen by the wrist camera, or None.
    fixture is the side-camera estimate; at least two bores must be found and agree with the block's
    geometry to 2.5 mm."""
    if isinstance(image, str):
        image = decode(image)
    if image is None:
        return None
    rotation = yaw_matrix(fixture[2])
    local, world = [], []
    for (xy, diameter) in BORES.values():
        guess = np.r_[fixture[:2] + rotation @ xy, BLOCK_TOP]
        found = find_bore(image, proprio, guess, diameter)
        if found is not None:
            local.append(xy)
            world.append(found[0])
    if len(local) < 2:
        return None
    local, world = np.array(local), np.array(world)
    lc, wc = local.mean(axis=0), world.mean(axis=0)
    a, b = local - lc, world - wc
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
    if abs((yaw - fixture[2] + np.pi) % (2 * np.pi) - np.pi) > .14:
        return None
    turn = yaw_matrix(yaw)
    origin = wc - turn @ lc
    residual = np.linalg.norm(local @ turn.T + origin - world, axis=1).max()
    if residual > .0025:
        return None
    return np.array([origin[0], origin[1], yaw])


def bright_mask(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    chroma = patch.max(axis=2).astype(np.int16) - patch.min(axis=2)
    return ((gray > 105) & (chroma < 45)).astype(np.uint8), gray


def refine_nut(image, proprio, guess, flats, thickness, reach=34):
    """A lying nut near guess: (centre xyz, flat-normal yaw, "lying" | "on_edge"), or None.
    The centre comes from the bright hexagon's outline; the yaw is the direction of a flat normal mod 60°."""
    half = reach + int(600 * flats) + 8
    top = TABLE_Z + thickness
    patch, valid = rectify(image, proprio, np.r_[guess[:2], top], top, half)
    if patch is None:
        return None
    mask, _ = bright_mask(patch)
    mask &= valid.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    hexagon_area = .866 * (1000 * flats) ** 2
    best = None
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if not .35 * hexagon_area < area < 1.9 * hexagon_area:
            continue
        distance = np.linalg.norm(centroids[index] - half)
        if distance <= reach + 6 and (best is None or distance < best[0]):
            best = (distance, index)
    if best is None:
        return None
    blob = (labels == best[1]).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, [hull], -1, 1, cv2.FILLED)
    # A lying nut shows the table through its bore; a nut standing on a flat is a solid block from above.
    hole = int(np.count_nonzero(filled & (1 - blob) & cv2.erode(filled, np.ones((7, 7), np.uint8))))
    if hole < .10 * hexagon_area:
        m = cv2.moments(filled, binaryImage=True)
        centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        ys, xs = np.nonzero(filled)
        points = np.column_stack((xs, ys)).astype(np.float64)
        _, vectors = np.linalg.eigh(np.cov((points - points.mean(axis=0)).T))
        thin = vectors[:, 0]  # the nut's own axis: the short side of its footprint
        xyz = np.r_[np.array(guess[:2]) + (centre - half) * .001, TABLE_Z + flats / 2]
        return xyz, float(np.arctan2(thin[1], thin[0])), "on_edge"
    # Fit a hexagon of the known size: centre on a 1 mm grid, yaw over 60 degrees.
    best_fit = None
    size = 2 * (int(600 * flats) + 4) + 1
    c = size // 2
    edge = cv2.Canny(filled * 255, 50, 150).astype(np.float32)
    edge = cv2.GaussianBlur(edge, (0, 0), 1.2)
    for yaw in np.deg2rad(np.arange(0, 60, 2.5)):
        angles = yaw + np.pi / 6 + np.arange(6) * np.pi / 3
        corners = np.column_stack((np.cos(angles), np.sin(angles))) * (1000 * flats / np.sqrt(3.)) + c
        kernel = np.zeros((size, size), np.float32)
        cv2.polylines(kernel, [np.rint(corners * 16).astype(np.int32)], True, 1., 1, cv2.LINE_AA, shift=4)
        kernel /= kernel.sum()
        score = cv2.filter2D(edge, -1, kernel)
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        if best_fit is None or peak > best_fit[0]:
            best_fit = (peak, x, y, yaw)
    _, x, y, yaw = best_fit
    xyz = np.r_[np.array(guess[:2]) + (np.array([x, y]) - half) * .001, TABLE_Z + thickness / 2]
    return xyz, float(yaw), "lying"


def hexagon_kernel(across_flats_mm, normal_yaw, size):
    angles = normal_yaw + np.pi / 6 + np.arange(6) * np.pi / 3
    corners = np.column_stack((np.cos(angles), np.sin(angles))) * (across_flats_mm / np.sqrt(3.)) + size // 2
    kernel = np.zeros((size, size), np.float32)
    cv2.polylines(kernel, [np.rint(corners * 16).astype(np.int32)], True, 1., 1, cv2.LINE_AA, shift=4)
    return kernel / kernel.sum()


def find_pocket(image, proprio, guess, across_flats, normal_yaw, reach=32):
    """Centre (x, y) and flat-normal yaw of a hex pocket's mouth within reach mm of guess, or None.
    Matches the mouth outline (the 4 mm lead-in makes it 8 mm wider than the pocket) and the pocket
    outline against image edges; meant for a view from nearly straight above."""
    if isinstance(image, str):
        image = decode(image)
    if image is None:
        return None
    flats = 1000 * across_flats
    pad = int(np.ceil((flats + 8) / np.sqrt(3.))) + 5
    half = reach + pad
    patch, valid = rectify(image, proprio, np.r_[guess[:2], BLOCK_TOP], BLOCK_TOP, half)
    if patch is None:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = np.minimum(np.hypot(gx, gy), 60.)
    cyan = (patch[:, :, 0].astype(np.float32) - patch[:, :, 2] > 25).astype(np.float32)
    size = 2 * pad + 1
    best = None
    for turn in np.deg2rad(np.arange(-5, 5.1, 1.)):
        yaw = normal_yaw + turn
        mouth = hexagon_kernel(flats + 8, yaw, size)
        score = cv2.filter2D(edges, -1, mouth) + cv2.filter2D(edges, -1, hexagon_kernel(flats, yaw, size))
        on_block = cv2.filter2D(cyan * valid, -1, mouth)
        score[on_block < .93] = -1.
        window = score[pad:pad + 2 * reach + 1, pad:pad + 2 * reach + 1]
        _, peak, _, (x, y) = cv2.minMaxLoc(window)
        if best is None or peak > best[0]:
            best = (peak, x, y, yaw)
    peak, x, y, yaw = best
    if peak < 8.:
        return None
    return np.array(guess[:2]) + (np.array([x, y]) - reach) * .001, float(yaw), float(peak)


# Overall length (tip to head top, mm) of each kit bolt, for telling them apart from above.
BOLT_SPAN = {16: 60., 24: 85., 30: 118.7}


def refine_bolt(image, proprio, guess, flats, reach=45):
    """A bolt lying near guess: (midpoint xyz, unit axis pointing at the head, overall length in mm), or None.
    Works on the bright silhouette in a top-down patch at the height of the bolt's axis."""
    plane = TABLE_Z + .5 * flats
    half = reach + 75
    patch, valid = rectify(image, proprio, np.r_[guess[:2], plane], plane, half)
    if patch is None:
        return None
    mask, _ = bright_mask(patch)
    mask &= valid.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for index in range(1, count):
        if not 350 < stats[index, cv2.CC_STAT_AREA] < 6500:
            continue
        distance = np.linalg.norm(centroids[index] - half)
        if distance <= reach and (best is None or distance < best[0]):
            best = (distance, index)
    if best is None:
        return None
    ys, xs = np.nonzero(labels == best[1])
    points = np.column_stack((xs, ys)).astype(np.float64)
    mean = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - mean).T))
    along = vectors[:, 1]
    t = (points - mean) @ along
    s = (points - mean) @ vectors[:, 0]
    low, high = np.percentile(t, .5), np.percentile(t, 99.5)
    span = high - low
    width = np.percentile(s, 97) - np.percentile(s, 3)
    if span < 40 or span / max(width, 1.) < 1.6:
        return None
    # The head is the wider end.
    tail = np.ptp(s[t < low + .22 * span])
    head = np.ptp(s[t > high - .22 * span])
    if tail > head:
        along, low, high = -along, -high, -low
    middle = mean + along * .5 * (low + high)
    xyz = np.r_[np.array(guess[:2]) + (middle - half) * .001, TABLE_Z + .45 * flats]
    return xyz, np.r_[along, 0.], float(span)


def find_bore_arcs(image, proprio, guess, diameter, reach=40, prior_sigma=25.):
    """Centre (x, y) of a bore within reach mm of guess, from its wall edge on the block's top face, or None.

    The edge circle is scored in 8 arcs and a candidate is ranked by its third-weakest arc, so the straight
    edges of the gripper's shadow (which can cover half the mouth) cannot outscore a mostly visible circle.
    Candidates are weighted by a Gaussian prior around guess. Detection only."""
    radius = 500 * diameter
    pad = int(np.ceil(radius)) + 6
    half = reach + pad
    # The wall's top edge is at the foot of the 8 mm 45-degree chamfer: rectify on that plane, not the block face,
    # or the tilted wrist camera's parallax shifts the circle by ~3 mm.
    patch, valid = rectify(image, proprio, guess, BLOCK_TOP - BORE_CHAMFER, half)
    if patch is None:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.2)
    edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edges[~valid] = 0.
    size = 2 * pad + 1
    arcs = []
    for k in range(8):
        kernel = np.zeros((size, size), np.float32)
        cv2.ellipse(kernel, (pad, pad), (int(round(radius)), int(round(radius))), 0, 45 * k, 45 * (k + 1), 1., 2)
        arcs.append(cv2.filter2D(edges, -1, kernel / kernel.sum(), borderType=cv2.BORDER_CONSTANT))
    score = np.sort(np.stack(arcs), axis=0)[2]
    window = score[pad:pad + 2 * reach + 1, pad:pad + 2 * reach + 1]
    grid = np.arange(-reach, reach + 1, dtype=np.float32)
    window = window * np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2 * prior_sigma ** 2))
    _, peak, _, (x, y) = cv2.minMaxLoc(window)
    if peak < 2. * np.median(edges[valid]) + 2.:
        return None
    return np.array(guess[:2]) + (np.array([x, y]) - reach) * .001, float(peak)


def survey(image, proprio, x_range=(.42, .98), y_range=(-.60, .06), height=TABLE_Z + .012, mm=2.):
    """Loose parts seen from a high straight-down wrist view: a list of blobs with base-frame centre (m),
    long and short extent (mm), filled area (mm^2), axis yaw and whether a hole shows through."""
    if isinstance(image, str):
        image = decode(image)
    if image is None:
        return []
    camera = wrist_camera(proprio)
    xs = np.arange(x_range[0], x_range[1], mm / 1000.)
    ys = np.arange(y_range[0], y_range[1], mm / 1000.)
    gx, gy = np.meshgrid(xs, ys)
    points = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, height)))
    pixels = camera.project(points).astype(np.float32).reshape(*gx.shape, 2)
    patch = cv2.remap(image, pixels, None, cv2.INTER_LINEAR)
    h, w = image.shape[:2]
    u, v = pixels[..., 0], pixels[..., 1]
    valid = (u >= 2) & (u <= w - 3) & (v >= 2) & (v <= h - 3)
    # The open fingers' light grey pads and the gripper body fill the bottom of every wrist frame.
    valid &= ~(((u > 175) & (u < 270) & (v > 195)) | ((u > 410) & (u < 520) & (v > 195)) | (v > 280))
    mask, _ = bright_mask(cv2.GaussianBlur(patch, (3, 3), 0))
    mask &= valid.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA] * mm * mm
        if area < 150:
            continue
        blob = (labels == index).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        filled = np.zeros_like(blob)
        cv2.drawContours(filled, [hull], -1, 1, cv2.FILLED)
        ys_, xs_ = np.nonzero(filled)
        pts = np.column_stack((xs_, ys_)).astype(np.float64)
        mean = pts.mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov((pts - mean).T))
        along = vectors[:, 1]
        t = (pts - mean) @ along
        s = (pts - mean) @ vectors[:, 0]
        long_mm = (np.percentile(t, 99.5) - np.percentile(t, .5) + 1) * mm
        short_mm = (np.percentile(s, 99.5) - np.percentile(s, .5) + 1) * mm
        hole = int(np.count_nonzero(filled & (1 - blob) & cv2.erode(filled, np.ones((3, 3), np.uint8)))) * mm * mm
        edge = bool(np.any(cv2.dilate(filled, np.ones((5, 5), np.uint8)) & (1 - valid.astype(np.uint8))))
        centre = np.array([xs[0] + mean[0] * mm / 1000., ys[0] + mean[1] * mm / 1000.])
        blobs.append({"xy": centre, "long": float(long_mm), "short": float(short_mm),
                      "area": float(np.count_nonzero(filled) * mm * mm), "hole": float(hole),
                      "yaw": float(np.arctan2(along[1], along[0])), "cut": edge})
    return blobs


def find_hole(image, proprio, guess, bore_diameter, reach=40):
    """Centre (x, y) of a bore seen from straight above: a dark disc (the shaft) inside the bright top face,
    or None. Returns (xy, score)."""
    if isinstance(image, str):
        image = decode(image)
    if image is None:
        return None
    inner = 500 * bore_diameter - 2
    outer0, outer1 = 500 * bore_diameter + 9, 500 * bore_diameter + 14
    pad = int(np.ceil(outer1)) + 2
    half = reach + pad
    patch, valid = rectify(image, proprio, guess, BLOCK_TOP, half)
    if patch is None:
        return None
    span = np.arange(-pad, pad + 1)
    r = np.hypot(span[:, None], span[None, :])
    disc = (r <= inner).astype(np.float32)
    ring = ((r >= outer0) & (r <= outer1)).astype(np.float32)
    kernel = ring / ring.sum() - disc / disc.sum()
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    score = cv2.filter2D(gray, -1, kernel)
    cyan = (patch[:, :, 0].astype(np.float32) - patch[:, :, 2] > 25).astype(np.float32)
    on_block = cv2.filter2D(cyan * valid, -1, ring / ring.sum())
    score[on_block < .85] = -1e3
    window = score[pad:pad + 2 * reach + 1, pad:pad + 2 * reach + 1]
    _, peak, _, (x, y) = cv2.minMaxLoc(window)
    if peak < 20:
        return None
    return np.array(guess[:2]) + (np.array([x, y]) - reach) * .001, float(peak)
