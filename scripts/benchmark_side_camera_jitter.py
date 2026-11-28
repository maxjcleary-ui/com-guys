"""Small deterministic benchmark for side-camera coarse Find under judging jitter.

Outputs machine-readable metrics plus inspectable visual artifacts.  This is a
projective-geometry benchmark, not a replacement for the closed-loop simulator:
detections are synthesized as perturbed projections with bounded pixel noise.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy.side_camera_find import (  # noqa: E402
    as_jsonable,
    bounded_camera_jitter,
    coarse_find,
    nominal_side_cameras,
    perturb_camera,
    pixel_ray,
    project,
)

OUT = ROOT / "artifacts" / "side_camera_jitter"
FIRST_SEED = 500  # deliberately outside the forbidden final-seed range 9000-9019
CASES = 120
JITTER_SAMPLES = 96
NAIVE_ACQUISITION_RADIUS_M = 0.02


def run_cases():
    nominal_l, nominal_r = nominal_side_cameras()
    rows = []
    for index in range(CASES):
        seed = FIRST_SEED + index
        rng = np.random.default_rng(seed)
        truth = np.array([
            rng.uniform(-0.09, 0.09),
            rng.uniform(-0.07, 0.07),
            rng.uniform(0.02, 0.08),
        ])
        lt, lr = bounded_camera_jitter(rng)
        rt, rr = bounded_camera_jitter(rng)
        actual_l = perturb_camera(nominal_l, lt, lr)
        actual_r = perturb_camera(nominal_r, rt, rr)
        # Pixel noise stands in for centroid error after segmentation; it is not camera jitter.
        noise_l = rng.uniform(-0.7, 0.7, size=2)
        noise_r = rng.uniform(-0.7, 0.7, size=2)
        uv_l = project(actual_l, truth) + noise_l
        uv_r = project(actual_r, truth) + noise_r
        start = time.perf_counter()
        result = coarse_find(nominal_l, nominal_r, uv_l, uv_r, samples=JITTER_SAMPLES, seed=731)
        runtime_ms = (time.perf_counter() - start) * 1000.0
        center = np.asarray(result["center"])
        nominal_center = np.asarray(result["nominal_center"])
        error = float(np.linalg.norm(center - truth))
        nominal_error = float(np.linalg.norm(nominal_center - truth))
        radius = float(result["radius_m"])
        rows.append({
            "case": index,
            "seed": seed,
            "truth": truth,
            "uv_left": uv_l,
            "uv_right": uv_r,
            "actual_left_translation": lt,
            "actual_left_rotation": lr,
            "actual_right_translation": rt,
            "actual_right_rotation": rr,
            "center": center,
            "nominal_center": nominal_center,
            "error_m": error,
            "nominal_error_m": nominal_error,
            "radius_m": radius,
            "contained": error <= radius,
            "naive_acquired_20mm": nominal_error <= NAIVE_ACQUISITION_RADIUS_M,
            "spread95_m": float(result["spread95_m"]),
            "ray_residual_m": float(result["ray_residual_m"]),
            "depth_m": float(result["depth_m"]),
            "runtime_ms": runtime_ms,
        })
    return rows


def write_metrics(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    errors = np.array([r["error_m"] for r in rows])
    nominal_errors = np.array([r["nominal_error_m"] for r in rows])
    radii = np.array([r["radius_m"] for r in rows])
    contained = np.array([r["contained"] for r in rows], dtype=bool)
    naive = np.array([r["naive_acquired_20mm"] for r in rows], dtype=bool)
    runtimes = np.array([r["runtime_ms"] for r in rows])
    summary = {
        "benchmark": "synthetic projective geometry for side-camera coarse Find",
        "seeds": [FIRST_SEED, FIRST_SEED + CASES - 1],
        "cases": CASES,
        "jitter_bound": {"translation_m_per_axis": 0.015, "rotation_deg_per_axis": 1.5},
        "pixel_noise_bound_px_per_axis": 0.7,
        "jitter_samples_per_case": JITTER_SAMPLES,
        "center_error_m": {
            "mean": float(errors.mean()), "p50": float(np.quantile(errors, 0.5)),
            "p95": float(np.quantile(errors, 0.95)), "max": float(errors.max()),
        },
        "nominal_center_error_m": {
            "mean": float(nominal_errors.mean()), "p95": float(np.quantile(nominal_errors, 0.95)),
            "max": float(nominal_errors.max()),
        },
        "envelope_radius_m": {
            "mean": float(radii.mean()), "min": float(radii.min()), "p95": float(np.quantile(radii, 0.95)),
            "max": float(radii.max()),
        },
        "envelope_containment_rate": float(contained.mean()),
        "envelope_contained_cases": int(contained.sum()),
        "naive_fixed_extrinsic_acquisition_rate_20mm": float(naive.mean()),
        "naive_fixed_extrinsic_acquired_cases": int(naive.sum()),
        "coarse_find_runtime_ms": {"mean": float(runtimes.mean()), "p95": float(np.quantile(runtimes, 0.95)), "max": float(runtimes.max())},
        "interpretation": "The center is not precision; the radius is the wrist-camera search handoff.",
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (OUT / "metrics.csv").open("w", newline="") as handle:
        fieldnames = [
            "case", "seed", "truth_x", "truth_y", "truth_z", "center_x", "center_y", "center_z",
            "error_m", "nominal_error_m", "radius_m", "contained", "naive_acquired_20mm",
            "spread95_m", "ray_residual_m", "depth_m", "runtime_ms", "uv_left_x", "uv_left_y", "uv_right_x", "uv_right_y",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "case": r["case"], "seed": r["seed"],
                "truth_x": r["truth"][0], "truth_y": r["truth"][1], "truth_z": r["truth"][2],
                "center_x": r["center"][0], "center_y": r["center"][1], "center_z": r["center"][2],
                "error_m": r["error_m"], "nominal_error_m": r["nominal_error_m"], "radius_m": r["radius_m"],
                "contained": r["contained"], "naive_acquired_20mm": r["naive_acquired_20mm"],
                "spread95_m": r["spread95_m"], "ray_residual_m": r["ray_residual_m"], "depth_m": r["depth_m"], "runtime_ms": r["runtime_ms"],
                "uv_left_x": r["uv_left"][0], "uv_left_y": r["uv_left"][1],
                "uv_right_x": r["uv_right"][0], "uv_right_y": r["uv_right"][1],
            })
    return summary


def plot_summary(rows, summary):
    errors = np.array([r["error_m"] for r in rows]) * 1000
    nominal_errors = np.array([r["nominal_error_m"] for r in rows]) * 1000
    radii = np.array([r["radius_m"] for r in rows]) * 1000
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    ax.hist(nominal_errors, bins=24, alpha=0.55, label="nominal fixed-extrinsic error", color="#d95f02")
    ax.hist(errors, bins=24, alpha=0.55, label="jitter-ensemble center error", color="#1b9e77")
    ax.axvline(20, color="black", linestyle="--", linewidth=1, label="20 mm naive acquisition radius")
    ax.set_xlabel("3D center error (mm)")
    ax.set_ylabel("cases")
    ax.set_title("Fixed extrinsics are not reliable enough for direct acquisition")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    contained = errors <= radii
    ax.scatter(radii[contained], errors[contained], s=22, color="#1b9e77", label="contained")
    ax.scatter(radii[~contained], errors[~contained], s=28, color="#d95f02", label="missed")
    lim = max(radii.max(), errors.max()) * 1.08
    ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="error = radius")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("coarse envelope radius (mm)")
    ax.set_ylabel("actual center error (mm)")
    ax.set_title("Uncertainty envelope handoff")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for r in rows[:28]:
        color = "#1b9e77" if r["contained"] else "#d95f02"
        circ = plt.Circle((r["center"][0] * 1000, r["center"][1] * 1000), r["radius_m"] * 1000,
                          color=color, alpha=0.10)
        ax.add_patch(circ)
        ax.plot(r["truth"][0] * 1000, r["truth"][1] * 1000, "k+", markersize=5)
        ax.plot(r["center"][0] * 1000, r["center"][1] * 1000, ".", color=color, markersize=4)
    ax.set_xlabel("workspace x (mm)")
    ax.set_ylabel("workspace y (mm)")
    ax.set_title("Representative XY envelopes (truth +, center dot)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    idx = np.arange(40)
    ax.errorbar(idx, errors[:40], yerr=np.vstack([errors[:40], radii[:40] - errors[:40]]),
                fmt="o", markersize=3, capsize=2, color="#7570b3", ecolor="#bbbbbb", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("case index (first 40)")
    ax.set_ylabel("center error with envelope upper end (mm)")
    ax.set_title("Per-case source intervals")
    fig.suptitle(
        f"Side-camera coarse Find under ±15 mm / ±1.5° jitter: "
        f"containment {summary['envelope_contained_cases']}/{CASES}, "
        f"naive 20 mm acquisition {summary['naive_fixed_extrinsic_acquired_cases']}/{CASES}",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "jitter_benchmark.png", dpi=170)
    plt.close(fig)


def draw_frame(ax, uv, reproj, title, width=640, height=360):
    ax.set_facecolor("#20242a")
    ax.add_patch(plt.Rectangle((0, 0), width, height, facecolor="#30353d", edgecolor="white", linewidth=1))
    # Coarse table/workspace guide grid; synthetic frame, not a simulator render.
    for x in range(80, width, 80):
        ax.axvline(x, color="white", alpha=0.06, linewidth=0.5)
    for y in range(60, height, 60):
        ax.axhline(y, color="white", alpha=0.06, linewidth=0.5)
    ax.plot(uv[0], uv[1], marker="x", color="#ff4d4d", markersize=10, markeredgewidth=2.4,
            label="side detection (jittered projection)")
    ax.plot(reproj[0], reproj[1], marker="o", mfc="none", color="#48a9ff", markersize=11,
            markeredgewidth=2, label="coarse center in nominal camera")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, color="black")
    ax.legend(loc="lower right", fontsize=6, framealpha=0.85)


def plot_representative_frames(rows):
    nominal_l, nominal_r = nominal_side_cameras()
    picks = [rows[0], rows[len(rows) // 2], max(rows, key=lambda r: r["error_m"])]
    labels = ["first case", "median-index case", "worst error case"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for row, label, axis_pair in zip(picks, labels, axes):
        reproj_l = project(nominal_l, row["center"])
        reproj_r = project(nominal_r, row["center"])
        title = (f"{label}, seed {row['seed']}: error {row['error_m']*1000:.1f} mm, "
                 f"radius {row['radius_m']*1000:.1f} mm")
        draw_frame(axis_pair[0], row["uv_left"], reproj_l, "left synthetic overlay — " + title)
        draw_frame(axis_pair[1], row["uv_right"], reproj_r, "right synthetic overlay — " + title)
    fig.suptitle("Inspectable detection/reprojection evidence (synthetic benchmark frames)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "representative_overlays.png", dpi=170)
    plt.close(fig)


def plot_worst_case_geometry(rows):
    row = max(rows, key=lambda r: r["error_m"])
    nominal_l, nominal_r = nominal_side_cameras()
    actual_l = perturb_camera(nominal_l, row["actual_left_translation"], row["actual_left_rotation"])
    actual_r = perturb_camera(nominal_r, row["actual_right_translation"], row["actual_right_rotation"])
    truth = row["truth"]
    center = row["center"]
    radius = row["radius_m"]

    def ray_points(camera, uv, length=0.9):
        direction = pixel_ray(camera, uv)
        return np.vstack([camera.position, camera.position + length * direction])

    rays = {
        "nominal left": ray_points(nominal_l, row["uv_left"]),
        "actual left": ray_points(actual_l, row["uv_left"]),
        "nominal right": ray_points(nominal_r, row["uv_right"]),
        "actual right": ray_points(actual_r, row["uv_right"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    styles = {"nominal left": ("#7570b3", "--"), "actual left": ("#1b9e77", "-"),
              "nominal right": ("#e7298a", "--"), "actual right": ("#d95f02", "-")}
    dims = [(0, 1, "x", "y"), (0, 2, "x", "z")]
    for ax, (a, b, aname, bname) in zip(axes, dims):
        for name, points in rays.items():
            color, linestyle = styles[name]
            ax.plot(points[:, a] * 1000, points[:, b] * 1000, linestyle, color=color, linewidth=1.4, label=name)
        ax.plot(truth[a] * 1000, truth[b] * 1000, "k+", markersize=11, markeredgewidth=2.5, label="simulated truth")
        ax.plot(center[a] * 1000, center[b] * 1000, "o", color="#48a9ff", markersize=7, label="coarse center")
        if b == 1:
            ax.add_patch(plt.Circle((center[a] * 1000, center[b] * 1000), radius * 1000,
                                    color="#48a9ff", alpha=0.14, label="XY envelope"))
        for camera, marker, label in [(nominal_l, "s", "nominal cameras"), (nominal_r, "s", None),
                                      (actual_l, "^", "actual jittered cameras"), (actual_r, "^", None)]:
            ax.plot(camera.position[a] * 1000, camera.position[b] * 1000, marker, color="black", markersize=5, label=label)
        ax.set_xlabel(f"workspace {aname} (mm)")
        ax.set_ylabel(f"workspace {bname} (mm)")
        ax.grid(alpha=0.25)
        ax.set_aspect("equal")
    axes[0].set_title("Top-down ray geometry, worst case")
    axes[1].set_title("Side XZ ray geometry, worst case")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(
        f"Seed {row['seed']}: center error {row['error_m']*1000:.1f} mm inside {row['radius_m']*1000:.1f} mm envelope",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(OUT / "worst_case_geometry.png", dpi=170)
    plt.close(fig)


def write_log(rows, summary):
    lines = [
        "side-camera jitter benchmark",
        "seeds: 500-619 (final seeds 9000-9019 intentionally unused)",
        "model: bounded ±15 mm/axis translation and ±1.5 deg/axis rotation camera perturbations, ±0.7 px detection noise",
        f"cases: {summary['cases']}",
        f"envelope containment: {summary['envelope_contained_cases']}/{summary['cases']} = {summary['envelope_containment_rate']:.3f}",
        f"naive fixed-extrinsic acquisition within 20 mm: {summary['naive_fixed_extrinsic_acquired_cases']}/{summary['cases']} = {summary['naive_fixed_extrinsic_acquisition_rate_20mm']:.3f}",
        f"center error mean/p95/max mm: {summary['center_error_m']['mean']*1000:.1f}/{summary['center_error_m']['p95']*1000:.1f}/{summary['center_error_m']['max']*1000:.1f}",
        f"radius mean/p95/max mm: {summary['envelope_radius_m']['mean']*1000:.1f}/{summary['envelope_radius_m']['p95']*1000:.1f}/{summary['envelope_radius_m']['max']*1000:.1f}",
        f"coarse_find runtime mean/p95/max ms: {summary['coarse_find_runtime_ms']['mean']:.2f}/{summary['coarse_find_runtime_ms']['p95']:.2f}/{summary['coarse_find_runtime_ms']['max']:.2f}",
        "artifacts: jitter_benchmark.png, representative_overlays.png, worst_case_geometry.png, metrics.json, metrics.csv",
    ]
    (OUT / "benchmark.log").write_text("\n".join(lines) + "\n")


def main():
    rows = run_cases()
    summary = write_metrics(rows)
    plot_summary(rows, summary)
    plot_representative_frames(rows)
    plot_worst_case_geometry(rows)
    write_log(rows, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
