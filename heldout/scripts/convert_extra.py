"""Convert extra SimReady Hardware packages (nylon variant) into a pack-local part manifest for rc_engine.

Usage: python convert_extra.py DL_DIR OUT_DIR
Frames follow engine/rc_engine/assets/fasteners/VENDORED.md: bolt along +X, head at +X, origin mid full
length, head flats facing ±z; nut/washer Z up about the centre, nut flats facing ±x.
"""
import json
import math
import sys
from pathlib import Path

import fast_simplification
import numpy as np
from pxr import Usd, UsdGeom

REV = "827f45cdffe63ae699351fdba58c50de73e4d40a"
BUDGET = {"bolt": 6000, "nut": 2500, "washer": 1008}


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


ROT_Y90 = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])  # +Z -> +X


def read_visual(usd_path):
    stage = Usd.Stage.Open(str(usd_path))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.GetName() == "visual":
            m = UsdGeom.Mesh(prim)
            pts = np.array(m.GetPointsAttr().Get(), dtype=float)
            counts = np.array(m.GetFaceVertexCountsAttr().Get())
            idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            tris, o = [], 0
            for c in counts:
                for k in range(1, c - 1):
                    tris.append((idx[o], idx[o + k], idx[o + k + 1]))
                o += c
            return pts, np.array(tris, dtype=np.int64)
    raise ValueError(f"no visual mesh in {usd_path}")


def write_obj(path, verts, faces, header):
    with open(path, "w") as f:
        f.write(f"# {header}\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in faces:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def hull_faces(verts):
    from scipy.spatial import ConvexHull
    h = ConvexHull(verts)
    faces = []
    c = verts.mean(0)
    for s in h.simplices:
        a, b, d = verts[s]
        if np.dot(np.cross(b - a, d - a), a - c) < 0:
            s = s[[0, 2, 1]]
        faces.append(s)
    return np.array(faces)


def convert(pkg: Path, out: Path):
    sidecar = json.loads(next(pkg.glob("simready_usd/*_nylon.json")).read_text())
    p = sidecar["part"]
    kind = p["kind"]
    stem = pkg.name.removesuffix("_nylon")
    pts, tris = read_visual(next(pkg.glob("simready_usd/geometry/*.usdc")))
    if kind == "bolt":
        d, L, k, s = p["diameter_mm"] / 1e3, p["length_mm"] / 1e3, (p["height_mm"] - p["length_mm"]) / 1e3, p["flats_mm"] / 1e3
        mid = 0.5 * (k - L)  # source: head z in [0, k], shank down to -L
        R = ROT_Y90 @ rot_z(math.pi / 2)  # flats ±y -> ±x -> ±z
        offset = np.array([0, 0, mid])
        kit_id = f"bolt_m{int(p['diameter_mm'])}x{int(round(L * 1e3))}"
        dims = {"diameter": d, "length": L, "head_height": k, "across_flats": s}
        colliders = [
            {"shape": "cylinder", "name": "head", "radius": s / 2, "half_height": k / 2, "pos": [L / 2, 0, 0], "axis": [1, 0, 0]},
            {"shape": "cylinder", "name": "shank", "radius": d / 2, "half_height": L / 2, "pos": [-k / 2, 0, 0], "axis": [1, 0, 0]}]
    elif kind == "nut":
        s, h = p["flats_mm"] / 1e3, p["height_mm"] / 1e3
        R, offset = rot_z(math.pi / 2), np.array([0, 0, h / 2])  # flats ±y -> ±x
        kit_id = f"nut_m{int(p['diameter_mm'])}"
        dims = {"across_flats": s, "thickness": h, "hole": p["diameter_mm"] / 1e3}
        colliders = [{"shape": "cylinder", "name": "body", "radius": s / 2, "half_height": h / 2, "pos": [0, 0, 0], "axis": [0, 0, 1]}]
    else:
        ID, OD, t = p["bore_mm"] / 1e3, p["outside_mm"] / 1e3, p["height_mm"] / 1e3
        R, offset = np.eye(3), np.array([0, 0, t / 2])
        kit_id = f"washer_m{int(p['diameter_mm'])}"
        dims = {"inner_diameter": ID, "outer_diameter": OD, "thickness": t}
        colliders = [{"shape": "cylinder", "name": "body", "radius": OD / 2, "half_height": t / 2, "pos": [0, 0, 0], "axis": [0, 0, 1]}]

    full = (pts - offset) @ R.T
    budget = BUDGET[kind]
    if len(tris) > budget:
        v, f = fast_simplification.simplify(full.astype(np.float32), tris.astype(np.int32), target_reduction=1 - budget / len(tris))
        v = v.astype(float)
    else:
        v, f = full, tris
    lo, hi = full.min(0), full.max(0)
    v = np.clip(v, lo, hi)
    header = f"{kit_id}: {stem} visual, SimReady Hardware (CC-BY-4.0) @ {REV[:12]}, {len(tris)} -> {len(f)} triangles; metres, simulator body frame"
    write_obj(out / f"{kit_id}.obj", v, f, header)

    entry = {"file": f"{kit_id}.obj", "kind": kind, **dims, "size": f"M{int(p['diameter_mm'])}",
             "standard": p["standard"], "source": stem, "triangles": int(len(f)), "source_triangles": int(len(tris))}
    if kind == "nut":
        s, h = dims["across_flats"], dims["thickness"]
        r = np.hypot(full[:, 0], full[:, 1])
        r_b = r[full[:, 2] > h / 2 - 1e-4].max()
        z_c = np.abs(full[r > 0.985 * s / math.sqrt(3), 2]).max()
        hv = []
        for z in (-h / 2, h / 2):
            hv += [[r_b * math.cos(2 * math.pi * i / 24), r_b * math.sin(2 * math.pi * i / 24), z] for i in range(24)]
        for z in (-z_c, z_c):
            hv += [[s / math.sqrt(3) * math.cos(math.pi / 6 + i * math.pi / 3), s / math.sqrt(3) * math.sin(math.pi / 6 + i * math.pi / 3), z] for i in range(6)]
        hv = np.array(hv)
        write_obj(out / f"{kit_id}_hull.obj", hv, hull_faces(hv), f"{kit_id} collision hull (bearing 24-gon + hex corners)")
        entry.update(collision_mesh=f"{kit_id}_hull.obj", hull_vertices=len(hv))
    # Mass properties from the sidecar (source frame) moved into the body frame, per unit density.
    rho = float(sidecar["density_kg_m3"])
    w, x, y, z = sidecar["principal_axes_wxyz"]
    Q = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    I = Q @ np.diag(sidecar["principal_inertia_kg_m2"]) @ Q.T
    Ib = R @ I @ R.T / rho
    com = R @ (np.array(sidecar["center_of_mass_m"]) - offset)
    entry.update(volume_m3=sidecar["volume_m3"], com=[round(c, 9) for c in com.tolist()],
                 inertia_per_density=[Ib[0, 0], Ib[1, 1], Ib[2, 2], Ib[0, 1], Ib[0, 2], Ib[1, 2]], colliders=colliders)
    return entry


def main():
    dl, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    parts = [convert(pkg, out) for pkg in sorted((dl / "packages").iterdir())]
    manifest = {"units": "metres",
                "source": {"dataset": "https://huggingface.co/datasets/projectsim/simready-hardware", "revision": REV,
                           "license": "CC-BY-4.0", "converter": "com-guys/heldout/scripts/convert_extra.py"},
                "note": "Extra SimReady Hardware parts for mock task packs. Attribution: 'SimReady Hardware' by projectsim, CC-BY-4.0.",
                "parts": parts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for e in parts:
        print(e["file"], e["kind"], e["triangles"])


if __name__ == "__main__":
    main()
