"""Extract an MT3-style object-relative trajectory from a verified episode tar.

The public dataset stores proprioception and actions, but not object poses.
For pick-and-place demonstrations, the palm pose at the close transition is
the source interaction frame and the palm pose at the open transition is the
target interaction frame.  This script prints compact source/target-relative
waypoints plus provenance for review before adding a template to policy/demos.py.

Usage:
    python tools/extract_mt3_demo.py path/to/episode.tar
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile

import numpy as np


def member_bytes(archive: tarfile.TarFile, name: str) -> bytes:
    stream = archive.extractfile(name)
    if stream is None:
        raise FileNotFoundError(name)
    return stream.read()


def load_npy(archive: tarfile.TarFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(member_bytes(archive, name)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("episode_tar")
    args = parser.parse_args()

    with tarfile.open(args.episode_tar) as archive:
        state = load_npy(archive, "state.npy")
        action = load_npy(archive, "action.npy")
        metadata = json.loads(member_bytes(archive, "metadata.json"))

    changes = np.flatnonzero(np.abs(np.diff(action[:, 6])) > 0.1) + 1
    if len(changes) < 2:
        raise SystemExit("expected close and release gripper transitions")
    close_i, release_i = map(int, changes[:2])
    source = state[close_i, 13:16]
    target = state[release_i, 13:16]
    sample_indices = sorted(
        {
            max(0, close_i - 20),
            max(0, close_i - 8),
            close_i,
            min(len(action) - 1, close_i + 12),
            min(len(action) - 1, close_i + 25),
            max(close_i + 1, release_i - 15),
            release_i,
            min(len(state) - 1, release_i + 10),
        }
    )

    waypoints = []
    for i in sample_indices:
        frame = "source" if i <= close_i + 25 else "target"
        origin = source if frame == "source" else target
        waypoints.append(
            {
                "step": i,
                "frame": frame,
                "offset_xyz": np.round(state[i, 13:16] - origin, 5).tolist(),
                "gripper": round(float(action[min(i, len(action) - 1), 6]), 4),
            }
        )
    print(
        json.dumps(
            {
                "provenance": {
                    "task": metadata["task"],
                    "seed": metadata["seed"],
                    "score": metadata["score"],
                    "success": metadata["success"],
                    "public_engine_commit": metadata.get("public_engine_commit"),
                    "teacher_sha256": metadata.get("teacher_sha256"),
                },
                "close_step": close_i,
                "release_step": release_i,
                "target_z_delta": round(float(target[2] - source[2]), 5),
                "waypoints": waypoints,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
