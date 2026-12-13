"""Clean stray colors and Gaussians from a trained 4DGS .npz model.

`--max_color_swing` is the main fix. On guitar_sparse, the green and magenta streaks were flat
Gaussians on the body whose view-dependent (spherical-harmonic) color swings to saturated extremes at
angles few training views constrain. It scales that view-dependent part down and keeps every Gaussian.

The removal filters measure shapes as rendered at a single moment: the time-conditioned 3D
covariance, not the raw 4D scale, which is stretched along each Gaussian's motion. Sizes are in
metres (model units times `space_scale`). On guitar_sparse the needle filters changed little and
`--max_isolation` opened holes, so all filters are off unless asked for.

    python tools/clean_4dgs.py data/guitar_sparse.npz data/guitar_sparse_clean.npz --max_color_swing 0.25
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdanyone.reconstruction.checkpoint import RENDER_DTYPES
from fdanyone.reconstruction.gaussian import C0, Gaussians, covariance4, sh_color


def color_swing(arrays, degree, directions=64):
    """Largest change from the base color over view directions on a Fibonacci sphere (0 to 1)."""
    dc = torch.from_numpy(arrays["dc"].astype(np.float32))
    coefficients = torch.cat((dc, torch.from_numpy(arrays["sh"].astype(np.float32))), 1)
    base = (dc[:, 0] * C0 + 0.5).clamp(0, 1)
    k = torch.arange(directions) + 0.5
    polar, azimuth = torch.acos(1 - 2 * k / directions), math.pi * (1 + 5**0.5) * k
    swing = torch.zeros(len(dc))
    for x, y, z in zip(torch.cos(azimuth) * torch.sin(polar), torch.sin(azimuth) * torch.sin(polar), torch.cos(polar)):
        color = sh_color(coefficients, torch.stack((x, y, z)).expand(len(dc), 3), degree)
        swing = torch.maximum(swing, (color - base).abs().amax(-1))
    return swing.numpy()


def measure(arrays, space_scale):
    tensor = lambda name: torch.from_numpy(arrays[name].astype(np.float32))
    spatial, _, _ = covariance4(tensor("scale"), tensor("time_scale"), tensor("left"), tensor("right"))
    # Standard deviations along the principal axes, largest first.
    axes = torch.linalg.eigvalsh(spatial).clamp_min(0).sqrt().numpy()[:, ::-1] * space_scale
    opacity = 1 / (1 + np.exp(-arrays["opacity"].astype(np.float64)[:, 0]))
    xyz = arrays["xyz"].astype(np.float64) * space_scale
    distances, _ = cKDTree(xyz).query(xyz, k=9)
    return dict(axes=axes, opacity=opacity, isolation=distances[:, 1:].mean(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--max_color_swing", type=float, default=None, help="scale view-dependent color down to at most this swing (0-1)"
    )
    parser.add_argument("--max_needle", type=float, default=None, help="drop if long axis / middle axis exceeds this")
    parser.add_argument("--max_size", type=float, default=None, help="drop if the long axis std dev exceeds this (m)")
    parser.add_argument("--min_opacity", type=float, default=None, help="drop if opacity is below this")
    parser.add_argument(
        "--max_isolation", type=float, default=None, help="drop if the mean distance to 8 neighbours exceeds this (m)"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}")

    with np.load(args.model, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = json.loads(arrays["metadata"].tobytes().decode("utf-8"))
    if args.max_color_swing is not None:
        # Repeat because clamping makes the swing sublinear in the coefficients.
        for _ in range(3):
            swing = color_swing(arrays, metadata["degree"])
            over = swing > args.max_color_swing
            if not over.any():
                break
            factor = np.ones(len(swing), np.float32)
            factor[over] = args.max_color_swing / swing[over]
            arrays["sh"] = (arrays["sh"].astype(np.float32) * factor[:, None, None]).astype(arrays["sh"].dtype)
            print(f"    color: {over.sum():>8,} ({over.mean():.2%}) view-dependent colors scaled down")
    stats = measure(arrays, metadata["config"]["space_scale"])
    axes = stats["axes"]

    tests = {
        "needle": None if args.max_needle is None else axes[:, 0] / np.maximum(axes[:, 1], 1e-12) > args.max_needle,
        "size": None if args.max_size is None else axes[:, 0] > args.max_size,
        "opacity": None if args.min_opacity is None else stats["opacity"] < args.min_opacity,
        "isolation": None if args.max_isolation is None else stats["isolation"] > args.max_isolation,
    }
    drop = np.zeros(len(axes), bool)
    for name, mask in tests.items():
        if mask is not None:
            print(f"{name:>9}: {mask.sum():>8,} ({mask.mean():.2%})")
            drop |= mask
    keep = ~drop
    print(f"  removed: {drop.sum():>8,} of {len(keep):,} ({drop.mean():.2%}), kept {keep.sum():,}")

    cleaned = {name: arrays[name][keep].astype(RENDER_DTYPES[name], copy=False) for name in Gaussians.names}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, metadata=arrays["metadata"], **cleaned)
    print(args.output)


if __name__ == "__main__":
    main()
