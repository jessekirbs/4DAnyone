"""Render a few training cameras at one timestamp from a 4DGS .npz model.

Quicker than `reconstruct.py render --trajectory dataset` (which renders every camera at every
timestamp) when comparing models, e.g. before and after `clean_4dgs.py`.

    python tools/render_frames.py data/guitar_sparse.npz --cameras 6 18 --frame 60 --out data/review/frames
"""

import argparse
import sys
from pathlib import Path

import cv2
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdanyone.reconstruction.checkpoint import load_render_model, render_config
from fdanyone.reconstruction.losses import composite
from fdanyone.reconstruction.rasterizer import Camera, render


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 6, 12, 18])
    parser.add_argument("--frame", type=int, default=60, help="timestamp index, 0 to 120")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--background", choices=("black", "white", "gray"), default="black")
    args = parser.parse_args()

    payload, model = load_render_model(args.model, "cuda")
    config = render_config(payload["config"])
    model.eval()
    color = torch.full((3, 1, 1), {"black": 0.0, "white": 1.0, "gray": 0.5}[args.background], device="cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    for index in args.cameras:
        camera = Camera(
            payload["cameras"][index],
            "cuda",
            far=config["far"],
            image_scale=config["image_scale"],
            near=config["near"],
            space_scale=config["space_scale"],
        )
        rgb, alpha, _ = render(model, camera, payload["times"][args.frame], marginal_threshold=config["marginal_threshold"])
        image = composite(rgb, alpha, color).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        path = args.out / f"{args.model.stem}_cam{index:02d}_f{args.frame:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(path)


if __name__ == "__main__":
    main()
