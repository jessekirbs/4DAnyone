# Progress

Status, results and next steps. Newest first within each section. Code changes are in git history.

## Current status (2026-12-13)

- New pod: RTX PRO 6000 Blackwell 96 GB with a Network Volume in EUR-IS-1, set up from
  `merge-upstream-4dgs` per [runpod.md](runpod.md). gsplat built and renders (`TORCH_CUDA_ARCH_LIST=12.0`).
- Done: 24-view inference on `guitar_test_1.mp4` (1440×2560, 30 fps, 5.03 s). Generated faces are
  sharp, but the profile doesn't quite match the real person.
- Done: 4DGS smoke test (`--steps 2000`) works end to end. Shape good, very blurry, as expected that early.
- Done: sparse-view inference `guitar_sparse` (source `guitar_test_1` plus 4 synchronized angles,
  `guitar_test_2`–`5`). Profile identity visibly better than without references.
- Done: full 4DGS (100,000 steps) on `guitar_sparse`, output `data/4dgs/custom/guitar_sparse`
  (`checkpoints/latest.npz`, `render/rgb.mp4`). Visual review pending.
- Upstream was merged on 2026-12-12 into `merge-upstream-4dgs`: native 4DGS (`reconstruct.py`,
  [4dgs.md](4dgs.md)), a browser viewer, the `data/4danyone/` result path and sparse-view input.
- The October pod was terminated, which deleted all its outputs.

## Next steps

### Pod track

1. Create a pod with a **Network Volume** (about 100 GB) so results survive termination.
2. Follow [runpod.md](runpod.md), but clone `merge-upstream-4dgs` instead of `add-devcontainer`,
   and also run `pip install --no-build-isolation -r requirements-4dgs.txt`. gsplat compiles CUDA
   code; the `PATH`/ninja and `TORCH_CUDA_ARCH_LIST` notes in [nerfstudio.md](nerfstudio.md) may apply.
3. Re-run 24-view inference on `7017803-hd_1080_1920_30fps.mp4` (about 33 min).
4. 4DGS smoke test with `--steps 2000`, then a full run (default 100,000 steps) with `--resume False`.
   Check it in the viewer (`reconstruct.py view`, port 7861, SSH tunnel).
5. Guitarist clip: needs the original camera file re-uploaded, then 48-view inference and 4DGS.

### Unity track

1. Test with an upstream example model (`pexels-fashion.npz`, linked from [4dgs.md](4dgs.md)).
2. `.npz` → per-frame static `.ply` exporter, for a quick preview with existing splat plugins.
3. Real playback: extend aras-p's UnityGaussianSplatting with a compute pass that turns each 4D
   Gaussian into a 3D one at time t before its sort step, plus an `.npz` importer.

## Open questions

- **Soft faces in splats.** Most likely the generation step, not SuperSplat: views are 704×1280
  with the person filling about 80% of the height, and diffusion-generated views disagree on fine
  detail. Check the generated multi-view videos before splatting. A tighter framing (e.g. waist-up)
  should help.
- **Paper quality.** The paper's 4DGS results use FreeTimeGS; upstream's `reconstruct.py` is based on
  Fudan 4DGS + EasyVolcap and says it doesn't match yet. Check whether FreeTimeGS code is public
  if `reconstruct.py` falls short.

## Decisions

- 2026-12-13: Use sparse-view reference videos for identity instead of a LoRA (no generator training
  code is released). Wan 3.0 can't replace the base model: it's API-only, and 4DAnyone is a
  Wan2.2 5B fine-tune that would need retraining by upstream.
- 2026-12-12: Use upstream's `reconstruct.py` for 4DGS (dropped the earlier hustvl/4DGaussians idea,
  which predated upstream's release). Unity over Unreal for playback.
- 2026-10-24: Run all GPU work on Runpod; local WSL inference is parked.

## Results log

| Date | Run | Hardware | Result |
|---|---|---|---|
| 2026-12-13 | guitar_sparse, full 4DGS, 100,000 steps | RTX PRO 6000 Blackwell | 6,430 s (1 h 47 min), 463,433 Gaussians, SH degree 3, peak 19.6 GB, final L1 about 0.011–0.014. |
| 2026-12-13 | guitar_sparse: guitar_test_1 + 4 reference angles, 24 views, inference | RTX PRO 6000 Blackwell | 24.2 min, peak allocated 21.9 GB. Profile identity better than guitar_test_1. |
| 2026-12-13 | guitar_test_1, 4DGS smoke test, 2,000 steps | RTX PRO 6000 Blackwell | 111 s (about 56 ms/step), 285,453 Gaussians, peak 1.5 GB. Orbit render: good shape, blurry face. |
| 2026-12-13 | guitar_test_1 (new clip), 24 views, inference | RTX PRO 6000 Blackwell | Generated views sharp, including faces; profile identity off. |
| 2026-10-24 | Guitarist clip (user's footage), 48 views + 3DGS | RTX 6000 Ada | 60 min inference, 14.5 min splat training. Looked good overall, face soft. Lost with the pod. |
| 2026-10-24 | 7017803, 24 views, frame 0, splatfacto-perceptual | RTX 6000 Ada | 33 min inference, about 15 min training, 111,057 Gaussians. Details in [nerfstudio.md](nerfstudio.md). Lost with the pod. |
| 2026-10-24 | 7017803, 6 views, inference only | RTX 6000 Ada | Generation 2.8 min, whole pipeline 8.2 min, peak allocated 21.91 GB. Details in [runpod.md](runpod.md). |
| 2026-10-23 | 7017803, inference | RTX 4090, WSL2 | Pose crash fixed; generation stalls (VRAM). See [wsl-gpu-notes.md](wsl-gpu-notes.md). |
