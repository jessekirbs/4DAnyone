# Progress

Status, results and next steps. Newest first within each section. Code changes are in git history.

## Current status (2026-12-12)

- Upstream merged on branch `merge-upstream-4dgs` (pushed to the fork). It adds native 4DGS
  (`reconstruct.py`, [4dgs.md](4dgs.md)), a browser viewer, the `data/4danyone/` result path and
  sparse-view input.
- **No Runpod pod or results exist.** The October pod was terminated, which deleted all its
  outputs. Only splat `.ply` files downloaded to Windows at the time may survive.
- Next: a new pod, then 4DGS on the 7017803 clip, in parallel with Unity playback work.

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

- 2026-12-12: Use upstream's `reconstruct.py` for 4DGS (dropped the earlier hustvl/4DGaussians idea,
  which predated upstream's release). Unity over Unreal for playback.
- 2026-10-24: Run all GPU work on Runpod; local WSL inference is parked.

## Results log

| Date | Run | Hardware | Result |
|---|---|---|---|
| 2026-10-24 | Guitarist clip (user's footage), 48 views + 3DGS | RTX 6000 Ada | 60 min inference, 14.5 min splat training. Looked good overall, face soft. Lost with the pod. |
| 2026-10-24 | 7017803, 24 views, frame 0, splatfacto-perceptual | RTX 6000 Ada | 33 min inference, about 15 min training, 111,057 Gaussians. Details in [nerfstudio.md](nerfstudio.md). Lost with the pod. |
| 2026-10-24 | 7017803, 6 views, inference only | RTX 6000 Ada | Generation 2.8 min, whole pipeline 8.2 min, peak allocated 21.91 GB. Details in [runpod.md](runpod.md). |
| 2026-10-23 | 7017803, inference | RTX 4090, WSL2 | Pose crash fixed; generation stalls (VRAM). See [wsl-gpu-notes.md](wsl-gpu-notes.md). |
