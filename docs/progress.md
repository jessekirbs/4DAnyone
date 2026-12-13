# Progress

Status, results and next steps. Newest first within each section. Code changes are in git history.

## Current status (2026-12-13)

- Pod terminated after the v2 run; everything is on the Network Volume (EUR-IS-1). A new pod needs
  only the apt, uv and `~/.bashrc` steps from [runpod.md](runpod.md).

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

### guitar_sparse 4DGS review (2026-12-13)

Bundle in `data/review/guitar_sparse/` (not committed). Findings:

- **Sharpness is lost in reconstruction, not generation.** Generated views (`view_06.png`) have a sharp
  face and hands; the 4DGS render at the same resolution (704×1280) is softer, most on hands and legs.
- **Training had plateaued.** L1 went 0.0154 (5–10k) → 0.0112 (70–75k) → 0.0114 (95–100k). More steps
  alone won't help much. Gaussians peaked at 607k around 45k steps, pruned to 463k.
- **Floaters:** thin green/magenta streaks around the legs and chair, mostly in side and back views.
- **The chair is inconsistent.** Hidden from the front, but the generated side and back views show its
  orange back and legs, so it ends up half-reconstructed. Dark jeans over a dark seat also make the
  masks uncertain there, which matches the semi-transparent, loose lower body.
- Generated back views invent detail (the guitar back is a flat orange slab).

Experiments to try, cheapest first. Only the `DEFAULTS` in `fdanyone/reconstruction/settings.py` are
CLI options; `FIXED` ones (`min_opacity`, `gradient_threshold`, densification and learning rates) need a
code edit, and `config.json` lists both kinds together.

1. Done: `reconstruct.py render --trajectory dataset` (frame index = camera × 121 + time). Even from its
   own training cameras the model is blurrier than the generated views: face-crop sharpness (variance
   of the Laplacian) 42 vs 106 for camera 06, 33 vs 77 for camera 18. So it underfits the training
   views; the blur is not only from novel viewpoints. Floaters (white spikes at the knee, green/purple
   streaks behind the chair) also appear at training cameras. Generated view 18 has a ghost of a second
   head behind the real one, which no single 3D model can match. Next: test whether more Gaussians
   (`gradient_threshold`) sharpen it; if not, cross-view disagreement is the limit.
2. Done: `guitar_sparse_v2` with `--mask_weight 0.8` (from 0.4) and `--perceptual_start_step 50000`
   (from 75000). **No visible improvement over v1.** Final L1 0.0113 vs 0.0115, face sharpness 38 vs 42
   (camera 06) and 32 vs 33 (camera 18), same knee spikes and chair streaks. It grew 630k Gaussians
   (peak 839k) vs 463k and took 7,768 s vs 6,430 s. Bundle in `data/review/v2/`, comparisons in
   `data/review/cmp3_*.jpg` (generated | v1 | v2).
   Takeaway: 36% more Gaussians gave no extra sharpness, which points to cross-view disagreement,
   not capacity, as the limit. That makes v3 (`gradient_threshold`) less promising than more views,
   better masks or cleaning floaters from the trained model.
3. Paused: v3 = v2 flags plus `gradient_threshold` 0.0002 → 0.0001 (more Gaussians). It needs a
   temporary `FIXED` edit: `sed -i 's/"gradient_threshold": 0.0002,/"gradient_threshold": 0.0001,/'
   fdanyone/reconstruction/settings.py`, then `git checkout` that file once training starts. Later:
   `min_opacity` 0.005 → 0.02 to prune floaters.
4. More views: 48 views over three pitch layers (`--views_per_layer 16 --layer_pitches '[-10,15,35]'`)
   to constrain the legs and chair from above and below.
4b. Done (2026-12-13), local cleanup of v1 with `tools/clean_4dgs.py`, checked with
   `tools/render_frames.py` on the local 4090 (gsplat now installed in the dev container's `.venv`;
   local renders match the pod's within 0.6/255). Findings:
   - The streaks are mostly flat Gaussians on the body whose view-dependent (SH) color swings to
     saturated extremes at angles few views constrain (e.g. rendered `[1.0, 0.0, 0.76]` with a dark base
     color). Needle and isolation filters didn't help; isolation opened holes.
   - `--max_color_swing 0.25` scales SH down on 4.4% of Gaussians: teal/magenta streaks mostly gone,
     bright stray pixels near the knee 214 → 33, face sharpness 30 → 28 (camera 18), image change
     0.6/255. `0.10` removes more but dulls the face (30 → 26).
   - The knee spikes stay visible as dim grey lines: their shape is also wrong, so color capping alone
     can't remove them. Training-side fixes (more views) are the likelier cure.
5. Consistent masks via `--masks` (person, guitar and chair, or without the chair), e.g. from SAM 2.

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
