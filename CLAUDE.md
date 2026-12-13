# CLAUDE.md

Personal fork of [ant-research/4DAnyone](https://github.com/ant-research/4DAnyone): monocular video →
multi-view videos (`inference.py`) → 3DGS / 4DGS reconstruction. Current status and next steps are in
[docs/progress.md](docs/progress.md); read it first, and update it when a run finishes or a decision
is made.

## Repo and branches

- `origin` is the fork (`jessekirbs/4DAnyone`); `upstream` is `ant-research/4DAnyone`.
- Pull upstream changes with `git fetch upstream && git merge upstream/main` on a new branch,
  never straight onto a working branch.
- `add-devcontainer`: dev container, firewall and our docs. `merge-upstream-4dgs`: that work plus
  upstream's native 4DGS (`reconstruct.py`). New work branches from `merge-upstream-4dgs`.
- Our own files are `CLAUDE.md`, `.devcontainer/`, `tools/` and `docs/{progress,runpod,wsl-gpu-notes}.md`, plus a
  section in `docs/nerfstudio.md`. Keep other upstream files unchanged so merges stay clean.

## Where things run

- **Local dev container** (WSL2, RTX 4090): editing, git, docs. Inference doesn't work here
  (generation stalls on VRAM); see [docs/wsl-gpu-notes.md](docs/wsl-gpu-notes.md). It has a
  default-deny outbound firewall (`.devcontainer/allowed-domains.txt`).
- **Runpod**: all GPU work (inference, 3DGS, 4DGS). Setup and gotchas are in
  [docs/runpod.md](docs/runpod.md). The pod has no GitHub credentials: doc edits made there come
  back as diffs and get committed from the dev container.
- Only `/workspace` (or a Network Volume) survives on Runpod. Terminating a pod deletes its
  results, so download anything worth keeping.
- The user works from Windows PowerShell. The repo lives in a Docker volume, so Windows can't see
  it directly: use VS Code Explorer → Download, or `docker cp`.

## Pipelines

- Inference: `inference.py`, results in `data/4danyone/<clip>/` (older runs used `data/fdanyone/`).
- 3DGS: Nerfstudio `splatfacto-perceptual`, see [docs/nerfstudio.md](docs/nerfstudio.md).
- 4DGS: `reconstruct.py`, see [docs/4dgs.md](docs/4dgs.md). Output is `checkpoints/latest.npz`
  (format `4dgs-render/1`, native 4D Gaussians conditioned on time).
- `tools/render_frames.py` renders chosen cameras at one timestamp from an `.npz`;
  `tools/clean_4dgs.py` caps view-dependent color and can filter Gaussians. Both run on the local
  4090 (`.venv` has gsplat; set `TORCH_CUDA_ARCH_LIST=8.9`).

## Conventions

- Record results (timings, view counts, GPU, what worked) in `docs/progress.md` or the matching
  doc. Git history covers code changes, so don't keep a separate change log.
- Commit messages: imperative subject, body explaining why.
