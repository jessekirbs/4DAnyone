# Running on RunPod

Working notes for running `inference.py` on a rented RunPod GPU, written 2026-10-23.
**Status: working** (verified 2026-10-24 on an RTX 6000 Ada 48 GB pod; see
[First run](#first-run-2026-10-24)). Setup with 4DGS was redone on 2026-12-13 on an RTX PRO 6000
Blackwell 96 GB pod with a Network Volume; 4DGS training on it is not yet verified.

## Why RunPod

Inference doesn't work on the local machine (RTX 4090 under WSL2). WSL leaves only 22.45 GiB
of VRAM free, generation needs about 22.18 GB plus fragmentation headroom, and the overflow
spills into system RAM, where generation stalls for hours. Full details are in
[wsl-gpu-notes.md](wsl-gpu-notes.md). On native Linux the same 4090 is expected to work; see
the benchmark in [inference_performance.md](inference_performance.md).

## Pod settings

| | |
|---|---|
| GPU | 48 GB card preferred (L40S, RTX 6000 Ada, A6000, RTX PRO 6000 Blackwell); 4090 / 5090 also fine |
| CUDA | filter for **12.8 or newer** (torch 2.8 wheels in `requirements.txt` are cu128) |
| Template | official "Runpod PyTorch" whose image has **CUDA 12.x `nvcc`** (check `nvcc --version`); the venv installs its own torch |
| Storage | a **Network Volume** of about 100 GB (preferred), or a volume disk of about 80 GB, at `/workspace` (models 21 GB, venv about 10 GB, outputs) |
| Access | Edit Template: **SSH terminal access** on and **22** under exposed TCP ports; your public key added under Settings → SSH Public Keys *before* deploying |

Only `/workspace` survives a pod restart; `~/.bashrc`, apt packages and `uv` (in `~/.local`) don't,
so rerun the first three blocks of [Setup](#setup) after a restart. A Network Volume also survives
terminating the pod, but is tied to one region: create it under Storage, then deploy the pod from it
so the GPU is in the same datacenter. Terminating a pod without one deletes all results (that's how
the October results were lost).

The 4DGS step compiles CUDA code (gsplat and `fdanyone/reconstruction/kernels.py`) with the image's
`nvcc`, and torch refuses to build when its major version differs from torch's CUDA 12.8. The default
template offered on 2026-12-13 said "CUDA 13.2", but the deployed image still had `nvcc` 12.8, so check
on the pod. If it reports 13.x, install `cuda-toolkit-12-8` from NVIDIA's apt repository and set
`CUDA_HOME=/usr/local/cuda-12.8` with its `bin` first on `PATH`.

Creating a Network Volume once kept failing with "Volume not found, it may have been deleted" right
after it said it was created. The cause wasn't confirmed; a low account balance is the first thing
to check, since Runpod terminates volumes it can't bill.

The dev container (`.devcontainer/`) isn't used on the pod. Its outbound firewall is for local
development and isn't needed here.

`nvidia-smi` on the pod may report a newer CUDA version (13.2 on the first run). That is the
newest version the driver supports, not the one in use; the cu128 torch wheels run fine on it.

### SSH troubleshooting

- **Asks for a root password:** the key wasn't accepted, and there is no password to enter. On the
  first run `~/.ssh/authorized_keys` contained the literal word `null`, because the key hadn't been
  saved under Settings → SSH Public Keys when the pod started. Fix it from the web terminal with
  `echo '<full ssh-ed25519 line>' > ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys`
  (pasting there needs Ctrl+Shift+V), or save the key in Settings and restart the pod.
- **`kex_exchange_identification: Connection reset`:** `sshd` isn't up yet or the port is stale.
  After a restart the IP and port change, so copy the command from the Connect tab again.
- From Windows PowerShell, pass the key explicitly:
  `ssh root@<ip> -p <port> -i $env:USERPROFILE\.ssh\id_ed25519`.
- Use the Connect tab's "SSH over exposed TCP" command (`root@<ip> -p <port>`), not the
  `ssh.runpod.io` proxy one: the proxy gives a shell but doesn't support `scp`.
- **`bash: line 1: .SMPLX_NEUTRAL.npz: command not found`** when uploading: the line started with
  `ssh` instead of `scp`, so the pod tried to run the file name as a command. Uploads use `scp` with
  a capital `-P <port>` (same number as `ssh -p`) and `root@<ip>:<folder>` with a colon.

## Setup

Check the pod first: GPU, `nvcc` (must be 12.x, see above) and free space.

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version | tail -2
df -h /workspace
```

```bash
apt-get update && apt-get install -y ffmpeg git-lfs libgl1 libglib2.0-0 python3.11-tk tmux
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env

# TORCH_CUDA_ARCH_LIST matches the GPU: 8.9 Ada (RTX 6000 Ada, L40S, 4090), 8.6 A6000,
# 12.0 Blackwell (RTX PRO 6000 Blackwell, 5090), 9.0 H100, 8.0 A100.
cat >> ~/.bashrc <<'EOF'
export HF_HOME=/workspace/.cache/huggingface UV_CACHE_DIR=/workspace/.cache/uv
export TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions TORCH_CUDA_ARCH_LIST=12.0
EOF
source ~/.bashrc

cd /workspace
git clone -b merge-upstream-4dgs https://github.com/jessekirbs/4DAnyone.git
cd 4DAnyone
git submodule update --init third_party/GVHMR

uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-gui.txt
source .venv/bin/activate
uv pip install --python .venv/bin/python --no-build-isolation -r requirements-4dgs.txt

python scripts/download_model.py     # about 21 GB
python scripts/download_example.py
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_available())"
```

Run long steps inside `tmux new -s run` (reattach with `tmux attach -t run`); closing the SSH
window kills anything running in it. A reconnected shell needs
`cd /workspace/4DAnyone && source .venv/bin/activate` again.

The `requirements-4dgs.txt` line builds gsplat's CUDA kernels from source and prints nothing while
it does (expect 5 to 20 min; `nvcc`/`cicc` in `top` means it's working). Check that the kernels
run on this GPU; a wrong `TORCH_CUDA_ARCH_LIST` imports fine but fails here with
`no kernel image is available`:

```bash
python - <<'EOF'
import torch
from gsplat import rasterization
n, d = 1000, "cuda"
means = torch.randn(n, 3, device=d) * 0.5 + torch.tensor([0, 0, 3.0], device=d)
quats = torch.nn.functional.normalize(torch.randn(n, 4, device=d), dim=-1)
scales, opacities = torch.full((n, 3), 0.02, device=d), torch.full((n,), 0.8, device=d)
colors = torch.rand(n, 3, device=d)
viewmat = torch.eye(4, device=d)[None]
K = torch.tensor([[300.0, 0, 128], [0, 300.0, 128], [0, 0, 1]], device=d)[None]
img, alpha, _ = rasterization(means, quats, scales, opacities, colors, viewmat, K, 256, 256)
print("render ok", tuple(img.shape), "coverage", round(alpha.mean().item(), 3))
EOF
```

It printed `render ok (1, 256, 256, 3) coverage 0.253` on the Blackwell pod.

`python3.11-tk` is needed because GVHMR's `hmr4d/utils/body_model/body_model.py` has a stray
`from turtle import forward`, and `turtle` imports `tkinter`. Without it, GVHMR preprocessing
fails a few seconds in with `ModuleNotFoundError: No module named 'tkinter'`.

Put the `export HF_HOME=...` line in `~/.bashrc` on the pod, or later shells will download
the models again into the container disk.

### SMPL-X

SMPL-X is licensed separately, so copy `SMPLX_NEUTRAL.npz` (about 104 MB) from the local machine
instead of downloading it again. The local dev container keeps the repo in a Docker volume, so
Windows can't see `models/` directly: download the file first (VS Code Explorer → right-click →
Download, or `docker cp <container>:/workspaces/4DAnyone/models/body_models/smplx/SMPLX_NEUTRAL.npz .`),
or use the copy from the original SMPL-X download. Then, from PowerShell:

```powershell
ssh root@<ip> -p <port> -i $env:USERPROFILE\.ssh\id_ed25519 "mkdir -p /workspace/4DAnyone/models/body_models/smplx /workspace/4DAnyone/data/source/custom"
scp -P <port> -i $env:USERPROFILE\.ssh\id_ed25519 .\SMPLX_NEUTRAL.npz root@<ip>:/workspace/4DAnyone/models/body_models/smplx/
```

Then, on the pod:

```bash
python scripts/download_smplx.py     # finds the file and creates the GVHMR links
```

## Custom clip

Requirements are in the README's "Custom Data" section: one person, steady camera, 9:16 portrait,
1080p or more. The model uses 121 frames (4.0 s at 30 fps); `--start_time <s>` picks where they
start. Upload from PowerShell (the `mkdir` from the SMPL-X step also creates `data/source/custom`):

```powershell
scp -P <port> -i $env:USERPROFILE\.ssh\id_ed25519 .\<clip>.mp4 root@<ip>:/workspace/4DAnyone/data/source/custom/
```

Check it on the pod, then run inference in tmux:

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,duration \
  data/source/custom/<clip>.mp4

mkdir -p data/4danyone    # tee can't create the log otherwise
python inference.py --video_path data/source/custom/<clip>.mp4 \
  --output_dir data/4danyone/custom/<clip> --views_per_layer 24 \
  2>&1 | tee data/4danyone/<clip>.log
```

Before reconstructing, copy a couple of `videos/NN.mp4` to Windows with `scp` and check face
detail: softness already present there comes from generation, not from the splat.

## Test run

Same clip and settings as the WSL tests, so results are comparable:

```bash
python inference.py --video_path data/source/pexels/7017803-hd_1080_1920_30fps.mp4 \
  --output_dir outputs/runpod1 --views_per_layer 6 2>&1 | tee outputs/runpod1.log
```

- Don't set `PYTORCH_CUDA_ALLOC_CONF`. The `expandable_segments:False` workaround only matters
  under WSL; on native Linux the default (expandable segments on for 24 GB-class GPUs) is what
  the benchmark used.
- Generation should get past `Generate 6 target views: 0/4` within a few minutes. If it sits
  there, watch `nvidia-smi` for VRAM and utilisation.
- Timings and peak memory are written to `outputs/runpod1/metadata.json`; compare them with
  [inference_performance.md](inference_performance.md).
- If `download_example.py` didn't fetch the clip, copy it over with `runpodctl send`.

## First run (2026-10-24)

RTX 6000 Ada 48 GB, driver 595.91.07 (CUDA 13.2), US-WA-1, with the test command above. Results
are in `outputs/runpod1` and the log is in `outputs/runpod1.log`.

| | Runpod (RTX 6000 Ada) | Benchmark (RTX 4090, native Linux) |
|---|---:|---:|
| Generation, 4 steps, SDPA | 2.8 min (about 42 s/step) | 2.71 min |
| Peak CUDA allocated | 21.91 GB | 22.18 GB |
| Peak CUDA reserved | 33.32 GB | — |
| Whole pipeline | 8.2 min | — |

- Preprocessing and skeleton loading took about 2 min before generation started. Writing the six
  target cameras took about 2.5 min after it finished.
- Peak reserved (33.3 GB) isn't the job's real requirement: on a 48 GB card the allocator caches
  freely, and `inference.py` only enables its low-memory settings on 24 GB-class GPUs. Peak
  allocated is the figure to compare, and it matches the benchmark.
- The benchmark used a different clip (2785536), so the times are only roughly comparable.

## Results and the GUI

```bash
# pod
cd outputs && tar czf runpod1.tgz runpod1 && runpodctl send runpod1.tgz
```

For the GUI, run `python app.py --output_dir outputs/runpod1 --server_port 7860` on the pod,
then forward the port from the local machine:
`ssh -N -L 7860:127.0.0.1:7860 root@<ip> -p <port>`.

## Cost

Stop the pod when idle; a stopped pod still bills for its volume. Terminate it to stop all
charges, which also deletes the volume unless it's a Network Volume.

## Claude Code on the pod (optional)

To get help on the pod itself, install Claude Code there and point it at this file:

```bash
curl -fsSL https://claude.ai/install.sh | bash
cd /workspace/4DAnyone && claude
```

Sign in when prompted. The pod session doesn't share history with the local one, so start by
asking it to read `docs/runpod.md` and `docs/wsl-gpu-notes.md`.

## Runpod agent plugin (not used)

Runpod's agent guide (https://agents.runpod.io/) installs a Claude Code plugin plus the hosted
MCP server `mcp.runpod.io` (OAuth sign-in, no API key stored). It manages pods (create, stop,
list, costs) but can't run commands inside a pod. Skipped for now in favour of the manual steps
above. Using it from the dev container would need `mcp.runpod.io` added to
`.devcontainer/allowed-domains.txt`.
