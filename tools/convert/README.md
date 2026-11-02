# spconv: SHARP to LiteRT model bundle

Desktop tool for Phase 0a of [PLAN.md](../../PLAN.md). It converts Apple's SHARP checkpoint into four static-shape LiteRT stages, checks them against the original PyTorch model, and packs them into a model bundle for the phone.

> Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.
>
> The models this tool produces are **modified** (graph split, format conversion) and are for **research use only**. Weights and converted models never go into this repo (`.gitignore` blocks `*.pt` and `*.tflite`).

## Stages

| Stage | Calls | Inputs | Outputs |
|---|---|---|---|
| `patch_vit` | 35 (21 with `--no-overlap`) | patch `[1,3,384,384]` in [-1,1] | enc, lat0 (block 5), lat1 (block 11), each `[1,1024,24,24]` |
| `image_vit` | 1 | global view `[1,3,384,384]` | enc `[1,1024,24,24]` |
| `depth_decoder` | 1 | enc ×35, lat0 ×25, lat1 ×25, image enc | disparity `[1,2,1536,1536]`, features 256@768², 256@384², 512@192², 1024@96², 1024@48² |
| `gaussian_decoder` | 1 | image `[1,3,1536,1536]` in [0,1], disparity, `f_px/width`, the 5 features | deltas `[1,28,768,768]` (14 attributes × 2 layers) |

The glue between stages is in [`spconv/pipeline.py`](spconv/pipeline.py): resize, pyramid and patching before the stages, then compose and unproject after them. It stays in PyTorch, so it is bit-identical to ml-sharp, and it is the reference for the app's C++ port. Only the first 25 patches' lat0/lat1 are used; the app can drop the other 10.

## Setup (WSL)

LiteRT's converter has no Windows wheels, so use WSL (Ubuntu 24.04).

```bash
git clone --depth 1 https://github.com/apple/ml-sharp.git /mnt/e/Git/_ext/ml-sharp   # already done on this PC
sudo apt install python3.12-venv
bash /mnt/e/Git/pixel_spatial_live_wallpaper/tools/convert/setup_wsl.sh
source ~/venvs/spconv/bin/activate
```

WSL gets half the host RAM by default, about 7.5 GB on this PC, and `verify` needs about 9.5 GB at its peak. This PC now has `memory=12GB` under `[wsl2]` in `%UserProfile%\.wslconfig`. `verify` runs each LiteRT stage in its own process because the decoders alone peak at 5–7 GB on the CPU backend.

## Use

```bash
spconv download                                # about 2.4 GB into ~/.cache/spatial-wallpaper
spconv check-split -i photo.jpg --ply ref.ply  # staged PyTorch must match ml-sharp (max_abs ~0)
spconv export                                  # build/stages/*.tflite
spconv verify -i photo.jpg --ply lite.ply      # per-stage and end-to-end LiteRT vs PyTorch
spconv bundle                                  # bundles/sharp-fp32-gpu/ + manifest.json
```

`ref.ply` is also the desktop-generated scene for the Phase 0b renderer spike.

Push a bundle to the phone (PLAN.md §4.5):

```bash
adb push bundles/sharp-fp32-gpu /sdcard/Android/data/<app id>/files/models/
```

## Not done yet

- On-device timing and memory on the Pixel 9 GPU (needs the Android benchmark harness).
- W8A16 quantization and per-SoC AOT compilation (Tensor G5, Snapdragon).
- LPIPS against desktop renders (needs gsplat on CUDA).
