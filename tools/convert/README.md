# spconv: SHARP to LiteRT model bundle

Desktop tool for Phase 0a of [PLAN.md](../../PLAN.md). It converts Apple's SHARP checkpoint into five static-shape LiteRT stages that the LiteRT GPU delegate can compile, checks them against the original PyTorch model, and packs them into a model bundle for the phone.

> Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.
>
> The models this tool produces are **modified** (graph split, ViT rewritten in 4D form, format conversion, optionally fp16 weights) and are for **research use only**. Weights and converted models never go into this repo (`.gitignore` blocks `*.pt` and `*.tflite`).

## Stages

| Stage | Calls | Inputs | Outputs |
|---|---|---|---|
| `patch_vit` | 35 (21 with `--no-overlap`) | patch `[1,3,384,384]` in [-1,1] | enc, lat0 (block 5), lat1 (block 11), each `[1,1024,24,24]` |
| `image_vit` | 1 | global view `[1,3,384,384]` | enc `[1,1024,24,24]` |
| `depth_decoder` | 1 | enc ×35, lat0 ×25, lat1 ×25, image enc | decoder state 256@384², merged lat0 1024@96², features 256@384², 512@192², 1024@96², 1024@48² |
| `depth_tail` | 16 | one 208² window of the 768 grid: state crop 256@104², lat0 crop 1024@26² | disparity window `[1,2,416,416]` |
| `gaussian_decoder` | 1 | image `[1,3,1536,1536]` in [0,1], disparity, `f_px/width`, lat0 and the 4 features | deltas `[1,28,768,768]` (14 attributes × 2 layers) |

The glue between stages is in [`spconv/pipeline.py`](spconv/pipeline.py): resize, pyramid and patching before the stages; tile cropping and stitching around `depth_tail`; then compose and unproject. It stays in PyTorch, as the reference for the app's port. Compose and unproject are also exported as a sixth, weightless stage (`compose`, LiteRT CPU), which outputs metric Gaussians with composed covariances ready for `.spscene` packing. Only the first 25 patches' lat0/lat1 are used; the app can drop the other 10.

GPU-driven changes, all checked against ml-sharp with `check-split`:

- **4D ViT** ([`vit4d.py`](spconv/vit4d.py)): the GPU delegate rejects tensors above 4D and mis-lowers `Linear` on `[1, N, C]`. Tokens are kept as `[1, C, 1, N]` instead, so linears are 1×1 convs. This matches to float rounding.
- **Tiled depth tail**: the 768²/1536² end of the depth decoder ran out of the memory budget on the phone. `depth_tail` runs it on 192² tiles with an 8 px halo; windows are clamped inside the image, so border padding is unchanged. This is exact: identical output to the untiled split.
- **lat0 at 96²**: upsampling the block-5 latent to 768² is pointwise, so `depth_tail` and `gaussian_decoder` each do it themselves instead of passing a 288 MB tensor.

## Setup (WSL)

LiteRT's converter has no Windows wheels, so use WSL (Ubuntu 24.04).

```bash
# From the folder that holds this repository: ml-sharp goes next to it, in _ext/.
git clone --depth 1 https://github.com/apple/ml-sharp.git _ext/ml-sharp
sudo apt install python3.12-venv
bash pixel_spatial_live_wallpaper/tools/convert/setup_wsl.sh   # or pass the ml-sharp path
source ~/venvs/spconv/bin/activate
```

WSL gets half the host RAM by default, and `verify` needs about 9.5 GB at its peak: on a 16 GB PC, set `memory=12GB` under `[wsl2]` in `%UserProfile%\.wslconfig`. `verify` runs each LiteRT stage in its own process because the decoders alone peak at 5–7 GB on the CPU backend.

## Use

```bash
spconv download                                 # about 2.4 GB into ~/.cache/spatial-wallpaper
spconv check-split -i photo.jpg --ply ref.ply   # staged PyTorch vs ml-sharp
spconv memory                                   # liveness-based fp16 activation estimate per stage
spconv export                                   # build/stages/*.tflite (fp32 weights)
spconv fp16                                     # build/stages_fp16/*.tflite (fp16 weights, half size)
spconv verify -i photo.jpg --ply lite.ply       # per-stage and end-to-end LiteRT vs PyTorch
spconv bundle                                   # bundles/sharp-fp32-gpu/ + manifest.json
spconv bundle --stages build/stages_fp16 --out bundles/sharp-fp16-gpu --weights fp16
```

`ref.ply` is also the desktop-generated scene for the Phase 0b renderer spike.
`spconv scene --occlusion-threshold 4` packs it for the renderer and drops splats
whose contribution stays below 4/255 from every reachable eye (`spconv/prune.py`,
CUDA recommended; about 3.5 min for the default 5 x 5 eye grid on a GTX 1650 Ti).

## Regression test

[`tools/bench/regress.sh`](../bench/regress.sh) generates the reference photo on the
phone (twice; the warm run is timed) and runs `spconv regress` on the result. It
checks the header (splat count, depth quantiles, motion budget), the LPIPS of renders
at the centre eye and four eyes at ±½ of the motion budget against the desktop scene,
and the wall time. Any failed check exits non-zero. Run it after changing models, the
generation glue or the app's generation path. It needs `lpips` in the venv
(`uv pip install lpips`, extra `regress`) and the reference scene:

```bash
spconv check-split -i photo.jpg --ply build/ref.ply && spconv scene --out build/ref.spscene
spconv regress phone.spscene --result generate-teaser-fp16.json   # what regress.sh runs
```

To put a bundle on the phone and benchmark it, use [`tools/bench/run_bench.sh`](../bench/run_bench.sh). It installs the benchmark app, pushes only changed stage files, and runs each stage in a fresh process. The app must create its own folders under `Android/data`, so don't `adb push` a whole bundle directory by hand.

## Not done yet

- End-to-end generation from a real photo on the phone (the benchmark uses random inputs).
- LPIPS against desktop renders (needs gsplat on CUDA).
- W8A16 quantization and per-SoC AOT compilation (Tensor G5, Snapdragon).
