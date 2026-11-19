# Spatial Wallpaper for Android — Research & Plan

Target: Android 16 (API 36) as targetSdk, **minSdk 35 (Android 15)**. **Pixel first** (Tensor G4/G5/G6); Snapdragon 8 Gen 2+ secondary. A live wallpaper that turns one photo into a 3D scene, generated **on the device**, which moves with the phone like iOS 26 Spatial Scenes.

**Primary test device: Pixel 9** (Tensor G4, Mali-G715 GPU, 12 GB RAM). No public NPU path, so on-device generation targets the **LiteRT GPU backend**; the renderer targets Mali/Vulkan first.

**Scope decision (settled):** personal, research-only, non-commercial project. Uses Apple's SHARP weights under the Apple ML Research Model License (option A, §3). Not distributed on Play Store; built and sideloaded.

Status: **Phase 0a: a photo becomes a scene entirely on the Pixel 9 in 34 s warm** (42 s before prefetching the later stages) (5 network stages on the GPU, a weightless `compose` stage on the CPU, Kotlin glue). Against the desktop reference it renders at LPIPS 0.003 at the centre eye and at most 0.018 at half the motion range. The remaining difference is sub-pixel parallax from fp16 GPU arithmetic, so the ViTs stay in fp16 (§4.2). In the per-stage benchmarks, loads total 14.6 s and compute 24.8 s. Every decoder stage stays under 2 GB. Loads were slow only when the app fell off the big CPU cores. A `mediaProcessing` foreground service with the screen off keeps them fast (about 7 s per ViT with ADPF). See §4.2. It also runs as a screen-off foreground service with ADPF in 44 s. **A minimal app** (pick a photo, generate on the phone, set as wallpaper) works on the Pixel 9. It fits each new scene to the screen on the phone in about 4 s (prune and crop to about 18% of the splats, 6.3 ms/frame) (§6). A second photo within a minute skips the `patch_vit` load (SHARP 37.4 → 29.4 s, §4.3). Not yet done: quantization. **Phase 0b started:** a Vulkan splat renderer draws the test scene on the Pixel 9 at 8.9 ms/frame (render scale 0.33, visually lossless). That's after compaction, oriented quads, 32 B splats, instanced strips, and pack-time occlusion pruning plus a screen crop (1.17M → 276k splats, 8.8 MB, 59 dB against the full scene). It is still above the 3 ms target. See §5.2. **Phase 1 started:** the wallpaper engine adds overscan from the depths at the image border, a render scale set from magnification, launcher page and zoom motion, and Material You colours (§5.3). It's running as the home-screen wallpaper on the Pixel 9. Facts marked **[code]** were checked in the `ml-sharp` source. Facts marked **[web]** come from secondary sources. **[est]** marks my own estimates, which Phase 0 has to measure.

---

## 0. TL;DR — the decisions that matter

1. **We use Apple's actual SHARP weights (research-only use).** The checkpoint (`sharp_2572gikvuh.pt`) is under the *Apple Machine Learning Research Model License*: non-commercial research only. That fits this project's scope. Our quantized or converted versions count as "Model Derivatives": they must be labelled as modified, carry the AMLR attribution notice, and must not be redistributed outside research use (§3).
2. **On-device generation is feasible.** A community port ([ML-Sharp-QNN](https://github.com/kjckangshifu/ML-Sharp-QNN)) already runs SHARP offline on a Snapdragon 8 Elite NPU, quantized to W8A16 (about 650 MB). It is heavy: about 600M parameters, and roughly 7 TMACs per photo [est], dominated by 36 ViT-L passes. It suits a one-off "generating…" step that takes seconds to tens of seconds, not real-time.
3. **SHARP's output has a structure we can exploit for rendering.** It is not a free-form splat cloud: it is an image-aligned 768×768 grid × 2 layers (1,179,648 Gaussians) [code], viewed by a camera that only moves a few centimetres and always looks at a fixed point. So we can **sort once at generation time instead of every frame**, and drop splats the camera can never see. Per-frame sorting is the main cost of mobile splat renderers.
4. **The `SceneGenerator` interface stays, but SHARP is the only generator we build.** That keeps the door open to experiments, such as a smaller student model or a classic layered-depth baseline for comparison, without designing around them now.
5. **Pixel NPU access is uneven across Tensor generations.** LiteRT's Tensor NPU path (Tensor ML SDK, beta) supports Tensor G5/G6 (Pixel 10/11) only. Pixel 9 and earlier (G4 and older) will run on the **GPU** via LiteRT. Snapdragon uses its NPU via LiteRT's Qualcomm dispatch or QNN directly (§4).

---

## 1. How Apple does it: SHARP, dissected from the source

### 1.1 Pipeline [code]

```
photo ──► EXIF focal length (35mm-equiv) → f_px
  │        fallback 30 mm; if <10 mm assume physical focal ×8.4
  ▼
bilinear resize to 1536×1536 (aspect NOT preserved, align_corners=True), RGB in [0,1] sRGB
  ▼
Depth Pro–style Sliding Pyramid Network encoder
  pyramid 1536 / 768 / 384
  5×5 patches @384 (25% overlap) + 3×3 @384 (50% overlap) + 1 = 35 patches
  → patch encoder: DINOv2-L/16 (24 layers, 1024-d, 16 heads), hooks at layers 5,11,17,23
  → image encoder: second DINOv2-L/16 on the 384 global view
  ▼
DPT depth decoder → 2-LAYER DISPARITY (head replicated: visible surface + occluded surface)
  depth = (f_px / width) / disparity       ← metric depth
  ▼
Initializer (stride 2 → 768×768 grid × 2 layers)
  layer depth = max-pooled disparity (nearest surface in each 2×2 block)
  base colour = 2×2 average of the image; base opacity = 0.5; base quaternion = identity
  base scale  = depth · 2·stride / width  (≈ one pixel footprint)
  depth normalised so min depth = 1 (global_scale undoes this at the end)
  ▼
Gaussian decoder (UNet/DPT, 128-d, GroupNorm), input = RGB + 2 disparity channels (dim_in=5)
  + Depth Pro encoder features → 32-d feature map
  ▼
Head: 14 deltas per layer per pixel: xy(2) z(1) scale(3) quat(4) rgb(3) opacity(1)
  ▼
Composer
  xy, z deltas scaled by 0.001 (small refinements); z in softplus-inverse-depth space
  scale ∈ [0, 10] × base (sigmoid); colour sigmoid in sRGB → converted to LINEAR RGB
  ▼
unproject NDC → metric camera space (OpenCV: x right, y down, z forward)
  ▼
1,179,648 Gaussians, SH degree 0 (no view-dependent colour)
```

### 1.2 Rendering and camera: the "feel" [code]

This part matters as much as the network for matching Apple's look:

- **Renderer:** gsplat, classic 3DGS rasterisation. It **blends in linear RGB, then converts to sRGB**, with a 2D low-pass `eps2d` and a black background. (`save_ply` converts colours to sRGB only for compatibility with third-party viewers. We should keep linear and blend linear.)
- **Camera model (`PinholeCameraModel`):** the eye moves in the z=0 plane, and the camera **always looks at a fixed focus point** at `max(2 m, 10th-percentile scene depth)`. That focus plane stays put while the foreground and background slide in opposite directions. This is the "portal / window" effect.
- **Motion budget:** maximum lateral eye offset = `0.08 × (image diagonal / f) × min_depth`. In other words, the nearest content moves at most **8% of the image diagonal** on screen. Maximum dolly = `0.15 × min_depth`. Their demo trajectories (`swipe`, `shake`, `rotate`, `rotate_forward`) all stay within this budget. For a wallpaper we'll likely use a gentler default and tune it.
- The 2-layer design is what fills **disocclusions**: layer 2 holds the surface hidden behind foreground edges, so moving the camera reveals plausible content instead of stretched pixels or holes. This is the main quality gap over simple depth-map parallax.

### 1.3 What the product feature adds [web]

iOS 26 Spatial Scenes (iPhone 12 and later) adds subject separation (the clock sits *behind* the subject, with "Adaptive Time"), motion-sensor-driven parallax, and a creation flow from the Photos share sheet and the Lock Screen editor. Reviewers say faces get little 3D sculpting. Whether the shipping iOS feature uses exactly this SHARP checkpoint is **not confirmed**. It is the closest public reference.

### 1.4 Cost profile [est]

| Part | Size | Compute per photo |
|---|---|---|
| Patch encoder ViT-L ×35 passes | ~304M params | ~6.7 TMAC |
| Image encoder ViT-L ×1 | ~304M params | ~0.2 TMAC |
| Depth decoder, Gaussian decoder, head | tens of M | high-res convs (768–1536²), memory-heavy |
| **Total** | **~600M+ params, ~2.4 GB FP32, ~650 MB W8A16** | **~7 TMAC** |

The no-overlap SPN mode (4×4+2×2+1 = 21 patches) cuts encoder cost by about 40%. The checkpoint was trained *with* overlap, so the quality cost has to be measured.

---

## 2. Android platform research

| Topic | Finding | Use |
|---|---|---|
| Live wallpaper API | Android 16 adds `WallpaperDescription` / `WallpaperInstance`, so one service can have **different content per instance** (home vs lock). The picker uses this metadata for presentation. | One service, per-instance scenes, API-36-gated |
| Pixel's own feature | "Cinematic" effect (Android 14 onward; in Android 16 it sits under Live effects next to Weather/Shape). Tensor-based subject/background split plus depth, moved with phone tilt. | Our baseline to beat, and the UX reference |
| NPU access | **LiteRT** NPU path covers Google Tensor (Tensor ML SDK *beta*, Pixel 10 / G5 and G6), Qualcomm and MediaTek. NNAPI is deprecated. Qualcomm QNN direct is proven for SHARP. **ExecuTorch** has QNN, MediaTek, Vulkan and XNNPACK backends. | Phase-0 bake-off |
| Pixel GPUs | Pixel 10 (G5) moved to an Imagination PowerVR GPU; Pixel 9 and earlier use Mali. | Test both; Vulkan compute portability matters |
| Splat rendering on mobile | Vulkan compute renderers exist (e.g. SplatKit-android, MCGS). Sorting dominates frame time (one report: 75% of the frame). Sort-free weighted-sum rendering is another route. | We avoid per-frame sort (§5) |
| Material 3 Expressive | `compose-material3` 1.4 stable has few Expressive APIs. **1.5.0 is in beta (Oct 2026)** and most Expressive components have graduated. | Build on 1.5.x |
| Platform UX | Android 16: edge-to-edge enforced, predictive back on by default, `Notification.ProgressStyle` (progress-centric notifications). Android 15+: `mediaProcessing` foreground-service type. | Use all of these |
| Model delivery | Not Play Store. Models are converted on a desktop and loaded onto the device (§4.5). | Keeps weights out of the APK |
| API 35 vs 36 | `WallpaperDescription`/`WallpaperInstance` and `Notification.ProgressStyle` are API 36 only. `mediaProcessing` foreground-service type and enforced edge-to-edge exist from API 35. | Gate the 36-only features with fallbacks (§5.1, §4.3) |

---

## 3. Licensing: the gating decision

| Component | License | Ship in a public app? |
|---|---|---|
| `ml-sharp` code | Apple Sample Code License (permissive, **no patent grant**) | Yes, with notice |
| SHARP weights | Apple ML Research Model License (research-only; derivatives inherit it) | **No** |
| Depth Pro weights | GitHub says sample-code license; HF tags conflict (`apple-ascl` vs `apple-amlr`), with an open discussion and no Apple answer | **Unclear**: get a written answer |
| DINOv2 | Apache-2.0 | Yes |
| Depth Anything 3: DA3-SMALL, DA3-BASE, DA3METRIC-LARGE, DA3MONO-LARGE | Apache-2.0 (other DA3 checkpoints are CC-BY-NC) | Yes |
| MoGe-2 | MIT [web] | Yes (verify) |
| UniDepth V2 | CC-BY-NC | No |

**Chosen: option A.** This is a personal, research-only build. Compliance checklist:
- Keep the APK and the repo free of weights; the model bundle stays on your own machines and devices.
- Ship `LICENSE_MODEL` text plus the required notice ("Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement") in the app's About screen and the conversion tool.
- Label converted models as modified (quantization, graph splitting).
- Don't use Apple's name or logos to promote the project.
- If the project's purpose ever changes (sharing builds publicly, commercial use), revisit B/C below first.

Options B and C are kept below for reference only; they're out of scope for now.

**Options:**

- **A. Research / personal build.** Use the SHARP architecture with Apple's weights.
- **B. Own weights, same architecture (shippable, high quality).** Reuse Apple's *code* and recipe, and train new weights:
  - Backbone: initialise the SPN with DINOv2-L (Apache), or with DA3METRIC-LARGE as the depth teacher/backbone. Depth Pro is an option only if its weight license is confirmed.
  - Training data is the hard part. It needs multi-view or 3D data with commercial-safe terms; many popular datasets (DL3DV, RealEstate10K-derived sets) don't qualify. The realistic route is **synthetic data**: render licensed or procedural 3D scenes from many cameras, plus permissively licensed captures.
  - Cost: GPU-weeks to GPU-months, plus an ML engineer. This is the true "moonshot".
  - We can also design it **mobile-first**: a smaller ViT (ViT-B or ViT-S, e.g. DA3-BASE/SMALL backbones), fewer patches, 1 MP splat grid. That gives 3–10× faster generation at some quality cost.
- **C. Classic pipeline (shippable now, lower quality).** Permissive metric depth (DA3-BASE, MoGe-2) → foreground/background split → inpaint the background layer (e.g. LaMa, Apache-2.0) → 2-layer textured mesh (layered depth image). This is roughly what Pixel Cinematic does. It is cheap to generate and very cheap to render.

**Decision:** A only.

---

## 4. On-device generation pipeline

### 4.1 Runtime strategy

**Primary: LiteRT** (`CompiledModel` API), because it's the one runtime that reaches the NPU on both Pixel (Tensor G5/G6) and Snapdragon, with GPU and CPU fallback from the same `.tflite` export.

| Device | Backend | Notes |
|---|---|---|
| Pixel 10/11 (Tensor G5/G6) | LiteRT, Tensor NPU | Needs AOT compile with the **Tensor ML SDK (beta; access must be requested)**. Fall back to GPU if an op isn't supported. |
| Pixel 8/9 (Tensor G3/G4) | LiteRT, GPU | No public NPU path. Expect slower generation (Phase 0 measures it). FP16. |
| Snapdragon 8 Gen 2+ | LiteRT Qualcomm NPU dispatch; QNN direct as backup | ML-Sharp-QNN already proves W8A16 on HTP. |
| Anything else | LiteRT CPU (XNNPACK) | Slow; for debugging. |

Export with `litert-torch` (formerly ai-edge-torch). **ExecuTorch** is the Phase-0 alternative if LiteRT conversion of DINOv2-L or the decoders fights us.

Phase-0 bake-off on the **Pixel 9**, comparing on the same device:
1. LiteRT GPU, FP16 (expected winner).
2. LiteRT CPU (XNNPACK) with dynamic-range int8 weights. The Tensor G4's big CPU cores might be competitive for some stages, and this sets the baseline.
3. ExecuTorch Vulkan, only if LiteRT GPU conversion fails for DINOv2-L or the decoders.

Pick by: runs correctly › total latency › peak memory (stay under about 3 GB so the system doesn't kill us) › fidelity against the desktop reference. Pixel 10 and Snapdragon NPU bundles stay in the design (the bundle manifest is per-SoC) but aren't built until there's hardware to test on.

**Pixel 9 levers if GPU generation is too slow** (the target is set in §4.4):
- Run the ViT one patch at a time (35 calls) with weights resident: steady memory, visible progress.
- Opt-in "fast" mode using the no-overlap SPN (21 patches, about 40% less encoder compute); measure the quality loss.
- Run the image-encoder ViT concurrently on the CPU while the GPU handles patches.
- Keep the composer and post-processing in C++ on the CPU; they're cheap.

### 4.2 Graph surgery (following the QNN port's lead)

Split the monolith into static-shape stages. Do the glue in C++, not inside the graph:

| Stage | Where | Notes |
|---|---|---|
| Decode, EXIF, crop, resize to 1536² | Kotlin/C++ | `ExifInterface` `FocalLengthIn35mmFilm`; Apple's 30 mm fallback |
| Pyramid and 35-patch split | C++ | |
| **Patch ViT** (batch 1, called 35×) | NPU, W8A16 | Static shape. Each call is one progress step, so progress is resumable |
| Image ViT ×1 | NPU, W8A16 | |
| Patch merge and SPN upsample/fuse | NPU or GPU | |
| Depth decoder, Gaussian decoder, head | NPU or GPU, split to fit NPU memory | High-res convs: watch the activation footprint |
| Composer and unprojection | C++ FP32 | softplus / inverse-depth math is precision-sensitive |
| Post-process for rendering (§5.2) | C++ | prune, sort, pack |

Quantization: W8A16 for the ViTs (FP16 fallback). Calibrate on about 200 representative phone photos. Accept a stage only if renders stay within an LPIPS budget of the FP32 desktop reference.

**As implemented in `tools/convert` (v0)** [code]: four LiteRT stages, `patch_vit` (×35), `image_vit`, `depth_decoder` (SPN merge, upsample and fuse, plus the DPT decoder and disparity head) and `gaussian_decoder` (initializer feature input, decoder and delta head). Findings from the source:
- The SPN merges block-5 and block-11 latents **only from the 25 full-resolution patches**, so the app keeps those for 25 calls and discards them for the other 10.
- The `depth_decoder` → `gaussian_decoder` hand-off is large: 5 feature maps, the biggest 256 × 768² (**600 MB fp32, 300 MB fp16**). If it hurts peak memory on the Pixel 9, fuse the two stages or split the feature map per tile.
- The pyramid downsamples (bilinear 0.5× and 0.25×, `align_corners=False`) are exact box filters, so they're trivial in C++.
- `ai-edge-litert` / `litert-torch` ship no Windows wheels, so the conversion tool runs in WSL.

**Desktop results (2026-11-02, teaser photo, litert-torch 0.10.0, torch 2.14.1)** [measured]:
- The staged PyTorch pipeline is **bit-identical** to ml-sharp (max abs diff 0.0 on every Gaussian field).
- Exported fp32 sizes: `patch_vit` 1.16 GB, `image_vit` 1.16 GB, `depth_decoder` 149 MB, `gaussian_decoder` 29 MB.
- LiteRT (CPU/XNNPACK) vs PyTorch: ViT and depth outputs agree to a relative error of about 4e-6. Deltas: about 5e-5 relative, max 0.11 in rare pixels. Final Gaussians: positions, colours and opacities within 3e-5 relative. Quaternions show a max diff of 1.414 (√2) but a mean of 8e-5. That's most likely the sign/axis ambiguity when ml-sharp's unproject re-derives rotations by SVD (it warns about reflections), not a real error. To confirm, compare covariance matrices instead.
- Desktop CPU (fp32, XNNPACK) peak memory per stage: `patch_vit` 3.2 GB, `depth_decoder` 6.8 GB, `gaussian_decoder` 5.3 GB. These numbers are inflated by fp32, XNNPACK's repacked copy of the weights, and its allocator. They are **not** a proxy for the phone.
- Graph-level estimate (`spconv memory`, fp16, liveness-based) [est]: `patch_vit` about 0.6 GB (weights 622 MB, activations 12 MB); `depth_decoder` about 1.45 GB (weights 75 MB, inputs 97 MB, peak activations 1.28 GB); `gaussian_decoder` about 1.05 GB (weights 15 MB, inputs 441 MB, activations 598 MB). With one stage resident at a time, the expected peak is **about 1.5 GB, under the 3 GB budget**. The peak is in `depth_decoder`'s last fusion level: four 256×768² tensors (288 MB each) are alive at once, and the disparity head then makes a 128×1536² tensor (576 MB). **Fallback if the Pixel 9 measures over budget:** tile that tail (convolutions only, no norms, so tiles with a small halo give exact results), for a peak of roughly 0.5 GB. The Gaussian decoder's heads use GroupNorm, which needs whole-image statistics, so tiling them would need two passes.
- Desktop timing: 113 s PyTorch, 248 s LiteRT CPU (dev PC, 12 WSL threads). Not representative of the phone.

**GPU compatibility changes** [code]: the LiteRT GPU delegate rejects tensors above 4D. It also lowers `Linear` on `[1, N, C]` with N as the batch, which fails to compile. Two changes fixed this:
- `spconv/vit4d.py` rewrites DINOv2 with tokens as `[1, C, 1, N]`: Linear becomes a 1×1 conv, LayerNorm reduces over channels, and attention stays 4D. Weights are shared.
- `gaussian_decoder` concatenates the two head convs instead of going through 5D, which gives identical results.

The staged pipeline now matches ml-sharp to float rounding (positions, colours and opacities within about 1e-5 relative) instead of bit-exactly.

**Pixel 9 GPU results (2026-11-03, Android 17 / API 37, LiteRT 2.3.2, fp16, `tools/bench`)** [measured]:

| Stage | Calls/photo | Run | Per photo | Load (compile) | GPU memory | Peak PSS |
|---|---|---|---|---|---|---|
| `patch_vit` | 35 | 0.52 s | **18.0 s** | 64.5 s | 0.64 GB | 3.1 GB (during load) |
| `image_vit` | 1 | 0.52 s | 0.5 s | 61.6 s | 0.63 GB | 2.8 GB (during load) |
| `depth_decoder` | 1 | 3.1 s | 3.1 s | 21.1 s | **3.8 GB** | **4.0 GB** |
| `gaussian_decoder` | 1 | 3.6 s | 3.6 s | 11.8 s | 2.1 GB | 2.4 GB |

- **Compute is about 25 s per photo**, well inside the 60 s goal (§4.4), before the CPU glue (compose and unproject; not yet measured on the phone).
- **Loading cost about 160 s with fp32 weights.** This is now fixed: see "Load time" below.
- **`depth_decoder` was over the 3 GB budget at 3.8 GB of GPU memory**, 2.7× the liveness estimate above, because the delegate reuses memory less well than an ideal arena. It's now tiled (see below).
- Thermal headroom stayed at 0.54–0.59 across single stages. A full 35-patch sequence under sustained load hasn't been soaked yet.
- Earlier attempts timed `run()` alone at 18 ms. LiteRT's GPU `run()` returns before the GPU finishes, so the benchmark now reads an output back to synchronise.

**Tiled depth tail (2026-11-04)** [measured, fp16 bundle]. `depth_decoder` now stops at the 384² decoder state; `depth_tail` runs the level-0 fusion and disparity head on 16 windows (192² tile + 8 px halo of the 768 grid). This is exact: `check-split` output is identical to the untiled split. `gaussian_decoder` upsamples the 96² latent itself, so the 288 MB hand-off is gone.

| Stage | GPU memory | Peak PSS | Run | Per photo |
|---|---|---|---|---|
| `depth_decoder` (body) | **1.51 GB** (was 3.83) | 1.81 GB (was 4.03) | 0.92 s | 0.9 s |
| `depth_tail` (×16) | 0.23 GB | 0.37 GB | 0.13 s | 2.1 s |
| `gaussian_decoder` | 1.60 GB (was 2.14) | 1.85 GB | 3.7 s | 3.7 s |

Every decoder stage is under 2 GB. The pipeline's memory peak is now the ViTs **while loading**: 3.2–3.4 GB cold, 2.6–2.8 GB warm.

**Load time (2026-11-04)** [measured, fp16 bundle, phone unlocked, process in `/top-app`]:

| Stage | Cold | Warm (GPU cache) | Compute per photo |
|---|---|---|---|
| `patch_vit` | 13.3 s | 6.1 s | 17.8 s (35 × 0.51 s) |
| `image_vit` | 11.3 s | 6.9 s | 0.5 s |
| `depth_decoder` | 1.9 s | 0.85 s | 0.9 s |
| `depth_tail` | 0.5 s | 0.2 s | 2.1 s (16 × 0.13 s) |
| `gaussian_decoder` | 1.2 s | 0.6 s | 3.5 s |
| **Total** | **28 s** | **14.6 s** | **24.8 s** |

**About 40 s per photo warm** (load + compute), inside the ≤60 s Tier-2 goal (§4.4). That leaves out the CPU glue other than `compose`, which isn't measured on the phone yet.

**`compose` as a sixth stage (2026-11-05)** [measured; `spconv/stages.py` `Compose`, `tools/bench/run_bench.sh cpu fp32 compose`]:
- **What it is:** ml-sharp's initializer and composer, plus the unprojection, exported as a weightless LiteRT model (43 kB). It takes the image, disparity, disparity factor, the 28 delta channels, and `unproject_xy` = (W/2f, H/2f). The unprojection is diag(W/2f, H/2f, 1) because the principal point is centred. It outputs `[1179648, 13]`: metric xyz, the six covariance terms, linear RGB, and opacity, which is what `.spscene` packing needs. It keeps the covariance as a matrix, so it skips ml-sharp's SVD decomposition back to quaternions.
- **Changes needed to make it export:**
  - Everything runs on `[1, C, 2·768, 768]` (the layer folded into the height), because LiteRT can't lower `pow` or `broadcast_to` on 5D tensors.
  - The initializer is reimplemented for SHARP's configuration (surface_min/max depth layers); any other configuration raises an assertion error.
  - The NDC grid is a constant buffer, and the rotation is written out per component, because `arange` and `eye` lower to `STABLEHLO_IOTA`, which the runtime lacks.
- **Accuracy:** the PyTorch module matches ml-sharp's `compose` + `unproject`. Means, colours and opacities are bit-identical, and the covariance is 2.5e-7 relative. LiteRT CPU matches PyTorch to under 1e-6 on every field.
- **Pixel 9, CPU accelerator:** load 17 ms, 0.34 s per photo warm (0.46 s first run), peak RSS about 900 MB (fp32 intermediates).

- **Root cause of the slow, erratic loads (46–115 s): CPU placement, not LiteRT options.** A warm ViT load spends about 6 s of single-threaded CPU in `libLiteRtClGlAccelerator.so` re-preparing weights, even with the program cache (simpleperf: 86% of the load thread). In unattended benchmark runs the screen timed out and the lock screen came up. The app dropped out of `/top-app` and its threads were confined to the four Cortex-A520 little cores: simpleperf placed 100% of the load thread on CPUs 0–3. On those cores the same work took 45–100 s.
- **Ruled out:** `externalTensorsMode`; internal storage instead of FUSE `Android/data`; `BUFFER` vs `TEXTURE_2D` weights; OpenGL and WebGPU backends (OpenGL and `BUFFER` also make runs 50–70% slower); fp16 vs fp32 weights. The PSS sampler (polling `/proc/self/smaps`) cost real time and is now opt-in.
- **Screen-off generation in a foreground service is fine** [measured 2026-11-04, `BenchService`, `tools/bench/service_bench.sh`]. A `mediaProcessing` FGS holding a partial wake lock, with the screen off, runs in the `/foreground` cpuset, not `/background`. Warm ViT loads and runs:

  | Setup | `patch_vit` load | `image_vit` load | Run/call |
  |---|---|---|---|
  | Activity, screen on (`/top-app`) | 6.8 s | 6.4 s | 0.51 s |
  | FGS, screen off (`/foreground`) | 8.2 s | 8.3 s | 0.51 s |
  | FGS + `setThreadPriority(-4)` | 8.3 s | 8.2 s | 0.51 s |
  | **FGS + ADPF hint session** | **7.1 s** | **7.2 s** | 0.51 s |

  - The FGS costs about 1.5 s per ViT load and nothing on GPU run time.
  - An ADPF `PerformanceHintManager` session on the loader thread wins back most of that (`setPreferPowerEfficiency(false)`, reporting overruns while it blocks). Thread priority does nothing. The app's generation worker should use ADPF.
  - The 45–100 s loads came only from runs where the process was in `/background` (little cores). The app must never generate from a plain background worker without an FGS.
  - Still to do: keep the compiled models alive across consecutive photos.
- The GPU cache (`GpuOptions.serializationDir` + `modelCacheKey` + `serializeProgramCache` + `serializeExternalTensors`) halves warm loads and holds about 1.4 GB on disk (one `*_mldrift_program_cache.bin` per stage, ViTs about 580 MB each).
- **Correction:** a 2026-11-03 run reported 15 s cold / 7.7 s warm ViT loads and credited fp16 weights. The bench script wasn't passing the bundle name, so it had loaded fp32 files, and the speed came from the screen being on. Results now record the model path and the cpuset.
- fp16 weights (`spconv fp16`: ai-edge-quantizer `FLOAT_CASTING`, weight-only, explicit DEQUANTIZE) still halve the bundle to 1.3 GB with unchanged run times. Accuracy cost on the desktop (LiteRT CPU, fp32 compute, so this isolates the weight rounding): ViT/depth outputs about 3e-4 relative. Final Gaussians: positions 6.5e-4, colours 1.9e-4, opacities 6.8e-4 relative; maxima 7 cm, 0.009 and 0.04. The GPU already rounds weights to fp16 at load and computes in fp16. A render-based LPIPS check against the desktop reference is still owed.

**First end-to-end generation on the phone (2026-11-05)** [measured; `:generation` module, `GenerateActivity`, `tools/bench/generate.sh`; teaser photo, fp16 bundle, GPU fp16 arithmetic, app in `/top-app`]:
- **Pipeline:** photo → `.spscene` entirely on the Pixel 9. Kotlin glue:
  - `loadPhoto`: EXIF orientation and ml-sharp's focal-length rule;
  - `resizeToModel` and `Pyramid` (patches);
  - `SharpGenerator`: the six stages run one at a time, inputs and outputs addressed by signature name, tail windows cropped and stitched;
  - `packScene`: a port of `spconv scene` without pruning.
  - Peak Java heap is about 300 MB (`largeHeap`).
- **Time, warm GPU cache: 42.4 s** for the whole photo-to-scene run: ViT loads 5.8 + 6.3 s; 35 patches 18.1 s; depth 3.5 s; Gaussian decoder 3.8 s; compose 0.5 s; packing 1.1 s; decoder loads 1.5 s. A cold first run (compiling GPU programs) took 169 s.
- **Three bugs that the timing-only benchmarks never exposed:**
  1. **The ViTs' fp16 LayerNorm overflowed.** DINOv2's residual stream reaches |x| ≈ 1200 on real photos, so (x − mean)² reached 1.4e6, beyond fp16's 65504. In 9 of 49 LayerNorms the variance became inf, and the output collapsed to the bias. `patch_enc` was then 157% off, and the depth came out flat (near 0.43 m, far 0.48 m).
     - Fixed in `vit4d._layer_norm` by normalising x/32 with eps/32². It's the same function and doesn't overflow until |x| ≈ 8000.
     - Desktop half-precision check (CUDA) against fp32: 2.0 → 3e-3 relative.
     - The decoders were fine in fp16: depth_decoder 7e-4, depth_tail 2e-4, gaussian_decoder 5.5e-2.
     - The benchmarks had fed random inputs, which never reach those magnitudes.
  2. **Colour management:** `Bitmap.getPixels` converts to sRGB, but the teaser JPEG carries a Display P3 profile, and ml-sharp (PIL) uses the raw values. Reading through `copyPixelsToBuffer` makes `image01` match the desktop to 3.5e-8.
  3. **GPU cache key:** a re-exported stage often has the same size, and keying only on size would silently load the stale compiled weights. The key now includes the mtime.
  - Also noted: the subgraph output order differs from the signature order (`patch_vit` 1, 2, 0; `depth_decoder` 1, 5, 2, 3, 4, 0). The signature names do match the PyTorch return order.
- **Fidelity against the desktop PyTorch pipeline** (fp32, same photo):

  | Tensor | Relative error |
  |---|---|
  | `patch_enc` | 4.9e-2 |
  | `image_enc` | 3.8e-2 |
  | `depth_body` | 1.8e-2 |
  | `disparity` | 9.9e-3 |
  | `deltas` | 1.3e-1 |

  The phone's fp16 kernels lose more than desktop CUDA half precision (3e-3 on the ViTs).
  - Scene header: near 0.714 vs 0.718 m; far 7.49 vs 7.99 m; 1,175,035 vs 1,174,840 splats.
  - **Renders against the desktop scene** (8-bit sRGB PSNR, `spconv compare-scenes`): **40.6 dB at the centre eye**, 30.4 / 29.8 / 27.9 dB at ½ L lateral offsets. The depth error shows up as parallax mismatch once the eye moves.
  - The fp32 GPU arithmetic run was killed by the low-memory killer while loading `image_vit` after `patch_vit`.
- **Is it visible? No** [LPIPS AlexNet on 8-bit sRGB renders; each scene rendered with its own camera and motion budget, as the wallpaper does]:
  - The comparison above moved both scenes by the desktop scene's budget, which counts a uniform scale error against the phone.
  - Half of the disparity error is a single global scale (best fit 0.991). That is invisible in the wallpaper, because the budget (0.08 × diagonal × near depth) scales with the scene.
  - After the scale, the per-pixel disparity error is 0.18% median and 4.3% at p99.
  - Phone vs desktop: **LPIPS 0.003 at the centre eye and 0.010–0.018 at ±½ L** (PSNR 30.5–33.6 dB). The difference image is an edge map: sub-pixel shifts, no wrong content.
  - For scale, SHARP's own novel-view LPIPS against real photos is above 0.1.
  - **Decision: keep the ViTs in fp16 on the GPU.** fp32 would cost memory (the low-memory kill above) and time, for a difference nobody can compare against while the wallpaper moves.
- **Next:**
  - keep the ViT loaded across patches and photos;
  - on-device pruning and screen crop (§5.2).

**Generation in the foreground service, screen off (2026-11-05)** [measured; `GenerateService` (a `mediaProcessing` FGS with a partial wake lock, progress in its notification), `MODE=service SCREEN=off ADPF=1 tools/bench/generate.sh`; warm cache, single runs]:

| Setup | `patch_vit` load | `image_vit` load | 35 patches | Total |
|---|---|---|---|---|
| Activity, screen on (`/top-app`) | 5.8 s | 6.3 s | 18.1 s | **42.4 s** |
| FGS, screen off (`/foreground`) | 7.2 s | 8.8 s | 19.7 s | 49.1 s |
| **FGS, screen off, ADPF** | 7.5 s | 7.3 s | 18.2 s | **44.0 s** |

- With the ADPF hint session on the generating thread (`AdpfBooster`, now in `:generation`), the screen-off FGS comes within 4% of the on-screen run. Both FGS runs stayed in `/foreground` from start to end. This is the configuration the app's generation worker should use.
- The scene is identical to the activity run's: 1,175,035 splats.

**Prefetching stages: 42.4 → 34 s (2026-11-05)** [measured; `SharpGenerator.Prefetch`, `tools/bench/generate.sh`, teaser, warm cache, on screen]:
- After `patch_vit` loads, a background thread loads `image_vit`, `depth_decoder`, `depth_tail`, `gaussian_decoder` and `compose` in order. Each step takes its stage from it, waiting only if it isn't loaded yet.
- The 35 patch runs keep the GPU busy for about 18.5 s while the CPU mostly waits, so about 9 s of loads hide behind them. Both ViT loads never overlap, which limits the memory peak.
- Two runs: **34.6 s and 33.7 s** (was 42.4). The waits for `image_vit` and the decoders were under 0.1 ms. Patch runs 18.5 s (unchanged). Identical scene (1,175,035 splats). No low-memory kill.
- The remaining time is mostly the `patch_vit` load (5.7–6.6 s) and the 35 patch runs (18.5 s); the decoders take about 8 s. In the app, the on-device fit adds about 7.5 s.

**Fast mode (21 patches, no overlap): measured, then dropped (2026-11-06)** [`PatchLayout.FAST`, a `--no-overlap` depth_decoder export; `FAST=1 tools/bench/regress.sh`]:
- **Speed:** 26.3 s warm instead of 33.4 s (14 fewer patch runs).
- **Quality** against the overlap reference:
  - LPIPS 0.008 at the centre, but 0.030–0.056 at ±½ L (normal mode: 0.010–0.018), failing 3 of 4 moved-eye checks;
  - PSNR 22–26 dB (normal: 30–34);
  - far depth 79% off.
- **Looking at the renders:** subjects and nearby detail are unchanged. Distant, low-texture areas suffer: in the teaser's beach panel a duplicated sky/sea band appears. Without overlapping patches the encoder has less context across patch borders.
- **User decision: not shipped**, not even as an opt-in. The generator keeps the `PatchLayout` switch for experiments only.
- **The GPU path is near its practical floor.** About 18.5 s of the 33 s is the 35 ViT-L patch runs, at about 0.7 TFLOPS fp16, already a fair share of the Mali-G715. Batching patches might gain a few seconds at the cost of a ViT re-export. The 15 s target realistically needs the Tensor NPU: AOT-only, with a gated SDK beta that targets G4 (see the risk table).

### 4.3 Running it well on Android

- Run in **WorkManager** as a long-running worker with a `mediaProcessing` foreground service (API 35+). On API 36, show a **`ProgressStyle` notification** (one segment per stage); on API 35, a standard determinate progress notification. The user can leave the app. Measured on the Pixel 9: this keeps the process in `/foreground`, so screen-off generation stays fast (§4.2). Without the FGS, a background worker is confined to the little cores and ViT loads take 45–100 s. Add an **ADPF hint session** on the model-loading thread (about 13% faster loads).
- Make it **resumable**: checkpoint stage outputs to app cache, so the job survives process death.
- Make it **thermal-aware**: watch `PowerManager.getThermalHeadroom()` and pause or throttle between ViT calls.
- Load models with mmap, and only one stage at a time, to keep peak RAM well under 2 GB.
- **Warm for the next photo (2026-11-06)** [measured on the Pixel 9, teaser photo, app's `SceneGenerationService`]:
  - **What it skips:** every later stage loads in the background during the 35 patch runs (~19 s), so `patch_vit`'s load (7.5–8.3 s) is the only one on the critical path.
  - **How:** once SHARP finishes, the generator reloads `patch_vit` in the background (`SharpGenerator.prewarm`, `reusable = true`), overlapping subject focus, automatic Depth and fitting (~11 s of CPU work, unchanged: 11.0 s cold, 11.5 s warm). The decoders' peak memory stays as it was.
  - **The minute after:** after a successful scene the `:generate` process stays a foreground service for 60 s ("Ready for another photo for a minute"), so it isn't frozen and its timer fires. Then it frees everything and exits. Failures and cancels still exit at once.
  - **Result:** a second photo in that minute took **29.4 s of SHARP instead of 37.4 s** (load 0.0 s instead of 7.7 s); photo to fitted scene took 43 s instead of 49 s.
  - **Cost while warm:** 0.75 GB that can't be reclaimed (710 MB of GPU buffers, 40 MB native heap), plus 0.59 GB of the model file mapped clean, which the kernel can drop.
  - **Warm for the first photo too (2026-11-08):** opening the photo picker (or sharing a photo to the app) starts `:generate` as a plain started service, with no notification, which loads `patch_vit` while the user picks and frames.
    - **Freeing:** if no photo comes, the model is freed after 2 min. A cancelled picker or framing frees it after 15 s, so reopening the picker keeps the load going.
    - **Freeing in progress:** a token makes any new prewarm or photo cancel a free already under way. Closing waits for a load still running, which first showed up as a 6.1 s wait after a quick cancel and re-pick.
    - **Measured on the Pixel 9:** with a cancel and re-pick, the first photo waited **0.0 s for `patch_vit`**, and SHARP took **30.1 s instead of 37.6 s**.
- **Aspect ratio:** the user crops to the wallpaper aspect first (with a margin, §5.3), then we stretch to 1536². That matches SHARP's training behaviour, which also stretches.
- Input: Ultra HDR and HEIC are decoded to 8-bit sRGB (SHARP's input). Re-applying the gain map is a later enhancement.

### 4.4 Device tiers

- **Tier 1**: NPU path. Tensor G5/G6, Snapdragon 8 Gen 2 or later. Target ≤ 15 s [est].
- **Tier 2**: GPU path. Pixel 8/9 (Tensor G3/G4). **This is the primary target (Pixel 9).** Goal ≤ 60 s, acceptable ≤ 2 min [est; Phase 0 measures it], with a time estimate in the UI.
- **Fallback for any device:** generate on the desktop with `ml-sharp`, then import the PLY (§5.4). Useful during development and for comparing against on-device output.

### 4.5 Getting the model onto the phone

There's no Play delivery, so:
1. A desktop **conversion tool** (Python, in the repo, no weights committed): downloads `sharp_2572gikvuh.pt` from Apple's CDN, splits the graph into stages, exports to `.tflite`, calibrates and quantizes (W8A16), AOT-compiles per target (Tensor G5, Snapdragon), and writes a versioned **model bundle** (stage files + `manifest.json` with checksums, target SoC, precision, and the AMLR notice).
2. Install the bundle on the phone via `adb push` into the app's external files directory, or via an in-app **"Import model bundle"** (Storage Access Framework picker). The app verifies checksums and SoC match.
3. The app detects which bundle variant fits the device and shows it in Settings → Model.

---

## 5. Wallpaper renderer

### 5.1 Engine

- `WallpaperService` with a custom `Engine`. Renderer in C++ on **Vulkan** (GLES 3.2 fallback). The same renderer drives the in-app preview through `SurfaceView`.
- **API 36:** use `onCreateEngine(WallpaperDescription)` so home and lock can show different scenes; persist per-instance content.
- **API 35:** no per-instance API. Workaround: register **two `WallpaperService` components** (e.g. "Spatial — Home" and "Spatial — Lock"), each with its own selected scene. Android 14+ already lets lock and home use different live wallpapers.
- Implement `onComputeColors()` → `WallpaperColors` from the source photo, so **Material You dynamic colour works** like any Pixel wallpaper.
- Hooks: `onVisibilityChanged` (stop sensors and rendering when hidden); `onOffsetsChanged` (home-screen page parallax); `onZoomChanged` (the launcher zooms the wallpaper on app open and shade pull, which we map to a dolly); `onAmbientModeChanged` (AOD: static or dim frame).

### 5.2 Making ~1.2M splats cheap: exploit the bounded camera

1. **No per-frame sort.** The camera only translates within a small known box and looks at a fixed point, so back-to-front order barely changes. Sort once at generation time. Optionally pre-sort for a 3×3 grid of eye positions and pick the nearest index buffer.
2. **Visibility pruning.** Remove splats with negligible opacity, and layer-2 splats that stay occluded from *every* reachable eye position (computable offline because the motion box is known). Expect a large cut [est 30–60%; to measure].
3. **Packing:** position fp32, covariance 6×fp16, colour+opacity fp16. About 32 B per splat, so about 20–38 MB of VRAM.
4. **Linear-light blending** into an fp16 target, then sRGB encode (fidelity matches SHARP).
5. **Render on demand.** Only draw when the smoothed pose changes past a threshold; otherwise keep the last frame. Use `Surface.setFrameRate` (for example 60 Hz while moving), and render at 0 fps when still.
6. **Battery-saver mode:** bake to a 2-layer textured mesh (as in option C) and render that. Turn this on automatically in Battery Saver.
7. Render resolution: native vs 0.75× with an upscale. Decide by A/B on device.

**Phase 0b spike, first measurements (2026-11-04, Pixel 9, Mali-G715, 1080×2424)** [measured, `:render` + `:wallpaper`, `tools/bench/render_bench.sh`]. Scene: `ref.ply` packed by `spconv scene` (1,174,840 splats after dropping opacity < 1/255; presorted back to front). The first measurements used `.spscene` v0 at 64 B per splat (75 MB); now v1 at 32 B, see below. The teaser image is landscape, so it is magnified 3.24× to cover the portrait screen.

How the renderer works:
- A compute pass projects each splat once (EWA, gsplat "classic", eps2d = 0) into 32 B records.
- One draw rasterises a 3σ quad per splat in file order: premultiplied "over" into an fp16 target at a **render scale**, then a bilinear blit to the sRGB swapchain.
- On a static frame it is visually identical to the gsplat look; I haven't compared it numerically with SHARP's renderer yet.

Cost probes at render scale 1 (GPU ms/frame): 68 normal; 11 with every splat culled (projection 4.6 + vertex front end); 15 with 1 px quads (+ tiler); 51 with a trivial fragment shader. **It is fill/blend-bound**: about 70 blended fragments per pixel, because each 3σ quad spans about 6 grid cells and there are 2 layers. Instanced vs non-instanced draws made no difference.

| Render scale | GPU ms/frame | p95 | fps |
|---|---|---|---|
| 1.0 | 68.3 | 73.6 | 14 |
| 0.75 | 46.6 | 48.7 | 21 |
| 0.5 | 30.9 | 32.8 | 31 |
| **0.33** | **23.6** | 25.4 | 40 |

- At this magnification one splat-grid cell spans about 3 screen px, so **scale 0.33 is visually lossless here** (40.2 dB PSNR vs scale 1, no visible difference in crops). The scale should follow the scene's grid density on screen rather than be a fixed constant.
- Rendering on demand means this cost is paid only while the phone moves.

**Optimisation round 1 (2026-11-04)** [measured, same scene and settings]:
- **Order-preserving compaction:** three compute passes. Projection writes 48 B records plus per-workgroup visible counts; one workgroup scans the counts into offsets and indirect draw args; a compact pass copies the visible records in order. `vkCmdDrawIndirect` then rasterises only those. At cover scale **21% of splats are visible** (about 245k of 1.17M).
- **Oriented, opacity-aware quads:** each quad spans the projected ellipse's own axes out to √(2 ln(255·opacity)) σ, where alpha drops below 1/255, with at least 1 px per axis. That replaces an axis-aligned 3σ square.
- **`.spscene` v1:** 32 B per splat (fp32 position; fp16 covariance × a power-of-two scale stored in the header; fp16 colour and opacity), 37.6 MB. Covariance round-trip error is 1.8e-4 relative (p50) and 4.0e-4 (p99), and none become non-positive-definite.

| Render scale 0.33 | GPU ms/frame | Compute passes | fps |
|---|---|---|---|
| v0 baseline | 23.6 | 4.6 | 40 |
| + compaction, oriented quads | 16.9 | 6.6 | 55 |
| **+ 32 B splats (v1)** | **15.2** | **5.0** | **62** |

At scale 1.0: 68.3 → 37.4 ms. **Image unchanged:** the static frame against the original renderer gives 63.0 dB PSNR, max pixel difference 7/255.

**Occlusion pruning (2026-11-04)** [measured on desktop; `spconv scene --occlusion-threshold`, `spconv/prune.py`]:
- **Method:** a CUDA tile renderer that matches the Vulkan one (same EWA projection, alpha rule and fixed file order) renders front to back from a grid of eyes covering the whole lateral motion box at intensity 1. It records each splat's largest contribution α·T to any pixel, and splats below a threshold are dropped. A 5×5 grid takes about 3.5 min on a GTX 1650 Ti. Quality is checked with the same renderer at 7–9 eye positions that were not in the grid, including box corners (8-bit sRGB PSNR against the full scene).
- **The second layer is not "mostly hidden".** Only 1.5% of splats never contribute at all, and the median splat's best contribution is 0.35. But the splats that do drop out are large, and **cost follows screen area** (the renderer is fill-bound; about 99 blended fragments per source pixel at the centre eye). So the area cut is much bigger than the count cut:

| Threshold (α·T) | Splats kept | Fragments kept | PSNR min / mean (dB) |
|---|---|---|---|
| 1/255 | 94.6% | 77.1% | 67.5 / 69.2 |
| 4/255 | 90.9% | 61.4% | 55.0 / 56.8 |
| 8/255 | 87.7% | 50.5% | 46.9 / 49.1 |
| 16/255 | 83.1% | 38.5% | 38.3 / 40.2 |
| 32/255 | 76.1% | 26.4% | 29.1 / 30.9 |

  A 3×3 pruning grid already holds up at eyes off the grid; production uses 5×5. Up to 4/255 stays above 55 dB, which is not visible. 8/255 at 47 dB needs an LPIPS check before it can be the default.

**Optimisation round 2 on the Pixel 9 (2026-11-04)** [measured, `SCALE=0.33 tools/bench/render_bench.sh`, intensity 0.5]:
- **Correction to round 1:** at scale 0.33 the renderer is no longer fill-bound. Cost probes on the full scene: 5.2 ms compute only (all culled), 11.4 ms with 1 px quads, 15.5 ms normal. So about 6 ms went to per-splat geometry (vertex shading and tiling of about 245k quads) and only about 4 ms to fragments. That is why occlusion pruning alone gained less than its fragment cut suggested.
- **Instanced strips:** one 4-vertex triangle strip per visible splat (`instanceCount` = visible), replacing 6 independent vertices. Instances rasterise in order, so blending order is unchanged. Geometry cost falls from about 6.2 to about 4 ms. (Round 1's "instancing made no difference" was measured at scale 1, where fill hid it.)
- **Screen crop at pack time** (`spconv scene --screen 1080x2424`): the same tile pass only renders the part of the source image that the screen's cover fit shows, so splats that never reach it from any eye are dropped. Here that is the 21% "visible" fraction. The scene is then specific to that screen aspect; a foldable needs the union of its two aspects. Projection compute falls from 5.2 to 1.3 ms, and the file from 37.6 MB to **8.8 MB** (276k splats).

| Scale 0.33, GPU ms/frame | 6-vertex quads | Instanced strips |
|---|---|---|
| full scene (1.17M) | 15.5 | 13.8 |
| occlusion 1/255 | 14.7 | — |
| occlusion 4/255 | 13.5 | 11.8 |
| **occlusion 4/255 + screen crop (276k)** | — | **8.9** (p95 9.3) |

Same final scene at scale 0.5: 10.9 ms; at scale 1.0: 23.7 ms (round 1: 37.4). **The image holds up on the phone:** a static centre-eye frame of the full scene against the pruned and cropped one gives 59.4 dB PSNR, max difference 9/255, 0.06% of pixels off by more than 2/255.

Still open toward the §8 budget: about 7.6 ms of raster plus 1.3 ms of compute at scale 0.33. Next:
- the remaining geometry cost: fewer, larger splats at pack time (merge splats that cover less than about 1 screen px), or a single-triangle footprint;
- an LPIPS check before raising the occlusion threshold above 4/255;
- per-scene render scale from on-screen grid density;
- frame pacing: 30 Hz may be enough for tilt parallax;
- measure on a portrait photo, where cover magnification is about 1× rather than 3.24×.

**Power (2026-11-05)** [measured; `PowerMeter` (API 35 `SystemHealthManager` power monitors: ODPM rails and consumers), `RenderBenchActivity --ez power true`, 20 s per scenario, screen on, renderer drawing as fast as vsync allows; results in `tools/bench/results/*-power`]:
- **Idle** (one frame drawn, then nothing): GPU 0.8 mW. GPU + memory (DDR, MIF) + interconnect (INT) + CPU rails total **217 mW**; the display rail 154 mW.
- **Drawing the user's portrait scene continuously**, same rails:

  | Scene, render scale | fps | Rails total | Over idle | Per frame |
  |---|---|---|---|---|
  | fitted (618k), 0.41 | 57 | 2.98 W | +2.76 W | 48 mJ |
  | unpruned (1.18M), 0.41 | 49 | 2.52 W | +2.30 W | 47 mJ |
  | fitted, 1.0 | 33 | 2.90 W | +2.69 W | 82 mJ |

  The GPU is about a third of it (0.97 W); memory and its controller about half (0.95 + 0.72 W). The display rail rises from 154 to about 250 mW while the content changes.
- **Pruning saves time but not energy per frame here.** The splats the crop drops were already culled early in the compute pass. Uncapped, the faster scene just renders more frames.
- **The battery risk is how long the wallpaper renders, not how fast.** At 60 fps, motion costs about 2.9 W. The engine renders whenever the tilt target moves by more than 1e-3 of full tilt, and the re-centring reference keeps the target drifting for seconds after every movement. In a hand, that could mean rendering most of the time the home screen is visible: 30 min/day would be about 1.4 Wh, about 8% of the Pixel 9's roughly 18 Wh battery. That's far from §8's "no measurable battery delta".
- The two teaser runs returned no readings (the API may rate-limit back-to-back reads) and ran at 120 fps.
- **Render gating by on-screen motion (2026-11-05)** [`TiltCamera` / `FrameAction`, engine `duty:` log line]:
  - The camera knows the scene's pixels per metre of eye motion: sideways f·cover·zoom·parallax, and for the dolly the half diagonal over the near depth.
    - A sensor, page or zoom event only wakes the renderer once the target is ≥ 1 px from the last drawn view.
    - A motion frame is drawn once the eye has moved ≥ 0.5 px.
    - The camera settles (snap, one full-resolution frame, stop) below 0.25 px remaining and 3 px/s.
  - Motion frames are capped at 30 per second by skipping vsyncs.
  - **Measured:**
    - Lying on a desk with the home screen visible: 14 frames in 30.6 s, mostly the launcher's zoom-in animation.
    - **Held in hand and tilted: 524 frames in 21 s (about 25 fps).** Hand tremor and the re-centring drift move content by pixels, so in-hand viewing still renders nearly continuously, now at ≤ 30 fps.
- **Motion quality: full resolution (user decision).** At the detail-based motion scale (0.41 on a 12 MP photo), the user saw distracting artefacts in the background while tilting, and prefers quality to battery.
  - Motion frames now also render at scale 1.0: 29.0 ms GPU (p95 33.4), within the 30 fps budget. The switch to sharper detail at settle is gone too. The user confirmed it looks good in hand.
  - Cost: about 82 mJ per frame → **about 2.5 W while held and moving** (against about 1.4 W at 0.41). Roughly 7% of the battery per half hour of in-hand home-screen time.
  - Battery stays an open item for §8: a "battery saver" motion scale, a stronger tilt dead-band, or lower motion amplitude are the levers, as user options.
- **Battery soak, lock-screen wallpaper (2026-11-18)** [Pixel 9, Android 17, 3 h 02 min unplugged in normal use (mostly locked and dozing, a few unlocks), our scene on the lock screen and a static home wallpaper; `dumpsys batterystats --checkin` for the app's uid every 10 min over wireless adb]:
  - The phone drew **562 mAh** (charge counter 2645 → 2083 mAh, 66 → 51%), about 185 mA on average including the user's own use.
  - The app (wallpaper and `:generate`, one uid): **4.0 mAh estimated, 0.7% of the drain**, under 0.1% of the battery. Tilt sensor on for 183 s in total, only while the lock screen was shown. Idle 10-minute windows cost 0.05–0.4 s of CPU, so nothing runs while hidden.
  - One window (15:00–15:10, phone awake) took 99 s of CPU and the phone warmed to 36.3 °C, most likely an app session; the estimate rose 3.7 mAh around it. Otherwise 27.5–33 °C.
  - **Verdict:** in lock-screen use the §8 target ("no measurable delta") holds. The estimate is batterystats' power-profile model, not a measured rail, and in-hand home-screen motion (§5.3, about 2.5 W while moving) is not covered by this soak.

- **Renderer cost on the user's scenes (2026-11-08)** [Pixel 9, `tools/bench/device_render_bench.sh` on the app's own fitted scenes, full resolution 1080 × 2424, intensity 0.3, 300 frames, phone unlocked; quality on the PC with the renderer-matching tile renderer inside the screen's crop, centre and ±0.3 L eyes]:
  - Fitted portrait scenes keep 500k–730k splats (the test scene 212k). The lock-screen scene (732k, 670k visible) ran at **30.9 ms**. Cost probes: compute + upscale ≈ 5.5 ms, geometry ≈ 10 ms, raster/blend ≈ 10.5 ms, Gaussian maths ≈ 5 ms.
  - **Per-vertex outputs are expensive on Mali:** one extra flat float output cost +6.3 ms (37.2 against 30.9), as the GPU writes every vertex output to memory. The splat shaders now pass 12 bytes instead of 40: the Gaussian is evaluated in the quad's own eigen-axes (one interpolated `vQ`, power = −|vQ|²/2, the same maths), colour and `vQ` at 16-bit precision, the debug mode and alpha cutoff as push constants read by the fragment shader. **30.9 → 22.9 ms** at the same image.
  - **Alpha cutoff 4/255** (SHARP's is 1/255; quads end where alpha falls to the cutoff) saves another 2.7 ms: **20.2 ms**. Quality against 1/255: 2/255 55.2 dB, LPIPS 0.0003; 4/255 48.9 dB, LPIPS 0.0018; 8/255 43.7 dB, LPIPS 0.0058 (phone against desktop is LPIPS 0.003). 8/255 would give 30.7 against 37.2 in the earlier build's terms; kept at 4.
  - Result: **30.9 → 20.2 ms (−35%)** on the lock-screen scene; another scene (483k visible) at 16.3 ms. Motion frames at full resolution now leave headroom inside 30 fps, and cost about a third less energy per frame.
  - **The editor renders at full resolution again while moving.** Its unpruned scene costs 24.3 ms at scale 1.0 (off-screen splats are culled, so about 700k visible, like the fitted scene). The detail-based motion scale it had used since the spring fix looked noisy next to the lock screen (user, side by side). A/B of the cutoff on the lock screen: sharp at both 1/255 and 4/255 (user).
- **Where the fill goes, and two levers that failed (2026-11-18)** [Pixel 9; the lock-screen scene and two others, fitted; numbers only]:
  - **Sub-pixel merging would gain nothing on portrait photos:** at the screen's scale only 10–17% of splats have σ < 1 px, holding about 1% of the quad area. The median splat is 1–1.5 px (σ), 12–15 splat centres per 8 × 8 px.
  - **The cost is overdraw:** about 46 quad pixels per screen pixel. Splats over 5 px (6–10% of them) hold 70–85% of the quad area. Front to back (CPU model, centre eye): 44 quad fragments per pixel, 34.5 above the cutoff, of which about half land where the pixel is already opaque (T < 1/255).
  - **Depth pre-pass (modelled, not built):** writing depth from splat cores and depth-testing the blend pass only pays when lossy. Core alpha 0.9 with a 3% depth bias rejects 13% of fragments and still changes 1.1% of pixels by more than 2/255; at 0.98 it rejects 2%. Rejected.
  - **Fill-aware pruning (built, measured, rejected):** drop a splat whose light (alpha·T over its pixels, summed over the fit's 34 eyes) is small per quad pixel it costs. GPU time at full resolution: 18.7 ms → 15.0 / 13.8 / 10.5 / 6.0 ms at densities 0.01 / 0.02 / 0.05 / 0.1 (keeping 92 / 87 / 69 / 34% of splats). **But the image breaks:** against the plain fit inside the screen, LPIPS 0.033–0.043 already at 0.01 (4.6–6.5% of pixels off by more than 8/255), 0.09–0.10 at 0.02, 0.28 at 0.05. The plain fit against the unpruned scene is LPIPS 0.0000 (65 dB), so the check itself is sound. Why: with about 17 contributing splats per pixel, each splat holds a small share of a surface's light, so a per-splat rule removes many neighbours together and opens the surface. A fix would need removal judged jointly (re-render after each batch), the same cost as an optimiser.
  - **Remaining levers:** the "battery saver" motion options above (motion scale, dead-band, amplitude). The renderer is at 18.7 ms on this scene, inside the 30 fps budget.

### 5.3 Camera and motion: replicating the feel

- Port `PinholeCameraModel` exactly: the eye offset sits in the plane, with look-at = `max(2 m, q10 depth)` by default. The user can tap to set focus on the subject. **Done:** tap-to-focus, and ML Kit Subject Segmentation picks the subject's front-surface depth automatically (§6).
- Motion budget: SHARP's 8% diagonal is the maximum; default around 3–5% [tune]; user slider "Depth intensity".
- **Overscan:** scale the intrinsics so the frame at maximum offset never shows the scene's edge (no black borders). This is computed from the motion budget and is why the crop step adds a margin.
- **Sensors:** `TYPE_GAME_ROTATION_VECTOR` (no magnetometer jitter). Map device tilt relative to a *slowly re-centring reference* (high-pass filter), so the scene settles wherever the user holds the phone. Use critically-damped spring smoothing and `SENSOR_DELAY_GAME` while visible; unregister when hidden.
- Respect "Remove animations" (animator scale 0): keep the scene static.

**Implemented in the wallpaper engine (2026-11-04)** [`SpatialWallpaperService.kt`, `SceneFraming.kt`; checked in the system live-wallpaper preview on the Pixel 9]:
- **Overscan per axis, from the depths at the image border.** At load, the engine scans the splats that project within 4% of each source border and records their depth range. Lateral eye reach e shifts the border by f·e·max(1/near − 1/focus, 1/focus − 1/far) source px. A dolly back by b pulls it in by near/(near + b). The zoom is the smallest focal multiplier that keeps both off screen, plus 1%.
  - On the test scene the bottom border is the table edge at 0.71 m, so vertical motion sets it: zoom 1.203.
  - Using the scene-wide near depth and counting page parallax on both axes gave 1.30.
  - Desktop check with the matching tile renderer, drawing coverage at all 18 extreme eyes (x ±0.75 L, y ±0.5 L, with and without the full dolly): at zoom 1 the bottom rows open up (coverage down to 0). At 1.203 every border row stays at 1.000. Interior pixels at 0.92 coverage occur at the centre eye too, so they belong to the scene.
  - Not checked yet: whether a smaller zoom would also do.
- **Render scale from magnification:** 1.1 framebuffer px per source px, clamped to 0.25–1. That gives 0.28 here (cover 3.24 × overscan 1.20).
- **Motion sources:**
  - tilt: 0.5 of SHARP's lateral budget;
  - launcher pages: `onOffsetsChanged`, ±0.25 of the budget in x, only when the launcher reports more than one page;
  - launcher zoom: `onZoomChanged`, mapped to a dolly back of up to 0.25 of the medial budget, following the launcher's own animation without a spring.
  - With "Remove animations" on, the sensors aren't registered and offsets and zoom are ignored.
- **Material You:** `onComputeColors` returns `WallpaperColors.fromBitmap` of a 48-cell-wide thumbnail cropped to the screen's aspect. The thumbnail composites every splat "over" in file order into the cell its centre projects to from the centre eye. It's computed off the main thread, followed by `notifyColorsChanged()`.
- The engine loads `files/scenes/wallpaper.spscene` if it exists, otherwise `ref.spscene`.
- **Set as the home wallpaper (Pixel Launcher, Android 17):**
  - Page swipes deliver a smooth run of `onOffsetsChanged` calls (about 70 per swipe; `xStep` 1/3 or 1/2 depending on the page count), so page parallax animates without a spring.
  - Opening the app drawer animates `onZoomChanged` up to 0.33.
  - Pulling down the notification shade sends no zoom.
  - After a page swipe no edge showed, and the launcher's themed colours followed the scene (warm beige and browns).
  - Debug logging: `adb shell setprop log.tag.SpatialWallpaper VERBOSE`.
- Not done yet:
  - the lock screen (it's still the static image there);
  - always-on display;
  - per-instance scenes (done 2026-11-08, see below);
  - storing the edge depths in the `.spscene` header instead of scanning at load.
- **Per-instance scenes (API 36, 2026-11-08):** the engine's `onApplyWallpaper` returns a `WallpaperDescription` (id = the scene's base name, title, the scene's date, content = the scene's file). The system keeps it per wallpaper instance (home, lock, its recent-wallpapers list) and passes it back through `WallpaperService.onCreateEngine(description)`.
  - **What gets applied is what the preview shows:** the app's pending choice, else the scene of a description (a recent wallpaper re-applied from the system's picker), else the scene the preview displayed (picked from the system's live-wallpaper list). The last two also become the app's choice for that screen, so badges follow.
  - **The description decides only in the preview.** A normal engine follows the app's choice: "Set wallpaper" can change a screen directly, and an app cannot update an instance's description (`WallpaperManager.getWallpaperInstance` and the preview intent's description extra are system APIs, absent from the public SDK).
  - Verified on the Pixel 9: applying from the system's picker logged "previewed scene … applied to 2", and the new lock-screen engine was created with `id=photo-1793914471273`.
- **Platform limit:** a third-party wallpaper **cannot put the lock-screen clock behind the subject** (SystemUI draws it on top). iOS's clock occlusion is out of reach. Say so in the docs and don't promise it.

### 5.4 Scene file format (`.spscene`)

Header: version, generator ID and license tag, intrinsics, image size, focus range (near/q10/far), motion budget, colour space = linear. Then the packed, pruned, pre-sorted splats, optional pre-sort index sets, an optional baked mesh LOD, the thumbnail, cached `WallpaperColors`, and the source-photo URI. Also allow PLY import (the ml-sharp format) for desktop-generated scenes. This is useful for development and for Tier-3 devices.

---

## 6. App UX: Material 3 Expressive, Pixel conventions

- Jetpack Compose with Material 3 1.5.x Expressive: dynamic colour, the expressive motion scheme, shape morphing, `LoadingIndicator` and wavy progress, a FAB menu, connected button groups. Edge-to-edge, predictive back, a themed (monochrome) icon, and support for large screens and foldables (Pixel Fold).
- **Flows:**
  1. **Onboarding:** one screen explaining the feature, then a "Model" card: shows whether a compatible bundle is installed, with an "Import model bundle" button and the AMLR notice.
  2. **Library:** a grid of scenes with live-tilting thumbnails when focused; FAB "New scene"; per-item actions (set, edit, delete).
  3. **Create:** system **Photo Picker** (no storage permission), then crop to screen aspect with a lock-screen clock and widget overlay, then **Generate** (expressive loading and staged progress; can be backgrounded, with a `ProgressStyle` notification).
  4. **Editor and preview:** an interactive tilt preview with the real renderer. Controls: focus point (tap), depth intensity, motion sensitivity, zoom, and a "Simulate tilt" auto-play for preview on a desk.
  5. **Apply:** use the system live-wallpaper preview (`ACTION_CHANGE_LIVE_WALLPAPER` with our component), so the user gets Pixel's native preview and the Home / Lock / Both choice. Per-instance content on API 36; on API 35, the app picks the home or lock service component (§5.1).
  - **Share target:** "Spatial wallpaper" in the share sheet from Google Photos (mirrors the iOS Photos flow).
  - **Settings:** battery behaviour, frame-rate cap, motion on home / lock / both, re-centring speed, and model management (size, delete).

**Minimal app, working on the Pixel 9 (2026-11-05)** [`:wallpaper` module, plain Android views; models installed with `tools/app/install_models.sh`]:
- **Flow:**
  1. `MainActivity` shows whether the model is installed, plus the AMLR notice.
  2. The system photo picker (`ACTION_PICK_IMAGES`, no storage permission). The photo is copied with its EXIF intact.
  3. `SceneGenerationService` generates the scene: a `mediaProcessing` FGS with a wake lock and ADPF, in its own `:generate` process so the model memory never shares a process with the wallpaper engine. The process exits when done. Progress shows in the notification and, through package-scoped broadcasts, on screen.
  4. "Set as wallpaper" stores the scene in `Scenes` (SharedPreferences) and opens the system live-wallpaper preview (`ACTION_CHANGE_LIVE_WALLPAPER`), which offers home / lock / both.
  5. The engine re-reads the chosen scene whenever it becomes visible and swaps the renderer on the same surface.
- **First run with the user's own photo:**
  - Generation took 63.3 s, including the first compile of this app's GPU cache (ViT loads 14.9 + 14.7 s).
  - 1,179,603 splats; f = 2833 px from EXIF.
  - Set as the home wallpaper, and the running engine switched to it.
- **Render scale fix:** the old rule (1.1 framebuffer px per source px) clamped to 1.0 for a 12 MP photo, because the photo has more pixels than the screen. The detail limit is SHARP's 768 × 768 splat grid, so the scale now targets about 1.1 framebuffer px per grid cell on the finer axis. That gives the same 0.33 on the teaser, and 0.41 for this photo.
- **On-device fit (2026-11-05)** [`render/src/main/cpp/prune.cpp`, `ScenePruner`, `ScenePrep`; runs in `SceneGenerationService` right after generation]:
  - **Method:** the desktop occlusion pass ported to multithreaded C++, evaluated at the wallpaper's own framing: the framebuffer it renders (surface × render scale), its overscan zoom, and the renderer's camera (shared `camera.h`). Eyes are 5 × 5 over tilt plus page parallax (x ±0.75 L, y ±0.5 L) and 3 × 3 at the full launcher dolly, 34 in all.
    - Each 16 × 16 tile is processed front to back, with early exit once every pixel is opaque.
    - Splats below α·T = 4/255 everywhere are dropped. That covers both the occluded ones and those outside the screen crop.
    - A peak test (full opacity at the pixel containing the splat's centre) keeps sub-pixel splats that could hit a pixel centre between the sampled eyes.
  - **Header:** the border depths are measured before the crop removes the border splats, and stored in the spare header bytes 52–63 (edgeNearX, edgeNearY, edgeFarMax). The engine's overscan, and so the framing the pass assumed, stays the same after pruning. The unpruned scene is kept as `<name>.full.spscene` so it can be refitted.
  - **Teaser on the Pixel 9:** 1,174,840 → **206,327 splats (17.6%) in 4.0 s**.
    - Screenshots of the full scene against the fitted one, at the wallpaper's zoom (1.219) and render scale (309/1080): **58.8 dB** at the centre eye and **58.6 dB** at x = 0.75 L. Largest pixel difference 7/255.
    - **GPU time 11.3 → 6.3 ms/frame** at that framing; projection 5.1 → 0.9 ms.
  - **The user's own portrait photo, in the app, end to end:**
    - Generation 46.5 s, then the fit 7.5 s.
    - 1,179,500 → **618,383 splats (52%)**.
    - Overscan zoom 1.130 both before and after pruning (the stored edge depths work).
    - **17.0 ms/frame** at 442 × 993 (render scale 0.41).
    - A portrait photo on a portrait screen loses little to the crop, and its finer grid renders twice the teaser's pixels.
- **Render scale and threshold on a real portrait scene (2026-11-05)** [the user's scene on the Pixel 9; screenshots compared on the PC for numbers only, then deleted; zoom 1.130]:

  | Render scale | GPU ms/frame | LPIPS vs scale 1 | PSNR vs scale 1 |
  |---|---|---|---|
  | 1.0 | 29.1 | — | — |
  | 0.75 | 22.9 | 0.027 | 42.7 dB |
  | 0.55 | 18.6 | 0.049 | 38.8 dB |
  | 0.41 (1.1 px/cell) | 16.2 | **0.106** | 35.5 dB |
  | 0.27 | 14.4 | 0.24 | 31 dB |
  | 0.22 | 13.8 | 0.32 | 30 dB |

  - **Correction:** "1.1 px per grid cell is visually lossless" holds for the soft, magnified teaser only. A real 12 MP photo has detail finer than a grid cell, and at 0.41 it is visibly blurred.
  - Cost hardly depends on scale: about 13 ms of per-splat geometry remains even at 0.22.
  - **Thresholds:** 8/255 and 16/255 keep 612k and 603k splats against 618k, for 16.0 and 15.4 ms against 16.2. Not worth it; 4/255 stays (64.7 / 60.3 dB, LPIPS ≤ 0.0002 against the unpruned scene).
- **Sharp when still:** the offscreen target is now allocated at full size, and the render scale only picks the region drawn and upsampled. So the scale is a per-frame choice with nothing recreated, at no cost: 16.3 ms at 0.41, as before.
  - The engine draws at the motion scale while the eye moves, and at **scale 1.0 on the frame where it settles**. The still wallpaper, which is what is on screen most of the time, is full quality; the 29 ms frame is paid once per settle.
  - Pruning stays at the motion scale (7.5 s): rendered at full resolution, the scene pruned at 0.41 matches the unpruned one at 64.7 / 60.3 dB, LPIPS ≤ 0.0002. Pruning at full resolution keeps 620k against 618k and takes 17 s.
- **Lesson:** `am force-stop` of the package makes Android drop the live wallpaper (`SET_LIVE_TO_CLEAR`); the sweep removed the user's wallpaper this way. `RenderBenchActivity` now runs in its own `:bench` process, and `render_bench.sh` no longer force-stops.
- **Gaps:**
  - The scene from the first app run predates the fit, so it's still unpruned. Scenes generated from now on are fitted.
  - No in-app tilt preview; the system preview stands in.
  - Plain views until the Compose UI.

**App, first Compose version (2026-11-05)** [`MainActivity` in Compose with Material 3 (BOM 2026.09.00, activity-compose 1.13.0); `:wallpaper` now compiles against SDK 37 (Compose 1.12 requires it), target stays 36]:
- **Layout:** large top app bar; "New scene" extended FAB using the system photo picker (`PickVisualMedia`); a card while the model is missing; a progress card while generating (fed by the service's broadcasts; generation continues in its notification); a two-column library of generated scenes. Each card shows the source photo (`ImageDecoder`, EXIF-upright), the date, Set and Delete (delete confirms, and is disabled for the current wallpaper), and a "Wallpaper" badge on the current one. Dynamic colour; AMLR notice at the end.
- **Confirm-only switching:** "Set" marks the scene pending (`Scenes.setPending`) and opens the system live-wallpaper preview, whose engine shows the pending scene. The wallpaper scene changes only when the system creates a non-preview engine, which happens when the user confirms there (`Scenes.commitPending`, pending choices expire after 10 minutes). Backing out of the preview leaves the wallpaper as it was.
- **Checked by the user on the Pixel 9:** the library shows their scenes; backing out of the preview keeps the current wallpaper; confirming applies the scene and the badge moves.
- **In-app model install (2026-11-05)** [`ModelInstaller`]:
  - "Install model" (or "Reinstall model") opens the system folder picker (`OpenDocumentTree`). The user copies the bundle folder to the phone any way they like: USB file transfer, Drive, Files.
  - The installer checks `manifest.json` (format 1, model id, all six stages, `LICENSE_MODEL` present, byte counts). It copies each stage to a `.part` file while hashing it, verifies the SHA-256, and only then replaces the installed file. So a failed install keeps the old model.
  - `spconv bundle` now writes all six stages, and `spconv fp16` copies the weightless `compose`. The fp16 bundle's manifest was regenerated: the old one still listed the ViT sizes from before the LayerNorm fix.
  - **Checked by the user on the Pixel 9:** reinstalled from `Download/sharp-fp16-gpu`.
- **Per-scene depth (2026-11-05):**
  - "Depth" on a scene card: a slider from 25% to 100% of SHARP's motion range (default 50%), stored in `<scene>.json`.
  - The range changes the reachable eyes and the overscan, so applying refits the scene from `<scene>.full.spscene` (`Scenes.refit` → `ScenePrep`, about 6 s).
  - The engine reads the intensity per scene, and reloads a scene whose file changed in place (mtime).
  - **Checked by the user:** the depth change is visible. Log: refit in 6.3 s (1,179,021 → 536,330 splats), overscan zoom 1.111 → 1.079.
- **Share, cancel and wallpaper options (2026-11-05):**
  - **Share target:** "Make spatial wallpaper" in the share sheet for images (`ACTION_SEND image/*` on `MainActivity`, `singleTop`). A shared photo goes straight into generation, or gets a message if the model is missing or a scene is already being made.
  - **Cancel:** in the progress card and in the notification. The first version was polled between steps and patches, which the user found delayed by seconds while a model loaded: a LiteRT load is one blocking native call.
    - The service now handles cancel at once: it reports "Cancelled", deletes the job's photo copy and partial scene files, removes the notification and ends its `:generate` process. The process exists only to generate, so nothing else is affected.
    - A failed run cleans up the same way, so the library never shows half-made scenes.
  - **Wallpaper options** (app-wide, read whenever the wallpaper is shown):
    - "Save battery while moving": motion frames at the detail-based scale (`renderScaleFor`), the still frame full resolution.
    - "Ignore small hand movements": the wake threshold rises from 1 to 4 px, so tremor alone doesn't start rendering.
  - **Checked by the user on the Pixel 9:** sharing from Google Photos; cancel is instant during a model load; both options behave as described.
- **Separate home and lock scenes (2026-11-05):**
  - One wallpaper service. Each engine knows its screen from `getWallpaperFlags()` (API 34+); a lock-only engine draws the lock scene, falling back to the home one.
  - On API 36+, the preview engine's `onApplyWallpaper(which)` commits the pending scene to exactly the screens chosen in the system preview (Home, Lock or both). API 35 commits in the new non-preview engine, from its flags.
  - Cards show "Home", "Lock" or "Home + lock"; neither can be deleted while in use. This replaces §5.1's two-service plan for API 35.
- **Focus point (2026-11-05):**
  - "Focus" on a scene card shows the photo; the user taps what should stay still. The depth there is the 20th-percentile depth of the opaque splats within 1.5% of the photo's width of the tap, seen from the centre eye, so the front surface wins.
  - The scene is refitted around it: the pruner frames with that look-at depth and writes it into the fitted scene's header. The renderer, overscan and motion scaling follow from the header, with no renderer change. "Reset" goes back to SHARP's default (max(2 m, q10)).
  - Settings `<scene>.json` now holds intensity and focus, and a refit applies both.
- **Checked by the user on the Pixel 9:** a home scene and a different lock scene; focus on the subject keeps it still while the rest moves around it.
- **Always-on display: not supported (user decision, and the battery reasoning above).** With `supportsAmbientMode` the wallpaper would stay visible in AOD (lit OLED pixels, possibly rendering for hours a day); the default black AOD with the clock costs almost nothing.
- **Tilt preview and subject focus (2026-11-05):**
  - **`ScenePlayer`:** the wallpaper engine's core (scene and settings, framing, tilt camera, sensors, render loop with the 30 fps cap and the sharp settle frame, options, logging) moved out of the engine. The engine keeps only wallpaper-specific parts: home/lock scene choice, pending commits, launcher pages and zoom, and Material You colours.
  - **Preview:** tapping a scene card opens `ScenePreviewActivity`, full screen with its own `ScenePlayer`, so it looks and moves exactly like the wallpaper. Depth and focus can be judged before setting.
  - **Subject focus:** `SubjectFocus` segments a 512 px upright copy of the photo with ML Kit Subject Segmentation (`play-services-mlkit-subject-segmentation` 16.0.0-beta1; the model is a Play services module fetched on first use). The focus is the 20th-percentile depth of the opaque splats whose centre-eye projections fall in the subject mask (confidence ≥ 0.5), the subject's front surface.
    - No subject (under 1% of the photo, or under 100 splats): SHARP's default focus.
    - It runs automatically after each generation, before the fit (focus saved in the scene settings), and through "Focus on the subject" in the Focus dialog.
  - **Checked by the user on the Pixel 9:** the preview moves like the wallpaper; subject focus works from the dialog and on a new scene (subject covering 13% of a photo).
  - The very first use failed: ML Kit reported it was still waiting for the module download, after `installModules` had returned. It now retries for up to 30 s. That path is untested, because the model is already on this phone.
  - Not attempted: filling the photo's edges instead of overscan-cropping them (needs inpainting beyond the border); merging tiny splats (renderer research; to evaluate with the regression test).
- **Fixes from the user's daily testing (2026-11-06):**
  - **The lock screen view sometimes jumped from one end to the other on wake.**
    - Cause: tilt came from `getOrientation` Euler angles. Near upright (pitch → ±90°), roll is ill-defined and flips by up to 180°, and a phone picked up from the desk passes through that range.
    - Fix: tilt is now the rotation from a reference attitude to the phone, about the phone's own axes, from quaternions (`getQuaternionFromVector`, rel = conj(ref)·now), so there is no gimbal lock and no wrap-around. The reference follows by normalised lerp with the same 3 s time constant. The directions match the old mapping where it worked (lying flat: roll = ω_y, pitch = −ω_x).
    - On wake the view continues from its pre-sleep position and eases to the centre with the re-centring, instead of sliding over.
  - **New option "Reverse left-right motion"** (flips the sideways tilt).
  - **"Reinstall model" overlapped the licence text:** a lazy-grid item stacks its children; they are now in a column.
  - **Checked by the user on the Pixel 9:** layout fixed, reverse works, directions unchanged. The wake behaviour needs longer use to judge, since the jump was rare.
- **App polish (2026-11-06):**
  - **App icon:** adaptive (`mipmap-anydpi/ic_launcher.xml`): two stacked photo layers, the front with mountains and a sun, on deep blue. A monochrome layer is included for themed icons.
  - **First-run screen:** what the app does (on-device, about a minute per scene, nothing uploaded; depth and focus with preview; draws only while moving) and the model install with a wavy progress bar. Shown once.
  - **Material 3 Expressive:**
    - Material 3 is pinned to **1.5.0-beta02** (2026-10-21) over the BOM's stable 1.4.0, which has no Expressive components.
    - Used: `MaterialExpressiveTheme` with `MotionScheme.expressive()`, `LoadingIndicator` while creating a scene, `LinearWavyProgressIndicator` for the model install, the Cookie shape for the welcome icon, a "+" icon on the "New scene" FAB.
    - **`ButtonGroup` was dropped:** in beta02 it crashed measuring its overflow in the half-width scene cards (`ButtonGroupMeasurePolicy`: maxWidth < minWidth). The cards now have "Set" plus a ⋮ menu (Depth / Focus / Delete).
  - **Checked by the user on the Pixel 9:** icon, first-run screen, "New scene", the card menu.
- **Framing with a lock-screen clock overlay (2026-11-06):**
  - **Per-scene frame offset** (`Settings.frameX/frameY`, source px): which part of the photo the screen shows, instead of always the centre.
  - The renderer shifts its principal point (`setFrameOffset`: cx = w/2 − offset·f/focalPx), and the on-device pruner applies the same shift, so the fitted scene keeps the right splats.
  - `overscanZoom` takes the offset off that side's border margin. `frameSlack` gives the largest offset per axis that keeps the photo's edge hidden at the motion limits without extra zoom. A landscape photo on a portrait screen has plenty sideways, none vertically.
  - The wallpaper's colour thumbnail uses the framed crop.
  - **Editor:** "Frame" in the card menu. The photo is shown with everything outside the screen's window dimmed. The window can be dragged within the slack. A mock lock-screen clock (time and date, upper fifth) shows whether the subject would sit behind the clock. Apply refits; "Centre" resets.
  - **Checked by the user on the Pixel 9:** the wallpaper shows the chosen part, with no edges while tilting.
- **Accessibility (2026-11-06):**
  - Scene thumbnails are labelled "Scene from <date>, home / lock screen wallpaper", and the card's click action is "Preview".
  - Option rows are single toggles (`toggleable`, role Switch): one touch target, with the title, explanation and state read together.
  - Generation progress is a polite live region, so TalkBack announces the steps.
  - The Frame editor has accessibility actions ("Move frame left / right / up / down", a fifth of the slack each), since dragging isn't usable with TalkBack.
  - The tilt preview has a description.
  - Checked on the Pixel 9 through the accessibility tree; not tried with TalkBack itself.
- **Large screens and foldables (2026-11-06):**
  - The library grid is adaptive (min 160 dp per card): two columns on the phone, more on tablets and unfolded foldables.
  - **Per-screen-shape fits:** each fit records the screen size it was made for (`Settings.fitW/fitH`).
    - On a surface whose aspect differs by more than 2% (an unfolded foldable, a tablet, another display size), `ScenePlayer` shows `<scene>.v<w>x<h>.spscene`. If that doesn't exist, it fits it from the unpruned copy in the background (about 6 s, the existing fit shown meanwhile) and switches.
    - A refit for new settings deletes the variants.
    - The framing is clamped to each shape's slack (`ScenePrep`, `ScenePlayer`).
    - Settings and the unpruned copy are found by base name, so variants share them.
  - **Not tested on a device:** the user declined a temporary `wm size` change, and no foldable or tablet is at hand. Checked: same-shape behaviour is unchanged on the Pixel 9. Scenes fitted before this change have no recorded size and don't get variants until refitted.
- **Still open:** testing the variant path (`adb shell wm size 1080x1600`, or a foldable); moving to stable Material 3 1.5 when it ships.
- **Static checks (2026-11-15), Android lint on all modules and an accessibility read of the Compose code:**
  - **35 lint errors -> 0.** 18 `NewApi`: Android 16 APIs called without a version check while the minimum is Android 15. Scene creation would have crashed on Android 15 (the segmented progress notification) and on 16.0 before QPR1 (`setRequestPromotedOngoing`, API 36.1). Now Android 15 gets a plain progress bar, the Live Update request is made from 36.1, and the per-instance description code is marked `@RequiresApi(36)` (only the system calls it, on 36+). 4 `NonObservableLocale`: the clock mockups read the language once; they now follow the configuration. 12 `HalfFloat`: false positives (correct fp16 decoding and packing), suppressed with a note.
  - **Warnings fixed or explained:** primitive state holders instead of boxed ones; the big clock's font through configuration-aware resources; the static player reference (cleared on pause and dispose) and the render bench's locked orientation suppressed with notes. Left as they are: `commit()` for preferences the wallpaper process reads, `targetSdk` 36 (37 changes behaviour and needs device testing), framework `ExifInterface`, `UseKtx` style hints, vector path length.
  - **Accessibility:** icon buttons all labelled, library tiles announce their scene and offer Open and Select, the editor's tap-to-focus has an equivalent action. Three fixed heights clipped large text (the model status chip and the Home/Lock badge at 28 dp, the editor's top row at 64 dp); they are minimum heights now. Still to do on a device: 200% font and TalkBack.
  - Checked on the Pixel 9 by the user: scene creation and its segmented progress notification work as before.
- **Platform pass (2026-11-14):**
  - **Big clock measured.** With the user's permission, the keyguard's layout was read on the phone, filtered there to the clock and date nodes' classes and bounds (no text, no screenshot, nothing else pulled). Pixel 9, 1080 x 2424: hours ink y 721-1116 and minutes 1137-1532, two digits per row in fixed-width cells centred at x 435 and 690 (a "1" stays centred in its cell), a digit 395 px tall; the date-and-weather row centred below, y 1496-1622; the At a Glance card at the top, y 265-538. The editor's Big clock view had the clock about 400 px too high, digits about 20% too small and the date at the top left. `LargeLockClock` now draws the digits on a canvas, scaled by a "0"'s ink height, on the measured rows and cells, and the date centred on the date row. After two rounds of the user's review: weight 400 (500 read as bold) and the font's display optical size (`opsz` 144: a "1" 0.34 as wide as tall, as measured, against 0.31 at the default) at natural width (squeezing to the measured widths looked too narrow). This font's "0" is wider than Pixel's clock face, so two wide digits are pushed apart to keep the measured 12 px gap. The user: "Looks right".
  - **Stable Material 3 1.5:** not out (1.5.0-rc01 is still the newest).
  - **Smaller screens and foldables:** still untested; the user declined both a temporary `wm size` and a desktop emulator.
  - **Always-on display:** stays unsupported (the user confirmed the earlier decision).
- **UI pilot (2026-11-06, branch `ui-pilot`)** after an external design spec (`UX_DESIGN_SPEC.md`). `master` keeps the previous UI for rollback.
  - **Taken from the spec:**
    - **Editor:** `SceneEditor`, shown inside `MainActivity` and cross-faded with the library, replaces the preview activity and the Depth, Focus and Frame dialogs.
      - **Opening and back:** the live view fades in from black after its first frame. Predictive back shrinks the editor (scale 0.9, rounded corners) over a full-resolution still of the scene.
      - **Live editing:** it plays the unpruned scene with the settings applied live (`ScenePlayer.startEditing`/`edit`; the native renderer's focus is now settable). The fitted scene is remade once, on leaving or on "Set wallpaper".
      - **Gestures:** tap sets the focus, with a ring. Drag tilts by hand (`TiltCamera.setManual`), or moves the framing while Frame is open, with a mock lock-screen clock.
      - **Controls:** a vibrant `HorizontalFloatingToolbar` (Focus, Depth, Frame) opens non-modal panels. The Depth panel shows "Best for this photo" from automatic Depth, which is measured again after focus or framing changes.
      - **Colours:** taken from the scene's photo (Material Color Utilities `SchemeContent`, from Material Components 1.13.0) and animated with the effects spec.
    - **Library:** tiles in the screen's true aspect, cropped around each scene's framing, with "Home"/"Lock" badges and corners that tighten when pressed. Also a `LargeFlexibleTopAppBar` ("Spatial") with Settings, an extended "Create" FAB that collapses on scroll, a generating tile with plain-language progress, a `MaterialShapes` empty state, and snackbars for messages.
    - **Settings screen:** grouped Android 16-style list for the three wallpaper options, the model and About.
    - **Reveal, light version:** a new scene opens in the editor (if the app is in front) with one tilt sweep, "Your scene is ready" and a confirm haptic. Under reduce motion there is no sweep.
    - **Frame views:** the lock screen's clock (small, as measured), its big clock (shown with no notifications; approximate geometry) or a sketch of the home screen.
    - **Light effects (renderer):** a band of light at one depth, set per frame (push constants `debug.z/w`). After a new focus it lights what stays still (1.1 s); the reveal sweeps it from near to far. Off under reduce motion.
    - **Library extras:** long-press to select several scenes and delete them (the wallpaper in use is kept). A "Spatial Wallpaper" wordmark in the top bar: two layered `MaterialShapes` and Google Sans Flex at two weights, from the dynamic scheme.
    - **Editor extras:** "Discard changes" while Focus, Depth or Frame are unsaved (Back saves). On returning to the app, the last frame (PixelCopy) covers the live view until it draws again, instead of a black frame.
    - **Generation notification:** Android 16 `ProgressStyle` with one segment per stage and the app's forward-only progress, requested as a Live Update.
    - **Splash and smoothness:** the splash icon's two layers tilt once in parallax. A hand-written Baseline Profile with ProfileInstaller (release builds only; debuggable builds ignore it). Library scroll on a release build: 1% janky frames, p50 5 ms, p95 10 ms.
    - **Accessibility:** reveal announced to TalkBack, multi-select semantics, the primary button grows with large text. Not checked with TalkBack or at 200% font on the device.
    - **Fixed along the way: the eye's spring diverged on slow frames.** It was one semi-implicit Euler step per frame at stiffness 12, unstable once a frame took about 80 ms or more. After a wake, face unlock shares the GPU and the first frames took 60-316 ms; the eye swung 0.07, -0.06, 0.28 ... -13 m and the wallpaper shook and broke up until frames sped up. It now integrates in substeps of at most 1/240 s. The editor's motion frames also use the detail-based render scale, because the unpruned scene costs about 4x the fitted one at full resolution.
    - **Fixed: the lock-screen wallpaper could freeze until set again** (reported 2026-11-07, not caught in a log). The renderer skipped frames silently when Vulkan failed: an out-of-date swapchain was never remade, a lost device or surface never rebuilt, a failed renderer creation or resize never retried. The camera also counted those frames as drawn, so every later frame failed the same way. Now the swapchain is remade on `VK_ERROR_OUT_OF_DATE_KHR` or a suboptimal present. A lost device or surface makes a new renderer on the same surface, and failed creations retry every second while frames are wanted. Only presented frames count. The lock-screen check is also repeated 0.4 s and 1.5 s after a screen or visibility event, in case the keyguard state lags. Engine and recovery events go to a persistent log: `adb shell cat /sdcard/Android/data/dev.spatialwallpaper.wallpaper/files/events.log`.
    - **"Set wallpaper" asks home, lock or both first.** Where this app's wallpaper already runs on the chosen screens, the scene is set directly (`Scenes.setChosen`; the engine follows it when next shown), with no system screen. A screen that doesn't run it yet goes through the system's live-wallpaper preview, which asks again: only the system may install a live wallpaper (`setWallpaperComponent` is a system API), and its preview can't be preselected. Home only is never direct when one engine draws both screens.
    - **Picker thumbnail:** `res/xml/wallpaper.xml` names `drawable-nodpi/wallpaper_thumbnail.png` (512 px, the launcher icon's shapes on its blue gradient). Without one, the system's live wallpapers page showed an empty tile. A layer-list drawable didn't show there; a bitmap does.
    - **Generation killed for memory (2026-11-07).** Twice, Android's low-memory killer ended the `:generate` process mid-run (ApplicationExitInfo reason LOW_MEMORY, RSS 3.3-3.6 GB, other apps open). The app never noticed: its progress stayed stuck and the notification vanished with the process. Now the app binds to the service while it is open. A death without a result ends the progress, deletes the half-made files and says why (from the exit reason), also on returning to the app. The binding also gives the process the app's foreground priority while the app is in front.
      - **Night of 2026-11-08: four more low-memory kills in five minutes**, two with the app in front (importance 100). Before them the phone had about 1.8 GB available and its swap was nearly full. Making room: the wallpaper's renderer (scene, per-frame buffers, render target, Vulkan device) is now freed 5 s after the wallpaper is hidden and remade when shown. The surface keeps its last frame meanwhile. The process's GPU memory went from 354 MB on the lock screen to 7 MB once hidden. The library's thumbnail cache is also emptied when the app goes to the background (`onTrimMemory`, UI hidden).
      - **Tried and dropped: loading stages one at a time when memory is short.** One run with 2.5 GB available still peaked at 3.7 GB RSS: the peak is in the decoder stages, not the background loads. It was also slower (54 s for SHARP; `load_image_vit` 14.5 s and `gaussian_decoder` 11.5 s under memory pressure).
    - **Fixed: P3 photos looked washed out in 3D.** SHARP is fed the photo's raw values (as ml-sharp's `load_rgb`), so a Display P3 photo gives splat colours with P3 primaries. The renderer showed them as sRGB, desaturated next to the colour-managed thumbnails. Now `Scenes.isDisplayP3` (from the photo's header, so existing scenes too) makes the project pass convert linear P3 to linear sRGB, clipped. The push constants have a `color` vec4 (128 bytes, the guaranteed maximum). Thumbnails and the editor's photo also drop Ultra HDR gain maps, to match the SDR render. Of the four scenes on the phone, one photo was P3 and one Ultra HDR.
    - **From the spec, 2026-11-08:**
      - "Export as .ply" in the editor's overflow menu writes the unpruned scene as ml-sharp's `save_ply` does, to a file the user picks (`ScenePly`). Scales and rotations are recovered from each stored covariance by Jacobi eigen-decomposition (round trip exact to 5e-12 on 2,000 random covariances); colours are sRGB spherical-harmonic DC terms.
      - The low-memory message has "Retry": the photo copy is kept until the message is dismissed.
      - The Frame view (Lock, Big clock, Home) is remembered per scene.
      - The reveal's light band uses the scene palette's tertiary colour at lower strength (0.4); the focus tint stays warm white (`color.yzw` push constant).
    - **App UX, 2026-11-08 (phase 3):**
      - **Framing before generation** (`FramingScreen`): after the photo picker, the whole photo with a screen-shaped window to drag (scrim outside, edge haptic, Centre, Create scene / Cancel). The offset goes into the generated scene's settings, its automatic Depth and its fit.
      - **Onboarding on two pages:** a layered landscape swaying in parallax (still under reduce motion) with "Bring your photos to life", then model setup with the licence folded away. Settings › About › Show introduction shows it again.
      - **Motion tool** in the editor: "Tilt needed" per scene (`Settings.fullTilt`, 0.2–0.6 rad, default 0.35), used by the wallpaper too.
      - **Settings:** re-centring speed (Quick 1.5 s / Normal 3 s / Slow 6 s), Remove model (with confirmation), the app's version.
      - Not done: the on-device accessibility check (200% font, TalkBack walkthrough), skipped by the user for now.
    - **Type and polish:** Google Sans Flex (bundled variable font, SIL OFL; licence in `assets/licenses`) across the type scale, including the emphasized styles. Haptics: focus tick, slider ticks, tilt limit, confirm, switch toggles. Material 3 1.5.0-rc01.
  - **Left out, with reasons:**
    - **"Fast" generation quality:** the 21-patch mode was dropped.
    - **Frame-rate setting:** 30 fps cap by decision.
    - **`.ply` import and "Undo" after setting a wallpaper:** no import path, and no reliable restore. (Export was added.) **Undo: not wanted by the user (2026-11-18).**
    - **Importing public splat scenes (researched 2026-11-15, set aside by the user):** feasible (SuperSplat's downloadable gallery, Hugging Face datasets; standard PLY at ~240 B/splat, SuperSplat compressed PLY at 16 B, Niantic SPZ at ~64 B, MIT), and real multi-view geometry would beat SHARP's guessed disocclusions. But a 360° capture has no "photo" viewpoint (each needs one chosen, near the capture path), scenes run 1-5 M splats (0.25-1.2 GB), object captures leave empty backgrounds, the SH colour would be dropped, and licences vary per file.
    - **Navigation 3, list-detail panes and shared-element transitions:** they need a navigation rebuild, and can't be tested without a foldable.
    - **Living thumbnails:** tried and removed. The near layer cut from a coarse depth grid looked too low quality.
    - **Tile-to-editor zoom (shared bounds):** tried and removed. The still photo shows the scene head-on, so the live view jumped to the phone's tilt when it took over.

---

## 7. Architecture

```
:app            Compose UI, navigation, ViewModels, Photo Picker, share target
:wallpaper      WallpaperService/Engine, sensors, per-instance (WallpaperDescription) state
:render         C++ Vulkan splat renderer + baked-mesh path (JNI), shared by app & wallpaper
:generation     SceneGenerator interface
   └─ sharp     staged LiteRT pipeline (NPU/GPU/CPU) + C++ pre/post, model-bundle loader
tools/convert   desktop Python: download weights → split → export → quantize → AOT compile → bundle
:sceneformat    .spscene read/write, PLY import, pruning/sorting/packing (C++ + Kotlin API)
:data           Room DB of scenes, DataStore settings, model-pack manager
:benchmark      Macrobenchmark + on-device ML/render microbenchmarks, golden-image tests
```

Kotlin, Coroutines/Flow, Hilt, Gradle version catalog. `targetSdk 36`, `compileSdk 36`, **`minSdk 35`**, with API-36 features gated. ABI: arm64-v8a only.

---

## 8. Quality bar: how we prove "rivals Apple"

- **Golden references:** desktop `ml-sharp` FP32 → PLY → renders along fixed trajectories, using SHARP's own camera code.
- **Regression test, in place (2026-11-05)** [`tools/bench/regress.sh`, `spconv regress`]:
  - Generates the teaser on the Pixel 9 twice; the warm run is timed.
  - Checks against the desktop scene:
    - splat count within 1%;
    - near / focus depth and motion budget within 5%, far depth within 15% (a noisy q0.999 tail);
    - LPIPS ≤ 0.01 at the centre eye and ≤ 0.03 at four eyes at ±½ L, each scene with its own camera and budget;
    - warm wall time ≤ 40 s.

    Writes a JSON report and exits non-zero on failure.
  - **Today: PASS** (LPIPS 0.003 centre, 0.010–0.018 moved; 33.4 s).
  - **Replaying the morning's broken fp16 build** (the LayerNorm overflow) **fails 11 of 12 checks**: near depth off 40%, LPIPS 0.40–0.54 at the moved eyes, 54.7 s. Its centre view alone scored 0.023, a narrow fail: flat depth looks right head-on. The off-centre eyes are what catch geometry errors.
- **Spike: crop focal length and auto-depth (2026-11-06)** [scratchpad scripts on the user's 4 app scenes plus the teaser; numbers only; `FOCAL=` override added to `tools/bench/generate.sh`]:
  - **Crop focal, measured.** A 50% centre crop of a Pixel 9 photo was made with its EXIF kept, as a crop that preserves metadata would. SHARP's rule then gives f = 1416 px instead of the true 2833 px. Three scenes were generated on the phone: the full photo, the crop with the default f, and the crop with `FOCAL=2832.7`. Each was compared with the full scene over the crop's window.
    - **SHARP's depth does not depend on f.** Both crop scenes have the same depth map: scale-invariant log RMSE 0.154 against the full scene, and relief 7.9 against 8.9 for the full scene. The centre views are the same too (LPIPS 0.037 for both). f only sets the lateral scale of the unprojection, and the renderer uses the same f. **So a wrong f is a wrong parallax strength:** the pixel shift for an eye move is f·Δ/z. A 50% crop moves half as much, as if the Depth slider were at half.
    - **Moved views (±½ L) against the full scene:** LPIPS 0.376 (worst 0.441) with the default f, 0.199 (worst 0.244) with the corrected f. The correction halves the error. The remaining 0.2 is SHARP predicting from less context, not the focal length.
    - **Detection is possible.** In the synthetic crop, `PixelXDimension`/`PixelYDimension` keep the original size (3072×4080 against an actual 1536×2040). A mismatch means a crop, and f_px = f35 × original diagonal / 43.27. **Not yet verified:** whether a real Google Photos crop keeps or rewrites these tags. One cropped photo from the user settles it.
  - **Auto-depth, measured.** Each unpruned scene was rendered with white splats from the four extreme tilt corners at Depth 0.25–1.0. Holes are the pixels with coverage below 0.9 in the central 80% of the portrait screen window.
    - **Holes are rare:** at most 1.1% even at Depth 1.0. SHARP fills disocclusions with stretched splats rather than leaving holes, so holes are a weak proxy for "looks bad".
    - **They still vary per photo, and they ranked the user's own choices correctly.** Worst corner at Depth 0.5:

      | Scene | Holes at Depth 0.5 (worst corner) | Depth the user chose |
      |---|---|---|
      | 2928 | 0.31% | 0.25 |
      | 8036 | 0.28% | 0.25 |
      | 1273 | 0.09% | 0.35 |
      | 2091 | 0.08% | 0.40 |
      | Teaser | 0.00% (holes start at 1.0) | — |

      The ordering matches on all 4, but n = 4 is thin evidence. The user chose below the 0.5 default every time.
    - **Takeaways:**
      - The default Depth should drop to about 0.3.
      - A per-scene auto value, from the depth at which worst-corner holes cross a threshold, is promising. The threshold needs more photos with a chosen Depth to calibrate; at 0.1% it gives the right order but values about 0.15 too high.
      - Because a wrong f is a parallax scale, a hole-based auto-depth also partly compensates for a wrong focal length. That makes a learned focal estimator for photos without EXIF low priority.
  - **Shipped from the spike:**
    - The default Depth is now 0.3. Scenes with a saved Depth keep it.
    - `loadPhoto` uses the original frame's diagonal when the EXIF size shows a crop: a different aspect ratio, fitting inside the original. A same-aspect size change is treated as a resize and keeps SHARP's rule. A centre crop that keeps the aspect, like the spike's own, cannot be told apart from a resize and stays uncorrected.
    - **Verified on a real Google Photos crop:** a 2068×3125 crop of a Pixel 9 photo kept `PixelXDimension`/`PixelYDimension` at 3072×4080. Its focal length is now 2833 px, where the old rule gave 2078 px: about 36% more parallax, as the camera actually took it.
    - That scene costs 31.8 ms of GPU per frame at full resolution, against 29.2 ms for an uncropped 12 MP scene: 801k fitted splats against 651k.
    - **Found along the way:** twice, the lock-screen wallpaper engine rendered behind the app's preview, which made both stutter (p95 95–129 ms). The cause wasn't reproduced; normal unlocks and app updates hide the engine correctly. Now the preview takes the GPU for itself (`ScenePlayer.setExclusive`), and the engine logs its visibility changes, so a repeat names the trigger.
    - **Cause found (2026-11-06):** a continuous log capture reproduced it. While a generation loaded its models, with the phone unlocked and the app in front, the system called `onVisibilityChanged(true)` on the lock-screen-only engine. `dumpsys window` showed its window marked visible but its surface not shown. The engine then listened to the tilt sensor and rendered unseen until the next real hide, costing battery the whole time.
    - **Fix:** a lock-screen-only engine (not the system preview) renders only while `KeyguardManager.isKeyguardLocked` and the screen is interactive. It re-checks on every visibility call and on screen on, screen off and `USER_PRESENT`, since the permission for keyguard-state callbacks is system-only.
    - **Verified on the Pixel 9:**
      - **The same generation:** a stale "visible" arrived and the tilt sensor was never registered. The old build registered it at that moment.
      - **Lock and wake:** it renders on the lock screen.
      - **Unlock:** `USER_PRESENT` stops it 0.5 s before the system's own hide.
- **Automatic Depth (2026-11-06)** [`AutoDepth`, `ScenePruner.measureHoles`; measured on the Pixel 9]:
  - **Measurement.** The pruner's per-eye pass (`prune.cpp` `renderView`, now shared by pruning and this measurement) renders the unpruned scene as the wallpaper frames it: screen at render scale 0.4, the scene's focus and framing, and the overscan zoom for each Depth. It renders from the four tilt corners at Depth 0.25, 0.35, 0.5, 0.7 and 1.0, and counts holes (transmittance > 0.1) in the inner 80% of the screen. About 3 s per scene. The refactored pruner writes byte-identical fitted scenes at the same speed (5.2–5.9 s).
  - **Two limits:**
    - **Holes:** the worst corner stays under 0.08% of the window.
    - **Slide:** the nearest or farthest content, relative to the focus, moves at most 7% of the screen width at full tilt.

    The Depth is the largest 0.05 step that passes both, never below 0.25.
  - **Calibration on the user's 4 hand-tuned scenes** (in-sample, so new photos are the real test):
    - The hole limit alone gives 0.25 / 0.25 / 0.35 / 0.45 against the user's 0.25 / 0.25 / 0.35 / 0.40.
    - At their chosen Depths their content slid 4.3–7.0% of the screen width, which set the slide limit.
  - **Why holes alone failed:** on a close selfie (near 0.28 m), subject detection failed at generation, so the focus stayed at SHARP's 2 m. Heavy smearing then covered the holes instead of opening them: holes stayed under 0.06% up to Depth 1.0, and generation chose 1.0. With the slide limit that scene gets about 0.35, or 0.40 with the face in focus.
  - **Where it applies:**
    - **New scenes:** chosen at generation, after subject focus and before fitting.
    - **Depth dialog:** shows "Best for this photo" with a "Use it" button. Older scenes are measured when it first opens, and the value is remembered for that focus and framing.
    - **Focus or framing changes:** a scene still on its automatic Depth gets it measured again and applied.
  - **Subject focus at generation never worked:** ML Kit initialises itself through a content provider in the app's main process only, and generation runs in `:generate`, so `SubjectFocus` failed there with "MlKitContext has not been initialized". It worked later from the app (main process), which is why the selfie's focus arrived only after generation. `SubjectFocus` now initialises ML Kit itself. Verified: a generation from the teaser found the subject (35% of the photo, focus 0.75 m).
  - **Checked on the phone:**
    - A generation through `SceneGenerationService` (via the `--es generate` bench hook) measured, chose and fitted the scene at the chosen Depth.
    - The Depth dialog showed the stored value at once.
    - A focus reset measured again and refitted.
  - **Calibration data keeps accruing:** each scene's settings keep the automatic Depth and the measured holes next to the Depth in use. With 10–15 scenes where the user changed Depth, refit both limits.
- **SHARP improvements pilot (`sharp-pilot` branch, 2026-11-09)** [measured; the user's `SHARP_IMPROVEMENTS.md`; 5 of the user's 12 MP photos generated on the Pixel 9, numbers only; centre-eye renders at half resolution against the area-averaged photo; `aa_ab.py`, `score_pairs.py`, `a6_measure.py` in the session scratchpad]:
  - **A1, anti-aliased input resize: dropped, it makes scenes softer.** The phone's resize matched PyTorch's `antialias=True` to 3e-7. Against the photo, averaged over the 5 scenes: LPIPS **0.066 → 0.104** (worse on every photo), detail kept (mean gradient vs the photo) **83% → 62%**. PSNR rose 31.6 → 32.4 dB only because PSNR rewards blur. SHARP evidently expects ml-sharp's aliased bilinear input; a smoother input gives smoother splats.
  - **A6, colour match: nothing to fix.** The mean colour error of the centre render is at most 1.3/255 per channel. A 3×4 linear-RGB fit, applied to the splat colours and scored on held-out rows, gave no gain (PSNR −0.01 to −0.18 dB, LPIPS unchanged).
  - **A6, needles and floaters: invisible.** Splats more than 20× longer than wide and over 2 cm long: 56–830 per scene, 9–530 of them visible. Removing them changes at most 0.09% of pixels by more than 8/255 at any eye (LPIPS ≤ 0.0005). Visible low-opacity splats (< 0.02): 43–500 of about 1.1 M. Importance pruning was already in place (§5.2).
  - **A3, edge snapping: little to fix so far (one photo).** On one of the user's photos, SHARP's strong depth edges (relative disparity change > 5% per px at 1536²) sit a median **1 px** from a colour edge (top 9% luma gradient); 29% are more than 3 px off, against 71% of random pixels. A guided filter (as the doc proposes; `DepthEdits.snapEdges`, run in 128-row strips (~20 MB), unit-tested equal to the whole-image filter) **cannot move an edge**: on a synthetic disc whose depth edge is 6 px off its colour edge, it sharpened the depth edge where it was. A colour-weighted median, which can move edges, only took the >3 px share from 29% to 27%: the remaining offsets look like real depth edges without a colour edge. **All 5 photos (2026-11-10, phone dumps):** depth edges more than 3 px from a colour edge: 28.5 / 29.6 / 21.5 / 53.8 / 53.7%; with the colour-weighted median (r = 8, σc = 0.06): 24.8 / 27.5 / 14.7 / 50.6 / 50.5%. A gain of 2–7 points for an extra pass of about 1–2 s, with the risk of moving edges where foreground and background share a colour. **Not worth building**; the guided filter and its Lab switch go.
  - **A2, depth TTA: SHARP's depth changes noticeably when the photo is mirrored.** Mirrored run (`MIRROR=1`, un-mirrored) against the plain one, all 5 photos: an overall scale difference of −1.4 to +3.6%; after removing it, a median local difference of 1.8–2.4%, and **10–14% of pixels differ by more than 10%**, mostly in the background (median 2.0–2.8% far, 0.8–2.2% in the nearest 20%). Averaging the two halves that noise, so A2 is worth building for review; it costs a second depth pass (~23 s) and leaves edge alignment as it is (−0 to −3 points).
  - **A2, built (2026-11-10), to review:** `SharpGenerator.depthTta`, Settings > Lab > "Steadier depth", bench `TTA=1`. The mirrored pass runs first with its own background stage loads (reusing the loaded patch ViT), before the normal pass's pyramid and patch arrays exist (both sets don't fit the 512 MB heap: the first try ran out). Then the two disparities are averaged, both layers, before the Gaussian decoder. On the 5 photos: the pass takes 22.7 s, a scene 58–76 s instead of 35–45 s (the later runs on a warmer phone); the visible surface moves 2.2% on average, 9.4% of pixels by more than 5%. Centre view against the photo unchanged (LPIPS 0.0665 → 0.0664, detail 83% → 84%); the moved views differ from the plain scenes by LPIPS 0.025–0.058 (mean 0.033, a third of A1's change). **The user's verdict (2026-11-10): better, keep it.** It stays an opt-in Lab switch for now: it adds about 21 s (more on a warm phone). **On by default since 2026-11-18** (the user's choice): a normal setting, Settings > Creating scenes > Steadier depth (`Scenes.steadierDepth`, preference `steadier_depth`); the Lab section is gone.
  - **A3, face depth: dropped after two versions, by the user's eye.** MediaPipe Face Landmarker (`tasks-vision` 1.1.1, `face_landmarker.task`, Apache-2.0; +14 MB APK) on the upright photo; the 468 face points triangulated (Delaunay) and rasterised onto the 1536² grid, z converted to metres with SHARP's face depth and the focal length.
    - **Version 1** (mesh shifted to SHARP's median face depth, blended with a 4% feather): "the face looks pasted on", on a different plane from the hair when tilted, with see-through splats at extreme tilts. The mesh's outline did not meet SHARP's forehead, temples and jaw, and the thin blend made a steep depth step that SHARP's Gaussian decoder, trained on its own smooth depth, stretched into semi-transparent splats.
    - **Version 2** (seamless: the outline pinned to SHARP's depth, an inverse-distance fill of the outline difference added inside, half strength): still wrong to the user. On their portrait: one face at 0.70 m, 65,675 px, largest change 2.6 cm.
    - **SHARP's faces aren't flat in depth:** SHARP gave that face 8.0 cm of depth range (5th–95th percentile), more than the mesh's 5.0 cm. Whatever looks flat is fine shape, not depth range, and an outside mesh doesn't improve it.
  - **A4, two-pass background fill: built as a prototype, no visible gain (user, 2026-11-19).** On the lock-screen photo, with Steadier depth; numbers only, the user judged the look.
    - **Pipeline:** pass 1 on the phone (bench, screen-off service), dumping the disparity and the raw Gaussians. The reveal band: cells on the near side of a real depth step (> 5% per cell) within its parallax reach at a 4.1 × 3.3 cm eye (Depth 0.5 / 0.4 of the budget): **14% of the 768² grid**. MI-GAN 512 (`litert-community/MI-GAN-512-Places2-LiteRT`, MIT, 16 MB fp16, ~6 ms on a Pixel 8a GPU) filled twice that reach on the photo at SHARP's sampling, with the subject's side treated as unknown so only background was copied in (23% of pixels, 11 windows, 30 s on the PC CPU). Pass 2 ran on the filled photo with the same focal length. Its depth matched pass 1 to 2.2% (median, 1/z fit over the untouched cells), and in 86% of the band its surface lay behind the subject (median 2.2× deeper).
    - **SHARP's back layer is not hidden filler:** in the band, the front layer's opacity is only 0.89 (median), and just 4% of the band has a fully opaque front (≥ 0.98 over the 3 × 3 neighbourhood). Replacing the back layer throughout changed the straight-on view (LPIPS 0.081, 10% of pixels off by more than 8/255). Replacing it only where hidden, and putting the new background behind it elsewhere: straight on LPIPS 0.006 (1.2% of pixels), tilted 0.007–0.013. The tilted views change little more than the centre one, so the fill barely reaches what a tilt reveals.
    - **Verdict: "no difference" (user).** Dropped. It would have cost a second generation (~60–75 s). A fill that matters would need the inpainted background to replace the front layer's see-through edge as well, which changes the photo straight on.
  - **A3, sky: not started.** No ready on-device segmenter with a sky class: the closest is MediaTek's ADE20K DeepLabV3+ from MLPerf Mobile v0.7 (45 MB, classes unchecked), or converting TensorFlow's `mobilenetv2_ade20k_train` checkpoint. Worth it only if SHARP's sky is shown to swim.
  - **Bench failures, 2026-11-09/10, three causes:**
    - **Overlapping runs.** Stopping a background loop stopped only its wrapper shell; the loop (and its current `generate.sh`) kept running. Each run force-stops the bench app and clears logcat, so overlapping runs killed each other (results show runs one second apart). `generate.sh` now takes a lock (`tools/bench/.generate.lock`, stale-pid takeover), checks for the phone first, gives up as soon as the phone leaves adb or the bench process ends without a result (instead of polling 10 minutes), and keeps fatal log lines (a JNI abort is tagged with the process name). Loops must be stopped by killing the process tree.
    - **Java heap.** A plain run (no edits) aborted with JNI `java_array == null` reading the Gaussian decoder's output: the 512 MB heap still held the patch encodings and latents (83 + 59 + 59 MB) and the depth body (151 MB) after their last use. The first edge-snapping runs died the same way, so the snapping filter's memory was not the (only) cause. `SharpGenerator` now drops all four once used. Not yet re-verified on the phone.
    - **adb drops.** The phone left adb several times mid-run (not during pulls). Not diagnosed: cable or USB port, Windows USB power saving, or the phone sleeping.
  - **Desktop limit:** the workstation GPU is a GTX 1650 Ti (4 GB). SHARP runs on the CPU there (about 6 min per scene), and the Tier B/C workflows (gsplat refinement, fine-tuning) would need a rented GPU.
- **Video ground-truth benchmark: started, then stopped by the user as too slow (2026-11-14).** No iPhone is at hand, and the user's camera has no Motion Photos, so handheld videos stood in: an anchor frame as SHARP's photo, frames 5-15 apart as true moved views, poses by SIFT + PnP anchored to SHARP's depth, scored with LPIPS against "no 3D" and "no motion" baselines (`score_video.py`, session scratchpad). Stopped after 11 of 26 phone generations, before any scoring; the copies of the user's videos and everything made from them were deleted. OpenCV and PyAV stay installed in the WSL venv.
- **Unit tests (2026-11-15), on the desktop JVM, no phone:** `./gradlew.bat :generation:testDebugUnitTest :wallpaper:testDebugUnitTest` (15 tests, a few seconds).
  - `PrepGoldenTest`: the phone's resize and the 35 ViT patches against the desktop pipeline's own `preprocess` and `make_vit_inputs`, on two synthetic images (401 x 300 upscaled, 2051 x 1539 downscaled): 6,000 sampled image values and 4,200 patch values, all within 2e-5 / 5e-5. The golden file (`generation/src/test/resources/prep_golden.txt`, 206 KB) comes from `tools/convert/make_prep_golden.py` (no model weights).
  - `CropFocalTest`: the cropped-photo focal rule, with the real Google Photos crop (`cropAwareDiagonal` now has a pure overload for this).
  - `TiltCameraTest`: the eye's spring stays bounded and settles at frame times from 16 ms to 1 s, settles with one sharp frame then idles, and doesn't move without tilt.
  - `FramingMathTest`: no motion needs only the 1% margin; more motion never less zoom; framing within the slack costs no zoom, beyond it does; render scale follows detail (the teaser's measured 0.33-0.35).
  - `ProgressTest`: the status texts map to the app's stages in order, never backwards, and Steadier depth's mirrored pass stays early.
  - **They catch real bugs:** reintroducing the one-step spring failed `TiltCameraTest` (the eye flew to 2e11 m at 100 ms frames), and a slightly wrong resize failed `PrepGoldenTest` (off by 0.66).
- **Per-stage numerical tests** (depth, Gaussian params, final renders) of the device output vs golden: PSNR, LPIPS, DISTS (the metrics SHARP reports).
- **Test set** of about 200 photos: portraits, pets, food/macro, landscapes and sky, indoor, night, thin structures (hair, fences, leaves), reflections and glass, and images without EXIF (screenshots, downloads).
- **Side-by-side** with iPhone (iOS 26) Spatial Scenes on the same photos, via screen recordings with matched tilt, plus Pixel Cinematic. Run a blind preference study.
- **Performance budgets:** generation ≤ 15 s on Tier 1; wallpaper ≤ 3 ms GPU per frame while moving and 0 when still; no measurable battery delta over a static wallpaper in a typical day [targets].

---

## 9. Phased roadmap

| Phase | Duration [est] | Deliverable | Exit criteria |
|---|---|---|---|
| **0. Feasibility spikes (Pixel 9)** | 2–3 wk | (a) conversion tool v0: SHARP exported to LiteRT and run on the Pixel 9 GPU, compared with CPU and (if needed) ExecuTorch Vulkan; (b) Vulkan splat renderer on Mali-G715 drawing a desktop-generated PLY in a wallpaper | End-to-end generation time and peak memory on Pixel 9; LPIPS vs the desktop reference; renderer GPU ms/frame and battery drain, full vs pruned splats |
| **1. Experience first** | 4–6 wk | Wallpaper service, renderer, camera model, sensors, `.spscene`, PLY import, minimal app | Indistinguishable from the desktop gsplat render; battery budget met |
| **2. On-device generation** | 4–6 wk | Staged pipeline, WorkManager, notifications, model-bundle import, NPU/GPU device tiers | Tier-1 target met; golden tests pass |
| **3. UX** | 3–4 wk | Full M3 Expressive app, editor, share target, home/lock content (API 36 instances, API 35 two-service fallback), accessibility | UX review against Pixel patterns |
| **4. Hardening** | 2–3 wk | Pixel 9 thermal behaviour and battery soak tests; other devices only when hardware is available | Daily-driver stable on the Pixel 9 |

---

## 10. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Project scope drifts beyond research use | License breach | Re-check §3 before sharing builds or converted models |
| Tensor ML SDK beta access not granted, or op coverage gaps | No NPU on Pixel; slower generation | GPU path works on all Pixels; split the graph around unsupported ops; ExecuTorch as alternative |
| GPU-only generation on Pixel 8/9 too slow or memory-bound | Poor experience on older Pixels | Patch-by-patch execution; FP16; no-overlap SPN mode as an opt-in "fast" setting; desktop-import fallback |
| Quantization degrades depth or disocclusions | Visible artifacts | Mixed precision; keep sensitive layers FP16; QAT if we train our own |
| Always-on rendering drains the battery | Users uninstall | Render on demand, pruning, presort, baked-mesh mode |
| Bundle/runtime version drift (LiteRT, Tensor SDK, QNN) | Model fails to load after an update | Version-pin the runtime; manifest records the toolchain versions; app refuses mismatched bundles with a clear message |
| Android 16 wallpaper APIs still shifting | Rework | Gate behind API checks; follow the 16 QPR / 17 release notes |

---

## Sources

- Code: <https://github.com/apple-aiml-research/ml-sharp> (read in full: `models/*`, `utils/camera.py`, `utils/gaussians.py`, `cli/*`, `LICENSE`, `LICENSE_MODEL`)
- Paper: arXiv 2512.10685 (not reachable from the research sandbox; details here come from the code)
- Android QNN port: <https://github.com/kjckangshifu/ML-Sharp-QNN>
- Core ML / ONNX / web / MLX ports: <https://huggingface.co/pearsonkyle/Sharp-coreml>, <https://huggingface.co/pearsonkyle/Sharp-onnx>, <https://github.com/bring-shrubbery/ml-sharp-web>, <https://github.com/agg23/ml_sharp_mlx>
- Depth Anything 3 licenses: <https://github.com/ByteDance-Seed/Depth-Anything-3>
- Depth Pro license question: <https://github.com/apple/ml-depth-pro/blob/main/LICENSE>, <https://huggingface.co/apple/DepthPro/discussions/13>
- LiteRT NPU and Tensor SDK: <https://ai.google.dev/edge/litert/next/npu>, <https://ai.google.dev/edge/litert/next/tensor-sdk>, <https://developers.googleblog.com/google-tensor-sdk-beta-with-litert/>
- Mobile splat rendering: <https://github.com/Xget7/splatkit-android>, <https://github.com/MouseChannel/MCGS>, <https://arxiv.org/pdf/2410.18931>
- Material 3 releases: <https://developer.android.com/jetpack/androidx/releases/compose-material3>
- iOS Spatial Scenes: <https://www.macrumors.com/how-to/ios-3d-lock-screen-effect-spatial-scenes/>, <https://www.cultofmac.com/how-to/spatial-scenes>
- Pixel Cinematic / Android 16 effects: <https://www.androidauthority.com/android-cinematic-wallpapers-3328906/>, <https://www.phonearena.com/news/android-16-allows-you-to-check-local-weather-using-wallpaper_id170727>
