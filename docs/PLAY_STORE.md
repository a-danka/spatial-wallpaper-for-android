# Spatial Wallpaper on Google Play: what it would take

Research notes, 2026-12-13. Nothing in the app was changed for this report.

**Markers.** **[verified]** means read in the source linked next to it, on 2026-12-13. **[repo]** means checked in this repository or its build output. **[est]** means my own estimate, which has not been measured. Where a source was read only in summary, or two sources disagree, the text says so.

## TL;DR

1. **The Play release itself is routine.** It takes a few days of work plus about three weeks of waiting: an AAB, Play App Signing (we can upload our existing release key, so GitHub installs can update from Play), a privacy policy, the Data safety form, two foreground-service declarations, and the 12-tester, 14-day closed test that new personal accounts need. Our targetSdk 36 already meets the current requirement. The 51 MB APK is far below the 500 MB base limit.
2. **SHARP can't go on Play in any form.** Its weights are under Apple's research-only licence, which excludes "use in any commercial product or service" and "product development". That covers shipping the weights, downloading them at run time, and our converted bundles (Model Derivatives). The ml-sharp *code* is permissively licensed, but without the weights that doesn't help. A Play build shouldn't even keep the bring-your-own-SHARP folder picker: someone using it for a wallpaper isn't doing research.
3. **No released model with a licence that allows shipping matches SHARP.** Every single-image 3D Gaussian model I found either has non-commercial weights, was trained on objects rather than scenes, or scores far below SHARP. One example is Flash3D: its weights are tagged MIT, but it depends on UniDepth (CC BY-NC) and scores about 2× worse than SHARP on SHARP's benchmarks. Training a SHARP-class model ourselves would need licensed multi-view training data and GPU-months.
4. **Recommended path: a classic layered-depth pipeline built from permissively licensed parts.** Depth Anything 3 (DA3MONO-LARGE or DA3-BASE, Apache-2.0) gives the depth. MI-GAN (MIT, already on Hugging Face as a LiteRT model) inpaints the hidden background. We turn the result into SHARP-shaped 2-layer pixel-aligned Gaussians and write them into our existing `.spscene`. The renderer, fitting, editor and everything downstream stay as they are. Expect quality between TMPI and SHARP: good at the centre view and with our gentle motion, weaker at depth edges and on thin or transparent things. Generation should take 10–20 s instead of about 42 s, with much less memory [est]. Keep SHARP as an optional engine in the sideloaded GitHub build only.
5. **Rough effort:** about 3–5 weeks for the new generator, plus about 1 week of Play work, plus the 14-day test, which can overlap. Details in §5.

---

## 1. The Play Store release, step by step

### 1.1 Developer account

- **Personal account:** a one-time US$25 fee, plus identity verification. Accounts created after 13 Nov 2023 must pass the closed test in §1.9 before production. **[verified]** [testing requirements](https://support.google.com/googleplay/android-developer/answer/14151465)
- **Organisation account:** this skips the 12-tester rule, but needs a D-U-N-S number (third-party guides say it can take up to 30 days). For a one-person project, a personal account is simpler. **[web, not checked on Google's page]**
- **Related, even if we don't use Play:** *Android developer verification* starts on certified devices in Brazil, Indonesia, Singapore and Thailand on 30 Sep 2026, and goes global in 2027. After that, even our GitHub APK has to be registered to a verified developer to install without ADB. A Play developer account gives us that registration. A "limited distribution" path for hobbyists has been in early access since June 2026. **[web]** [Google's explainer](https://support.google.com/android-developer-console/answer/16561738), [Android Authority](https://www.androidauthority.com/android-developers-verification-requirements-3590911/)

### 1.2 Target API and build settings

| Item | Requirement | This repo | Action |
|---|---|---|---|
| targetSdk | New apps and updates for phones must target **API 36** from 31 Aug 2026 (the extension ran to 1 Nov 2026). **[verified]** [target API](https://support.google.com/googleplay/android-developer/answer/11926878) | `targetSdk = 36` **[repo]** | None. Expect API 37 to be required around Aug 2027 [est, based on the yearly pattern]. |
| compileSdk / minSdk | No Play rule | 37 / 35 | None. minSdk 35 limits us to Android 15+ phones. |
| Format | New apps must be AABs. **[verified]** (Play Console help) | We build an APK | Add `bundleRelease` (works without changes). |
| ABI | arm64 only | `abiFilters += "arm64-v8a"` | Fine: Play serves only to arm64 devices. |
| Device filters | `uses-feature live_wallpaper` and Vulkan 1.1, both required | **[repo]** | Good. Also use the Play Console **device catalog** to exclude phones with less than about 8 GB of RAM and untested GPUs [est]; see §1.4. |
| Size | Base module up to **500 MB** compressed; asset packs 1.5 GB each; 4 GB for install-time content in total; 30 GB for fast-follow and on-demand content. **[verified]** [size limits](https://support.google.com/googleplay/android-developer/answer/9859372) | APK 51.0 MB, of which 33.6 MB is dex with `isMinifyEnabled = false` **[repo]** | No problem. Turning on R8 would likely shrink the dex several times [est]; it needs a keep-rules pass for LiteRT's JNI. |
| Debug-only parts | — | `RenderBenchActivity` is `exported="true"`; `<profileable android:shell="true"/>` | Move the bench activity to a debug or bench source set (an exported activity that runs a benchmark is an odd surface in a store build). `profileable` is allowed, but should go too. |

### 1.3 Permissions, and how to justify each

The source manifest declares five permissions. Libraries add five more, which have to be considered too (from `wallpaper/build/outputs/logs/manifest-merger-release-report.txt`) **[repo]**:

| Permission | From | Play requirement | Justification / action |
|---|---|---|---|
| `FOREGROUND_SERVICE` | ours (also LiteRT) | none by itself | — |
| `FOREGROUND_SERVICE_MEDIA_PROCESSING` | ours: `SceneGenerationService` | **A foreground service declaration in Play Console**: a description, the user impact if the work is deferred, a video, and a use case from Google's list. The only use case listed for `mediaProcessing` is **"Media transcoding"** ("converting media to different formats"), and the video must show the user starting the conversion. **[verified]** [FGS declarations](https://support.google.com/googleplay/android-developer/answer/13392821) | Argue it as transcoding: the user picks a photo and the app converts it into a 3D scene file. The video shows picking a photo, framing it, tapping Create, and the progress notification. **Risk:** a reviewer may say this isn't transcoding. The fallback is `specialUse` with a written justification (allowed "in limited scenarios") or an expedited job. Budget one rejection cycle. |
| `POST_NOTIFICATIONS` | ours | runtime permission; no declaration | The progress and "scene ready" notification. Asked for when the first scene is made. |
| `POST_PROMOTED_NOTIFICATIONS` | ours (Live Update) | I found no Play declaration for it. **[not verified]** | The progress shown as a Live Update. |
| `WAKE_LOCK` | ours, also WorkManager | none | Keeps the CPU on while a scene is made with the screen off. |
| `FOREGROUND_SERVICE_DATA_SYNC` | **LiteRT `litert-api` 2.3.2**, and **`play:asset-delivery` 2.3.0** (its `ExtractionForegroundService`) | **Also needs an FGS declaration** (a `dataSync` use case and a video) | We don't use it. Either remove it with `tools:node="remove"` (and the extraction service, if we don't use asset packs), or keep it and declare it if we deliver the model as a Play pack (§1.6). Test that LiteRT still loads after removing it. |
| `INTERNET` | `datatransport` (ML Kit / Play services telemetry) | none, but it affects Data safety | The app itself never uses the network. |
| `ACCESS_NETWORK_STATE`, `RECEIVE_BOOT_COMPLETED` | WorkManager, datatransport | none | Library internals. |
| `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` | androidx.core | none | Library internals. |

`largeHeap` is allowed. Nothing in the app needs a "sensitive permission" form: no photo or storage permission (the photo picker and the folder picker need none), no location, no accessibility.

### 1.4 Data safety form

- **[verified]** [Data safety](https://support.google.com/googleplay/android-developer/answer/10787469): "collection" means sending data off the device. Data "only processed locally on the user's device" doesn't have to be disclosed. Every app has to fill in the form anyway, and has to link a privacy policy. Data sent by SDKs counts as the app's.
- **Our app:** photos, scenes and settings never leave the phone. No account, no ads, no analytics of our own.
- **But ML Kit (subject segmentation, through Play services) collects data.** It sends device information (hardware and available ML accelerators) for diagnostics and usage analytics, encrypted, and doesn't share it with third parties. So the form can't say "no data collected". Copy the answers from Google's [ML Kit data disclosure](https://developers.google.com/ml-kit/android-data-disclosure) page: roughly *Device or other IDs / App info and performance → collected, not shared, for analytics/diagnostics, encrypted in transit*. **[web: the page is per-SDK; I didn't find a table specific to subject segmentation]** Check the Firebase Installations and Remote Config entries it points to as well.
- **Privacy policy:** a short page (GitHub Pages is fine) saying photos are processed on the device, nothing is uploaded by the app, and which data ML Kit sends, with a link to Google's disclosure.

### 1.5 App signing

- New apps use **Play App Signing**: Google keeps the app signing key, and we sign uploads with an **upload key**. **[verified, Play Console help]** [Play App Signing](https://support.google.com/googleplay/android-developer/answer/9842756)
- **Recommendation: bring our own key.** Upload the existing release key (the one 1.1.0 on GitHub is signed with) as the *app signing key*, using PEPK in Play Console ("export and upload a key from Java keystore"; it must be RSA ≥ 2048-bit). Then create a **new upload key** for Gradle. The result: GitHub installs and Play installs have the same signature, so users can move between them, and the GitHub APK can keep being signed locally with the same key. **[verified: the option exists]** One caveat: Google's newer help text says *Google-generated* keys for new apps are "quantum-ready" hybrid keys. That doesn't apply when we upload our own key, and I didn't verify whether this will remain an option.
- If Google generates the key instead, GitHub APKs and Play builds can never update each other, and users would have to uninstall (losing their scenes) to switch.
- Gradle: the `local.properties` signing block stays as it is. Point `release.*` at the upload key for AABs. The GitHub APK build keeps using the app signing key (or sideloaded APKs move to Play's signed universal APK).

### 1.6 Delivering a large on-device model

Three options, for a model of about 0.2–1.3 GB:

| Option | Fits our case? | Notes |
|---|---|---|
| **Play for On-device AI (AI packs)** | **Best fit** for a Play build | Packs up to 1.5 GB compressed each; install-time, fast-follow or on-demand. **Device targeting** by SoC, device model or RAM (e.g. a GPU fp16 pack for Tensor G4 and an NPU pack for Tensor G5 later). Packs may contain only models, no code. Downloads over 200 MB on mobile data wait for user consent (`showConfirmationDialog()`). Library `com.google.android.play:ai-delivery:0.1.1-alpha01` (alpha); AGP ≥ 8.8, or 8.10 for device targeting. **[verified]** [Play for On-device AI](https://developer.android.com/google/play/on-device-ai) |
| Play Asset Delivery (plain asset packs) | Works | Same limits, no SoC targeting (texture-format targeting only). The library is already in our dependency graph through LiteRT **[repo]**. |
| Download on first run from our own server | Works, worse | Needs hosting and our own integrity checks (we already check a manifest), brings back `INTERNET` for our own use, and makes the Data safety answers more complicated. Fine for a GitHub build. |
| In the base APK | Only for small models | Under 500 MB is allowed, but every update would re-download the model. |

**Recommendation:** an **on-demand AI pack** fetched the first time the user creates a scene, plus the existing `ModelInstaller`/manifest check run on the pack's files. A depth model plus an inpainter is about 0.15–0.7 GB in fp16 [est], so one pack is enough.

Running models on the device isn't against Play policy: models are data, not executable code. Using `.tflite` files from a pack is the intended use.

### 1.7 Store listing

- App name (30 characters), short description (80), full description (4,000), 512×512 icon, 1024×500 feature graphic, at least 2 phone screenshots (aim for 4–8: library, editor, the lock screen with the wallpaper, a short motion clip as a video). **[web; standard Play Console fields]**
- Category: *Personalization*. Tags: live wallpaper, 3D.
- **Don't mention Apple, iOS Spatial Scenes or SHARP in the listing** (the trademark rule in both Apple licences, and Play's impersonation policy). Describe what the app does.
- Say plainly that scenes are made on the phone, take some time, and need a recent phone (Android 15+, about 8 GB of RAM, tested on Pixel 9).

### 1.8 Content rating

The IARC questionnaire: no violence, no user-to-user communication, no purchases, no location sharing. This gives the lowest rating (Everyone / PEGI 3) **[est]**. *Target audience*: 13+ or 18+, so the Families policy doesn't apply. Wallpapers are not "designed for children".

### 1.9 Testing tracks and the closed-test requirement

- **Internal testing** (up to 100 testers, no review delay): use it first to check that the AAB, the AI pack download and signing work.
- **Closed testing:** for a personal account, **at least 12 testers, opted in continuously for 14 days**. A tester who leaves and rejoins restarts their own count. **[verified]** Then apply for production. The form asks how testers were recruited, how they used the app, what feedback came in and what changed, plus the target audience and the expected installs in the first year. Review is usually 7 days or less. **[verified]**
- Practical: testers must use a phone the device catalog allows (Android 15+, arm64, Vulkan). Recruit 15–20 to have a margin. Ask them to make 2–3 scenes and keep the wallpaper on, so engagement looks real.
- **Calendar:** about 1 week of preparation, 14 days of testing, up to 7 days of production review, so **about 3–4 weeks of calendar time**, mostly waiting. **[est]**

### 1.10 Other policy points

- **Live wallpapers:** no special Play policy beyond the general ones; the battery-aware renderer already addresses the "drains the battery" risk.
- **The share target** (`ACTION_SEND image/*`) is fine.
- **AI-generated content policy:** it applies to *generative* AI apps. We reconstruct the user's own photo in 3D and generate nothing from prompts. If the inpainter in §3 is used, it only fills hidden background. Low risk, but the listing shouldn't call the app "generative AI" [est].
- Keep the `NOTICE` and licence screen (Apache-2.0 for DA3 and LiteRT, MIT for MI-GAN, OFL for the font).

---

## 2. SHARP's licences, as written

Read from the repository on 2026-12-13 (the text came through a summarising fetch; the quotes are short excerpts).

| Part | Licence | What it allows | Source |
|---|---|---|---|
| ml-sharp **code** | Apple's sample-code licence ("Copyright (C) 2025 Apple Inc.") | Use, modify and redistribute, in source or binary, **including commercially**. **No patent licence** ("no other rights or licenses… including… any patent rights"). Apple's name may not be used to endorse derived products. | [LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE) **[verified]** |
| SHARP **weights** (`sharp_2572gikvuh.pt`) | Apple Machine Learning Research Model License (Hugging Face tag `apple-amlr`) | Use **only for "Research Purposes"**: "non-commercial scientific research and academic development activities…". It also says: "'Research Purposes' does not include any commercial exploitation, **product development or use in any commercial product or service**." Model Derivatives (anything modified, retrained or fine-tuned) are also "limited to Research Purposes". Redistribution is allowed only with the agreement and the attribution notice, and only within that scope. The licence is revocable on breach, and then every copy has to be deleted. Outputs aren't restricted as such. | [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL), [HF apple/Sharp](https://huggingface.co/apple/Sharp) **[verified]** |

**What this means for us** (my reading; I'm not a lawyer):

- **Shipping SHARP in a Play app (in the APK or in an AI pack): not allowed.** A store app is a product. That's true even if the app is free: "product development" and "use in any… product or service" are excluded, not only sale.
- **Downloading SHARP at run time from Apple or from our server: not allowed** for the same reason. Our converted LiteRT bundle is a Model Derivative, so hosting it is redistribution outside research use.
- **Letting the user convert and install it themselves (today's design):** for the user that's allowed only for research. Someone setting a wallpaper on their phone isn't doing research. A Play listing that relies on that step would be designed around the licence, and Apple can revoke the licence for both us and the users. **Recommendation:** keep the SHARP engine and `ModelInstaller`'s folder picker in the GitHub/research build behind a build flavour. Leave them out of the Play build.
- **Using SHARP as a teacher to train our own shippable model:** that's "product development" with the Model, so not allowed. Outputs aren't restricted, but generating training data for a product is still *using the Model* for product development. **Don't do it.**
- **Reusing the ml-sharp *code*** (the SPN, decoder and composer architecture, our `spconv` stages) with **weights we trained ourselves**: allowed by the code licence. The lack of a patent grant is a residual risk.

---

## 3. Models we could ship

### 3.1 How SHARP compares with published methods

From SHARP's paper (arXiv [2512.10685](https://arxiv.org/abs/2512.10685), ICLR 2026), Table 1, zero-shot. These are **DISTS / LPIPS, lower is better**. The values came from a summarising fetch of the HTML version; check them against the PDF before quoting them elsewhere. **[verified in summary]**

| Method | Kind | ScanNet++ | Tanks & Temples | Middlebury | Params (total / trained) | A100 time |
|---|---|---|---|---|---|---|
| **SHARP** | 2-layer pixel Gaussians | **0.071 / 0.154** | **0.122 / 0.421** | **0.097 / 0.358** | 702M / 340M | 0.91 s |
| TMPI | multiplane images (monodepth + layers) | 0.128 / 0.309 | 0.309 / 0.693 | 0.158 / 0.436 | 957M / 6M | ~0.2–0.3 s |
| Gen3C | video diffusion | 0.090 / 0.227 | 0.177 / 0.566 | 0.164 / 0.545 | 7.7B | ~830 s |
| LVSM | image regression (no 3D) | 0.145 / 0.302 | 0.227 / 0.575 | 0.274 / 0.555 | 314M | 0.12 s |
| Flash3D | layered pixel Gaussians | 0.374 / 0.572 | 0.382 / 0.683 | 0.359 / 0.581 | 399M / 52M | 0.15 s |

What it tells us: **TMPI** (closest in spirit to a depth + layers pipeline) is about 1.8× SHARP's DISTS on ScanNet++. **Flash3D** is about 5× worse; it's trained only on RealEstate10K and generalises poorly. Only diffusion methods come close, and they are far too large for a phone. SHARP's training (about 8M synthetic images from an in-house procedural system with about 7K artist-made environments, plus 2.65M commercially licensed photos, on 128 A100s) is out of reach for us.

### 3.2 Candidates

Phone figures are **[est]**, scaled from our own measurements: SHARP's patch ViT-L runs 35 passes at 384² in about 19 s on the Pixel 9's GPU (about 0.55 s each), and loading a 0.6 GB fp16 ViT takes about 7 s.

| # | Candidate | Code licence | Weights licence | Output → `.spscene` | Size | Pixel 9 [est] | LiteRT | Quality vs SHARP | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **DA3MONO-LARGE or DA3-BASE (depth) + MI-GAN (inpaint) → 2-layer Gaussians** (our own glue) | Apache-2.0 / MIT | **Apache-2.0** (DA3-BASE 0.12B, DA3MONO-LARGE 0.35B, DA3METRIC-LARGE 0.35B) **[verified]** [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3); **MIT** for MI-GAN, with a separate `LICENSE-WEIGHTS` **[verified]** [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) | Depth → layer 1 at one Gaussian per pixel (SHARP's initializer rules: depth, a footprint scale, the image colour). Find depth edges, inpaint colour **and** depth behind them → layer 2. Same 768² × 2 grid, so `spconv scene`-style packing, pruning and fitting work unchanged. | DA3MONO-L 0.35B (~0.7 GB fp16); DA3-BASE 0.12B (~0.25 GB); MI-GAN 16 MB | Depth 2–4 s + load 3–7 s; inpaint < 1 s; glue 1–2 s → **10–15 s** total, peak < 1.5 GB | DINOv2 ViT-based like SHARP's encoders, so our `vit4d` work carries over. MI-GAN **is already a LiteRT model** ([HF](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT)) | Near SHARP at the centre view and with small motion. Visibly worse at depth edges (halos, no soft alpha), and on hair, glass and reflections. TMPI-class or a bit better (TMPI uses older depth). | **Recommended** |
| 2 | Same as 1, with **Depth Anything V2-Small** (24.8M, Apache-2.0) | Apache-2.0 | Apache-2.0 (only Small; Base, Large and Giant are CC BY-NC) **[verified]** [DAv2](https://github.com/DepthAnything/Depth-Anything-V2) | as 1 | 25M | < 1 s | Known to convert (many TFLite ports) [web] | Coarser, relative-only depth, so focus and motion scale need our own heuristics. | Fallback tier for weaker phones |
| 3 | **Train our own SHARP-architecture model** (ml-sharp code + DA3 or DINOv2 Apache backbones) | Apple sample code + Apache | Ours | Identical to today: no change downstream | 0.3–0.7B | Like today, or 2–3× faster with a ViT-B backbone | Already solved by `spconv` | Could reach SHARP **only with SHARP-scale licensed data**. Realistically below SHARP. | Long-term option: GPU-months plus a data licence. Not now. |
| 4 | **A small learned refinement on top of 1:** train only a light Gaussian head (SHARP's ~8M-parameter decoder size) on frozen DA3 features | Apache | Ours | Adds per-splat offsets, scale and opacity, as SHARP's head does | +~10M | +1–2 s | Easy | Should fix much of the edge softness in 1 | Phase 2. Needs training data: synthetic renders of CC0 scenes (e.g. Blender/Poly Haven assets) are licence-clean. Not SHARP outputs (§2). |
| 5 | **Depth Pro** (Apple) as the depth model | Apple sample code | **Unclear:** the GitHub README says the weights are under the same sample-code `LICENSE` (no non-commercial clause), but the HF tags conflict (`apple-ascl` vs `apple-amlr`) and there is an open discussion with no answer from Apple **[verified README; conflict from PLAN.md §3]** | as 1 | ~0.95B | Like SHARP's encoder: 25–35 s | Same SPN we already converted | Best metric depth and edges of the lot | Only with a written answer from Apple. Too slow anyway. |
| 6 | **Flash3D** | MIT | Hugging Face tag MIT **[verified]**, but it runs on a **frozen UniDepth** backbone [web, from summaries of the paper], whose weights are **CC BY-NC**. Trained on RealEstate10K (YouTube-derived, unclear rights). | Layered pixel-aligned Gaussians: maps straight onto `.spscene` | 399M (347M of it UniDepth) | ~5–10 s | Probably | **Much worse** (DISTS 0.374 vs 0.071 on ScanNet++) | No |
| 7 | **MoGe-2** (depth) | MIT | **CC BY-NC-SA 4.0** for the weights **[verified]** [MoGe](https://github.com/microsoft/MoGe), [HF](https://huggingface.co/microsoft/moge-2-vitl-normal) | as 1 | 35M–331M | — | — | Excellent geometry | No (non-commercial) |
| 8 | **InfiniSplat v1** (SIGGRAPH Asia 2026, single image → 3DGS) | "Project Registration License" | Free for academic and personal use; organisations must register **[verified README]** | 3DGS | not stated | — | — | Not compared with SHARP | No (licence not clearly permissive; check again if it changes) |
| 9 | **Splatter Image, LaRa** | BSD-3 / MIT | Hugging Face tags MIT / Apache, but **trained on objects** (ShapeNet, CO3D, Objaverse) **[verified]** | Gaussians around an object | small | fast | probably | Not usable for full scenes | No |
| 10 | Gen3C, ViewCrafter, SVC, Lyra (diffusion) | various | mostly non-commercial | Video or 3DGS | 2–8B | Minutes to hours, if they fit at all | No | Second only to SHARP | No (too big; licences not checked) |

I also looked at CATSplat (ICCV 2025), Niagara (2025) and PhGS (2026, a pruning add-on). I didn't confirm that any of them has released weights with a permissive licence; none of them compares itself with SHARP. **[verified: arXiv pages only]**

### 3.3 How candidate 1 maps to our format

SHARP's own initializer ([PLAN.md §1.1](../PLAN.md)) is already "depth → one Gaussian per 2×2 block, coloured from the image, scaled to the pixel footprint". Its Gaussian decoder only refines that. So candidate 1 is SHARP **without the learned refinement and with an inpainted second layer**:

1. Resize the cropped photo to the depth model's input (DA3 uses a multiple of 14, e.g. 518 or 1036 on the long side). Run it to get relative or metric depth. Align the scale with the EXIF focal rule we already use (`ImagePrep.kt`).
2. Upsample the depth to 1536², guided by the image (a joint bilateral filter on the CPU or a small GPU pass), then build layer 1 on the 768² grid exactly as SHARP's initializer does.
3. Find the occlusion edges (a jump in disparity above a threshold). Dilate the background side by the maximum parallax our motion budget can reveal (about 8% of the diagonal at most, less with our gentler default). That's the hole mask.
4. Run MI-GAN on the colour at 512², and fill the depth behind edges by background-side extrapolation (or inpaint the depth as a 4th channel) → layer 2, with only the masked pixels set to opacity 1. Everywhere else layer 2 is empty, which our pruning already drops.
5. Pack with the existing compose, prune and fit path (32 B per splat, `.spscene` v1). The generator ID and licence tag go in the header, as planned in PLAN.md §5.4.

Our `SceneGenerator` interface (PLAN.md §0, item 4) was kept for exactly this.

---

## 4. Ranking

1. **DA3 (Apache) + MI-GAN (MIT) layered Gaussians:** the only option that ships within weeks, licence-clean, fast, and with no renderer changes. Quality: good, below SHARP at edges.
2. **The same, plus our own light Gaussian head (candidate 4):** the best quality per unit of effort once candidate 1 works. It needs a synthetic, licence-clean training set.
3. **Depth Anything V2-Small variant:** a fast tier for phones that can't run DA3.
4. **Our own SHARP-architecture weights:** the only route to SHARP quality without Apple. Months of work, and the data is the blocker.
5. **Depth Pro:** only with written clarification from Apple, and too slow anyway.
6. Everything else (Flash3D, MoGe-2, InfiniSplat, the object models, diffusion): excluded by licence, quality or size.

---

## 5. Recommended path and rough plan

**Two builds from one codebase.** A `play` flavour uses the layered-depth generator and an AI pack, with no SHARP code paths and no folder picker. A `research` flavour (the GitHub APK) keeps SHARP and `ModelInstaller`, and can offer both engines. Both are signed with the same app signing key (§1.5), but they **must use different application IDs** (e.g. `…wallpaper` and `…wallpaper.research`). Otherwise a Play update would remove SHARP from a sideloaded install.

| Step | Work | Effort [est] |
|---|---|---|
| 1. Prototype on the desktop | `spconv` gets a `layered` command: DA3MONO-LARGE and DA3-BASE + MI-GAN → `.spscene`. Compare with SHARP on our 5 test photos using `regress.py` (LPIPS at several viewpoints) and the user's own judgement. Needs **downloads** of the DA3 and MI-GAN weights (ask first). | 3–5 days |
| 2. Decide | If the gap to SHARP is acceptable at our motion range, go on. If not, plan step 6 earlier. | — |
| 3. Convert to LiteRT | DA3 through our `vit4d` route (fp16, GPU); MI-GAN as is. Check fp16 on real photos (a lesson from the SHARP port). | 3–5 days |
| 4. On-device generator | `LayeredGenerator` behind `SceneGenerator`: edge mask, layer building, packing; reuse the progress and service code. Bench on the Pixel 9: time, peak memory. | 1–1.5 weeks |
| 5. Play plumbing | `play`/`research` flavours, AI pack + `ai-delivery`, R8, remove the data-sync FGS, move the bench activity, a licences screen. Privacy policy, Data safety, FGS video, listing assets, content rating. Upload the key with PEPK. | 1 week |
| 6. Internal test → closed test (12+ testers × 14 days) → production review | Mostly waiting; fix what testers find. | 3–4 weeks of calendar time, overlapping step 7 |
| 7. (Later) A light Gaussian head | Synthetic CC0 dataset, train a ~10M head on frozen DA3 features, convert. | 3–6 weeks + cloud GPU cost |

**About 4–6 weeks of work in total to reach Play with candidate 1**, plus the testing wait that overlaps it. **[est]**

**Open questions to settle before starting:**
- Is SHARP-minus-edges quality enough for the user? Step 1 answers this cheaply.
- Does the `mediaProcessing` "transcoding" argument pass review? This is only known after the first submission.
- Personal or organisation account, and whose name goes on the listing (public).

## Sources

- Play: [target API](https://support.google.com/googleplay/android-developer/answer/11926878), [testing for new personal accounts](https://support.google.com/googleplay/android-developer/answer/14151465), [FGS declarations](https://support.google.com/googleplay/android-developer/answer/13392821), [Data safety](https://support.google.com/googleplay/android-developer/answer/10787469), [size limits](https://support.google.com/googleplay/android-developer/answer/9859372), [Play App Signing](https://support.google.com/googleplay/android-developer/answer/9842756), [Play for On-device AI](https://developer.android.com/google/play/on-device-ai), [Play Asset Delivery](https://developer.android.com/guide/playcore/asset-delivery), [ML Kit data disclosure](https://developers.google.com/ml-kit/android-data-disclosure), [developer verification](https://support.google.com/android-developer-console/answer/16561738)
- SHARP: [code licence](https://github.com/apple/ml-sharp/blob/main/LICENSE), [model licence](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL), [HF card](https://huggingface.co/apple/Sharp), [paper](https://arxiv.org/abs/2512.10685)
- Models: [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [MoGe](https://github.com/microsoft/MoGe), [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), [MI-GAN LiteRT](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT), [LaMa](https://github.com/advimman/lama) (Apache-2.0, an alternative inpainter, larger), [Depth Pro](https://github.com/apple-aiml-research/ml-depth-pro), [Flash3D](https://github.com/eldar/flash3d) and [paper](https://arxiv.org/abs/2406.04343), [Splatter Image](https://github.com/szymanowiczs/splatter-image), [LaRa](https://github.com/autonomousvision/LaRa), [InfiniSplat](https://github.com/zju3dv/InfiniSplat), [CATSplat](https://arxiv.org/abs/2412.12906), [Niagara](https://arxiv.org/abs/2503.12553), [PhGS](https://arxiv.org/abs/2609.20623)
