# Spatial Wallpaper for Android

An Android live wallpaper that turns one of your photos into a 3D scene. Tilt the phone and the scene moves with real depth: nearer things shift against farther ones, as if you were looking through a window.

The 3D scene is made **on the phone**, from a single photo, with Apple's [SHARP](https://github.com/apple/ml-sharp) model (a 3D Gaussian splatting predictor), run on the GPU through LiteRT. A Vulkan renderer then draws it as the home or lock screen wallpaper, only while it's visible and only when the view moves.

> **Research project.** SHARP's weights are under Apple's research-only licence, so neither this repository nor the app contains them. To use the app you download the weights from Apple and convert them yourself (below). See [NOTICE](NOTICE).

## What it does

- **Create a scene:** pick a photo, frame it for the screen, and the phone builds the scene in the background (about 35 s, or about 60 s with *Steadier depth*, which is on by default).
- **Edit it:** a live 3D preview with focus (tap what should stay still), depth amount (with an automatic per-photo value), how much tilt gives the full motion, and framing.
- **Set it as the wallpaper:** home screen, lock screen, or both, with a different scene on each.
- **Reframe (experimental, off by default):** look at a scene from another angle after the photo was taken. Drag to turn around what's in focus, pinch to move closer or step back; beyond the photo, its colours extend softly. Turn it on in Settings > Experimental.
- **Shuffle scenes:** the lock screen moves on to another of your scenes each time you lock the phone, hourly or daily.
- Material 3 Expressive design with colours from each scene's photo, a lock-screen clock preview in the editor, and battery-aware rendering: nothing is drawn while the scene is still or hidden, and the scene keeps still in Battery Saver.

## Requirements

- An Android phone on **Android 15 (API 35) or later** with a capable GPU. Developed and measured on a **Pixel 9**; other phones are untested.
- About 1.3 GB of free storage on the phone for the model, and about 60 MB per scene.
- For converting the model: a PC with **WSL (Ubuntu 24.04)** and about 12 GB of RAM for WSL (LiteRT's converter has no Windows wheels).
- For building: the Android SDK and NDK (versions in [`gradle/libs.versions.toml`](gradle/libs.versions.toml)).

## Getting started

1. **Convert the model** (once). Follow [`tools/convert/README.md`](tools/convert/README.md): it sets up the converter in WSL, downloads SHARP's checkpoint from Apple, splits it into GPU-friendly LiteRT stages and packs a model bundle:

   ```bash
   spconv download
   spconv export && spconv fp16
   spconv bundle --stages build/stages_fp16 --out bundles/sharp-fp16-gpu --weights fp16
   spconv export --stage compose   # then copy compose.tflite into the bundle
   ```

2. **Build the app:**

   ```bash
   ./gradlew :wallpaper:assembleRelease
   ```

   Without a release key, the release build is signed with the debug key: fine on your own phone, not for sharing (updates must be signed with the same key, and the debug key is per machine). To sign with your own key, add `release.storeFile`, `release.storePassword`, `release.keyAlias` and `release.keyPassword` to `local.properties` (git-ignored; see [`wallpaper/build.gradle.kts`](wallpaper/build.gradle.kts)).

3. **Install the app and the model**, either:
   - over adb: `tools/app/install_models.sh` installs the APK and pushes the bundle; or
   - without adb: copy the bundle folder to the phone (Downloads, Drive, an SD card) and pick it in the app, on first start or later in Settings. The app checks every file against the bundle's manifest.

4. Open **Spatial Wallpaper**, create a scene from a photo, and set it as your wallpaper. The first scene takes a few minutes longer while the GPU programs are compiled.

## Repository layout

| Path | What's there |
|---|---|
| `wallpaper/` | The app: library, editor, settings, the wallpaper service and scene fitting (Kotlin, Compose) |
| `generation/` | On-device SHARP: preprocessing, the staged LiteRT pipeline, scene packing |
| `render/` | The Vulkan splat renderer and the on-device pruning and fitting (C++ with a Kotlin API) |
| `benchmark/` | A separate bench app for timing generation stages on a phone |
| `tools/convert/` | The desktop converter (`spconv`): SHARP to LiteRT stages, model bundles, checks against ml-sharp |
| `tools/bench/`, `tools/app/` | Benchmark, regression and install scripts (Git Bash and adb) |
| `PLAN.md` | The design and lab notebook: every measurement, decision and dropped idea |

## Tests

Desktop unit tests, no phone needed:

```bash
./gradlew :generation:testDebugUnitTest :wallpaper:testDebugUnitTest
```

On a phone, `tools/bench/regress.sh` generates a scene and compares it with the desktop reference (LPIPS at several viewpoints).

## Licence

The code in this repository is under the [Apache License 2.0](LICENSE). Apple's SHARP weights and ml-sharp code, the bundled Google Sans Flex font and the libraries keep their own terms; see [NOTICE](NOTICE). This project is not affiliated with Apple or Google.
