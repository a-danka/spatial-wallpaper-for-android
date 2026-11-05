"""spconv command line.

    spconv download                      fetch the SHARP checkpoint into the cache
    spconv check-split -i photo.jpg      staged PyTorch == monolithic ml-sharp?
    spconv export                        stages -> build/stages/*.tflite
    spconv verify -i photo.jpg           LiteRT stages vs PyTorch, per stage and end to end
    spconv bundle                        build/stages -> bundles/<name>/ with manifest.json
    spconv scene                         build/ref.ply -> build/ref.spscene (renderer input)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
from pathlib import Path

import torch

from sharp.utils.gaussians import save_ply
from sharp.utils.io import load_rgb

from . import AMLR_NOTICE
from .bundle import write_bundle
from .litert import cast_weights_fp16, export_stage, run_stage_in_subprocess, torch_runner
from .model import download_checkpoint, load_predictor
from .pipeline import (
    all_tail_inputs,
    compare,
    compare_gaussians,
    compose,
    make_vit_inputs,
    preprocess,
    run_monolithic,
    run_staged,
    stitch_depth_tail,
    unproject,
)
from .stages import STAGE_NAMES, TILES, SpnLayout, build_stages, sample_inputs

LOGGER = logging.getLogger("spconv")
HERE = Path(__file__).resolve().parents[1]


def _print(title: str, data: dict) -> None:
    print(f"\n== {title}")
    print(json.dumps(data, indent=2, default=lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)))


def _timings(t: dict[str, float]) -> dict[str, str]:
    return {k: f"{v:.2f} s" for k, v in t.items()} | {"total": f"{sum(t.values()):.2f} s"}


def _predictor(args: argparse.Namespace):
    return load_predictor(args.checkpoint, use_patch_overlap=not args.no_overlap)


def cmd_download(args: argparse.Namespace) -> None:
    print(download_checkpoint())


def cmd_check_split(args: argparse.Namespace) -> None:
    predictor = _predictor(args)
    image, _, f_px = load_rgb(args.input)
    runners = {name: torch_runner(m) for name, m in build_stages(predictor).items()}
    staged, _, timings = run_staged(predictor, runners, image, f_px)
    _print("staged PyTorch timings (desktop CPU)", _timings(timings))
    _print("staged vs monolithic", compare_gaussians(staged, run_monolithic(predictor, image, f_px)))
    if args.ply:
        save_ply(staged, f_px, image.shape[:2], args.ply)
        print(f"\nwrote {args.ply}")


def cmd_export(args: argparse.Namespace) -> None:
    predictor = _predictor(args)
    layout = SpnLayout.of(predictor)
    stages = build_stages(predictor)
    for name in args.stage or STAGE_NAMES:
        path = args.out / f"{name}.tflite"
        LOGGER.info("Exporting %s -> %s", name, path)
        seconds = export_stage(stages[name], sample_inputs(name, layout), path)
        LOGGER.info("  done in %.0f s, %.0f MB", seconds, path.stat().st_size / 2**20)


def cmd_verify(args: argparse.Namespace) -> None:
    predictor = _predictor(args)
    layout = SpnLayout.of(predictor)
    image, _, f_px = load_rgb(args.input)
    ref_runners = {name: torch_runner(m) for name, m in build_stages(predictor).items()}
    ref_gaussians, ref, _ = run_staged(predictor, ref_runners, image, f_px)

    # The PyTorch ViTs (2.4 GB) aren't needed any more; compose() only uses the
    # weightless initializer and composer.
    del ref_runners
    spn = predictor.monodepth_model.monodepth_predictor.encoder
    spn.patch_encoder = spn.image_encoder = None
    gc.collect()

    # Every LiteRT stage runs in its own process (one stage alone peaks at ~7 GB on
    # XNNPACK, and freed memory isn't returned between stages). Each decoder gets two
    # calls: "isolated" on the PyTorch reference inputs, so errors don't compound, and
    # "e2e" on the previous LiteRT stage's outputs.
    tmp = args.stages.parent / "verify_tmp"
    run = lambda name, calls: run_stage_in_subprocess(args.stages / f"{name}.tflite", calls, tmp)  # noqa: E731
    image01, disparity_factor = preprocess(image, f_px)
    patches, lowres = make_vit_inputs(image01, layout)
    report: dict[str, dict] = {}
    timings: dict[str, float] = {}

    outs, secs = run("patch_vit", [(patches[i : i + 1],) for i in range(layout.num_patches)])
    timings["patch_vit"] = sum(secs)
    lite = {
        "patch_enc": torch.cat([o[0] for o in outs]),
        "patch_lat0": torch.cat([o[1] for o in outs[: layout.n0]]),
        "patch_lat1": torch.cat([o[2] for o in outs[: layout.n0]]),
    }
    (out,), secs = run("image_vit", [(lowres,)])
    timings["image_vit"] = secs[0]
    lite["image_enc"] = out[0]
    for key in ("patch_enc", "patch_lat0", "patch_lat1", "image_enc"):
        report[f"vit.{key}"] = compare(lite[key], ref[key])

    feature_keys = [f"feature{i}" for i in range(5)]
    dd_inputs = lambda d: (d["patch_enc"], d["patch_lat0"], d["patch_lat1"], d["image_enc"])  # noqa: E731
    (iso, e2e), secs = run("depth_decoder", [dd_inputs(ref), dd_inputs(lite)])
    timings["depth_decoder"] = secs[1]
    for key, o_iso, o_e2e in zip(["depth_body", *feature_keys], iso, e2e):
        report[f"depth_decoder.{key} isolated"] = compare(o_iso, ref[key])
        report[f"depth_decoder.{key} e2e"] = compare(o_e2e, ref[key])
        lite[key] = o_e2e

    windows = len(TILES.windows())
    outs, secs = run(
        "depth_tail",
        all_tail_inputs(ref["depth_body"], ref["feature0"]) + all_tail_inputs(lite["depth_body"], lite["feature0"]),
    )
    timings["depth_tail"] = sum(secs[windows:])
    report["depth_tail.disparity isolated"] = compare(stitch_depth_tail([o[0] for o in outs[:windows]]), ref["disparity"])
    lite["disparity"] = stitch_depth_tail([o[0] for o in outs[windows:]])
    report["depth_tail.disparity e2e"] = compare(lite["disparity"], ref["disparity"])

    gd_inputs = lambda d: (image01, d["disparity"], disparity_factor, *(d[k] for k in feature_keys))  # noqa: E731
    (iso, e2e), secs = run("gaussian_decoder", [gd_inputs(ref), gd_inputs(lite)])
    timings["gaussian_decoder"] = secs[1]
    report["gaussian_decoder.deltas isolated"] = compare(iso[0], ref["deltas"])
    report["gaussian_decoder.deltas e2e"] = compare(e2e[0], ref["deltas"])
    _print("LiteRT CPU vs PyTorch, per stage", report)
    _print("LiteRT CPU run time per stage (desktop, excludes model load)", _timings(timings))

    height, width = image.shape[:2]
    lite_gaussians = unproject(
        compose(predictor, image01, lite["disparity"], disparity_factor, e2e[0]), f_px, width, height
    )
    _print("end-to-end Gaussians: LiteRT vs PyTorch", compare_gaussians(lite_gaussians, ref_gaussians))
    if args.ply:
        save_ply(lite_gaussians, f_px, image.shape[:2], args.ply)
        print(f"\nwrote {args.ply}")


def cmd_fp16(args: argparse.Namespace) -> None:
    for name in args.stage or STAGE_NAMES:
        src, dst = args.stages / f"{name}.tflite", args.out / f"{name}.tflite"
        if name == "compose":  # weightless: nothing to cast
            args.out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            continue
        seconds = cast_weights_fp16(src, dst)
        LOGGER.info(
            "%s: %.0f MB -> %.0f MB in %.0f s", name, src.stat().st_size / 2**20, dst.stat().st_size / 2**20, seconds
        )


def cmd_memory(args: argparse.Namespace) -> None:
    from .memory import analyze

    predictor = _predictor(args)
    layout = SpnLayout.of(predictor)
    stages = build_stages(predictor)
    mb = lambda b: f"{b / 2**20:.0f} MB"  # noqa: E731
    for name in args.stage or STAGE_NAMES:
        r = analyze(stages[name], sample_inputs(name, layout), bytes_per_element=args.bytes)
        _print(
            f"{name} ({args.bytes * 8}-bit activations)",
            {
                "weights": mb(r.weights),
                "inputs": mb(r.inputs),
                "peak_activations": mb(r.peak_activations),
                "peak_at": r.peak_at,
                "live_at_peak": [f"{n} {list(s)} {mb(b)}" for n, s, b in r.live_at_peak],
                "largest_tensors": [f"{n} {list(s)} {mb(b)}" for n, s, b in r.largest],
            },
        )


def cmd_scene(args: argparse.Namespace) -> None:
    import dataclasses

    from .scene import write_scene

    aspect = None
    if args.screen:
        w, h = (float(v) for v in args.screen.split("x"))
        aspect = w / h
    info = write_scene(args.ply, args.out, args.occlusion_threshold / 255.0, args.occlusion_grid, aspect, log=print)
    _print(f"wrote {args.out}", dataclasses.asdict(info))


def cmd_compare_scenes(args: argparse.Namespace) -> None:
    """Header differences and renders (8-bit sRGB PSNR) of two .spscene files from the
    same eyes, with the renderer-matching tile renderer (prune.py)."""
    import torch

    from .prune import Camera, psnr8, render_view
    from .scene import read_scene

    (ha, a), (hb, b) = read_scene(args.a), read_scene(args.b)
    _print("headers", {k: (ha[k], hb[k]) for k in ha if k != "magic"})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for ex, ey in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (-0.5, -0.5)):
        # Each scene with its own camera and motion budget (fractions of its own
        # max_lateral), as the wallpaper renders it: a uniformly scaled scene then
        # renders identically.
        images = [
            render_view(
                *(s[k].float().to(device) for k in ("means", "covs", "opacities", "colors")),
                Camera(h["width"], h["height"], h["f_px"], h["focus"]),
                (ex * h["max_lateral"], ey * h["max_lateral"], 0.0),
                True,
            )[1]
            for h, s in ((ha, a), (hb, b))
        ]
        results[f"eye ({ex:+.1f}, {ey:+.1f}) L"] = round(psnr8(images[0], images[1]), 2)
    _print("render PSNR (dB)", results)


def cmd_regress(args: argparse.Namespace) -> None:
    from .regress import Thresholds, format_report, run

    limits = Thresholds(
        max_lpips_centre=args.max_lpips_centre,
        max_lpips_moved=args.max_lpips_moved,
        max_seconds=args.max_seconds,
    )
    report = run(args.scene, args.reference, args.result, limits)
    print(format_report(report))
    out = args.report or args.scene.with_suffix(".regress.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"report: {out}")
    if not report["pass"]:
        raise SystemExit(1)


def cmd_bundle(args: argparse.Namespace) -> None:
    predictor = _predictor(args)
    checkpoint = args.checkpoint or download_checkpoint()
    path = write_bundle(args.stages, args.out, SpnLayout.of(predictor), checkpoint, args.target, args.weights)
    print(f"wrote {path}\n{AMLR_NOTICE}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="spconv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--checkpoint", type=Path, help="local .pt (default: download to cache)")
    parser.add_argument("--no-overlap", action="store_true", help="experimental 21-patch SPN layout")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(required=True)

    sub.add_parser("download").set_defaults(fn=cmd_download)

    p = sub.add_parser("check-split")
    p.add_argument("-i", "--input", type=Path, required=True)
    p.add_argument("--ply", type=Path, help="also save the staged result as a PLY")
    p.set_defaults(fn=cmd_check_split)

    p = sub.add_parser("export")
    p.add_argument("--out", type=Path, default=HERE / "build" / "stages")
    p.add_argument("--stage", action="append", choices=STAGE_NAMES, help="repeatable; default all")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("verify")
    p.add_argument("-i", "--input", type=Path, required=True)
    p.add_argument("--stages", type=Path, default=HERE / "build" / "stages")
    p.add_argument("--ply", type=Path, help="also save the LiteRT result as a PLY")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("fp16", help="store exported stage weights as fp16")
    p.add_argument("--stages", type=Path, default=HERE / "build" / "stages")
    p.add_argument("--out", type=Path, default=HERE / "build" / "stages_fp16")
    p.add_argument("--stage", action="append", choices=STAGE_NAMES, help="repeatable; default all")
    p.set_defaults(fn=cmd_fp16)

    p = sub.add_parser("memory", help="estimate peak activation memory per stage")
    p.add_argument("--stage", action="append", choices=STAGE_NAMES, help="repeatable; default all")
    p.add_argument("--bytes", type=int, default=2, help="bytes per element (2 = fp16 as on the GPU)")
    p.set_defaults(fn=cmd_memory)

    p = sub.add_parser("scene", help="pack a PLY into a .spscene for the renderer")
    p.add_argument("--ply", type=Path, default=HERE / "build" / "ref.ply")
    p.add_argument("--out", type=Path, default=HERE / "build" / "ref.spscene")
    p.add_argument(
        "--occlusion-threshold", type=float, default=0.0,
        help="drop splats whose largest contribution from any reachable eye is below this, in 1/255 units (0 = off)",
    )
    p.add_argument("--occlusion-grid", type=int, default=5, help="eyes per axis over the lateral motion box")
    p.add_argument("--screen", help="WxH: also drop splats that never reach this screen's cover crop (e.g. 1080x2424)")
    p.set_defaults(fn=cmd_scene)

    p = sub.add_parser("compare-scenes", help="compare two .spscene files (headers and renders)")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.set_defaults(fn=cmd_compare_scenes)

    p = sub.add_parser("regress", help="check a phone-generated scene against the golden reference")
    p.add_argument("scene", type=Path, help="the phone's .spscene (tools/bench/generate.sh)")
    p.add_argument("--reference", type=Path, default=HERE / "build" / "ref.spscene", help="desktop scene of the same photo")
    p.add_argument("--result", type=Path, help="the phone's generate-*.json, for the timing check")
    p.add_argument("--report", type=Path, help="where to write the JSON report (default: next to the scene)")
    p.add_argument("--max-lpips-centre", type=float, default=0.01)
    p.add_argument("--max-lpips-moved", type=float, default=0.03)
    p.add_argument("--max-seconds", type=float, default=40.0)
    p.set_defaults(fn=cmd_regress)

    p = sub.add_parser("bundle")
    p.add_argument("--stages", type=Path, default=HERE / "build" / "stages")
    p.add_argument("--out", type=Path, default=HERE / "bundles" / "sharp-fp32-gpu")
    p.add_argument("--target", default="generic-gpu", help="SoC/back-end tag the app matches on")
    p.add_argument("--weights", choices=("fp32", "fp16"), default="fp32", help="weight storage of --stages")
    p.set_defaults(fn=cmd_bundle)

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    torch.set_grad_enabled(False)
    args.fn(args)


if __name__ == "__main__":
    main()
