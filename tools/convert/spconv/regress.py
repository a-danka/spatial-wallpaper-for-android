"""Golden-scene regression check for on-device generation (PLAN.md §8).

Compares a scene generated on the phone with the desktop reference of the same photo
and checks the run's timing, against thresholds with headroom over the measured
numbers. Catches the failures that timing-only benchmarks miss (the fp16 LayerNorm
overflow made flat depth and still "ran"):

- header: splat count, depth quantiles and motion budget close to the reference;
- renders (8-bit sRGB, the renderer-matching tile renderer in prune.py) at the centre
  eye and four eyes at +-1/2 of the motion budget, each scene with its own camera and
  budget as the wallpaper renders it: LPIPS (AlexNet) and PSNR;
- the generation's warm wall time from the phone's result JSON.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch

from .prune import Camera, psnr8, render_view, srgb8
from .scene import read_scene


@dataclasses.dataclass
class Thresholds:
    max_lpips_centre: float = 0.01  # measured 0.003 (2026-11-05)
    max_lpips_moved: float = 0.03  # measured 0.010-0.018
    max_count_rel: float = 0.01  # splat count vs the reference
    max_depth_rel: float = 0.05  # near (q0.001) / focus (q0.1) depth, motion budget
    max_far_rel: float = 0.15  # far depth: q0.999 of a long tail, noisy (measured 6%), barely visible
    max_seconds: float = 40.0  # warm photo -> scene on the Pixel 9, measured ~34


EYES = ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.5, -0.5))


def _render(scene: dict, header: dict, eye: tuple[float, float], device: str) -> torch.Tensor:
    cam = Camera(header["width"], header["height"], header["f_px"], header["focus"])
    budget = header["max_lateral"]
    tensors = (scene[k].float().to(device) for k in ("means", "covs", "opacities", "colors"))
    return render_view(*tensors, cam, (eye[0] * budget, eye[1] * budget, 0.0), True)[1]


def run(scene_path: Path, reference_path: Path, result_path: Path | None, limits: Thresholds) -> dict:
    import lpips  # optional dependency: uv pip install lpips

    device = "cuda" if torch.cuda.is_available() else "cpu"
    (hs, s), (hr, r) = read_scene(scene_path), read_scene(reference_path)
    checks: list[dict] = []

    def check(name: str, value: float, limit: float, ok: bool) -> None:
        checks.append({"check": name, "value": round(value, 5), "limit": limit, "pass": bool(ok)})

    count_rel = abs(hs["count"] - hr["count"]) / hr["count"]
    check("splat count vs reference (rel)", count_rel, limits.max_count_rel, count_rel <= limits.max_count_rel)
    for key in ("depth_near", "focus", "depth_far", "max_lateral"):
        rel = abs(hs[key] - hr[key]) / abs(hr[key])
        limit = limits.max_far_rel if key == "depth_far" else limits.max_depth_rel
        check(f"{key} vs reference (rel)", rel, limit, rel <= limit)

    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    for eye in EYES:
        with torch.no_grad():
            a, b = _render(s, hs, eye, device), _render(r, hr, eye, device)
            ta, tb = ((srgb8(x) / 255.0).permute(2, 0, 1)[None].to(device) * 2 - 1 for x in (a, b))
            lp = float(net(ta, tb).item())
        centre = eye == (0.0, 0.0)
        limit = limits.max_lpips_centre if centre else limits.max_lpips_moved
        check(f"LPIPS at eye ({eye[0]:+.1f}, {eye[1]:+.1f}) L", lp, limit, lp <= limit)
        p = psnr8(a, b)
        checks.append({"check": f"PSNR at eye ({eye[0]:+.1f}, {eye[1]:+.1f}) L (info)", "value": round(p, 2)})

    if result_path is not None:
        result = json.loads(result_path.read_text())
        if "error" in result:
            check("generation finished", 0.0, 1.0, False)
        else:
            total = float(result["seconds"]["total"])
            check("generation wall time (s)", total, limits.max_seconds, total <= limits.max_seconds)

    passed = all(c.get("pass", True) for c in checks)
    return {"scene": str(scene_path), "reference": str(reference_path), "pass": passed, "checks": checks}


def format_report(report: dict) -> str:
    lines = [f"{'PASS' if report['pass'] else 'FAIL'}: {report['scene']} vs {report['reference']}"]
    for c in report["checks"]:
        if "pass" in c:
            mark = "ok  " if c["pass"] else "FAIL"
            lines.append(f"  {mark} {c['check']}: {c['value']} (limit {c['limit']})")
        else:
            lines.append(f"       {c['check']}: {c['value']}")
    return "\n".join(lines)

