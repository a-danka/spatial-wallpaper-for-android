"""Export stages to .tflite and run them back on the desktop for verification."""

from __future__ import annotations

import logging
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .pipeline import StageRunner

LOGGER = logging.getLogger(__name__)


def converter() -> Any:
    """litert-torch, or its previous name ai-edge-torch."""
    try:
        import litert_torch

        return litert_torch
    except ImportError:
        import ai_edge_torch

        return ai_edge_torch


def converter_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    for dist in ("litert-torch", "ai-edge-torch"):
        try:
            return f"{dist} {version(dist)}"
        except PackageNotFoundError:
            pass
    return "unknown"


def export_stage(module: nn.Module, sample_args: tuple[torch.Tensor, ...], path: Path) -> float:
    """Convert one stage to an fp32 .tflite file. Returns seconds taken.

    fp32 on disk: the LiteRT GPU delegate runs it in fp16 by default, which is the
    Pixel 9 path. W8A16 for NPU targets comes later (PLAN.md §4.2).
    """
    t = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        edge_model = converter().convert(module.eval(), sample_args)
    edge_model.export(str(path))
    return time.perf_counter() - t


def cast_weights_fp16(src: Path, dst: Path) -> float:
    """Store weights as fp16 with explicit DEQUANTIZE ops (TFLite float16 quantization).

    Halves the file. The GPU delegate folds the DEQUANTIZE into fp16 weights, which
    also cuts the CPU work it does on fp32 weights at load. Returns seconds taken.
    """
    from ai_edge_quantizer import algorithm_manager, qtyping, quantizer

    t = time.perf_counter()
    q = quantizer.Quantizer(str(src))
    q.update_quantization_recipe(
        regex=".*",
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=qtyping.TensorQuantizationConfig(num_bits=16, dtype=qtyping.TensorDataType.FLOAT),
            compute_precision=qtyping.ComputePrecision.FLOAT,
            explicit_dequantize=True,
        ),
        algorithm_key=algorithm_manager.AlgorithmName.FLOAT_CASTING,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    q.quantize().export_model(str(dst), overwrite=True)
    return time.perf_counter() - t


def load_runner(path: Path) -> StageRunner:
    """A stage runner backed by the LiteRT CPU interpreter."""
    model = converter().load(str(path))

    def run(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = model(*(a.detach().cpu().numpy() for a in args))
        if isinstance(out, (tuple, list)):
            return tuple(torch.from_numpy(np.asarray(o)) for o in out)
        return (torch.from_numpy(np.asarray(out)),)

    return run


def _stage_worker(model_path: Path, in_path: Path, out_path: Path) -> None:
    run = load_runner(model_path)
    outputs, seconds = [], []
    for args in torch.load(in_path):
        t = time.perf_counter()
        outputs.append(run(*args))
        seconds.append(time.perf_counter() - t)
    torch.save((outputs, seconds), out_path)


def run_stage_in_subprocess(
    model_path: Path, calls: list[tuple[torch.Tensor, ...]], tmp_dir: Path
) -> tuple[list[tuple[torch.Tensor, ...]], list[float]]:
    """Run a .tflite stage once per argument tuple in a fresh process.

    The process exits afterwards, so the interpreter's memory is really returned.
    Returns the outputs and seconds of each call.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_path, out_path = tmp_dir / f"{model_path.stem}.in.pt", tmp_dir / f"{model_path.stem}.out.pt"
    torch.save(calls, in_path)
    process = multiprocessing.get_context("spawn").Process(
        target=_stage_worker, args=(model_path, in_path, out_path)
    )
    process.start()
    process.join()
    in_path.unlink()
    if process.exitcode != 0:
        raise RuntimeError(f"{model_path.name}: worker exited with {process.exitcode}")
    result = torch.load(out_path)
    out_path.unlink()
    return result


def torch_runner(module: nn.Module) -> StageRunner:
    def run(*args: torch.Tensor) -> Any:
        with torch.no_grad():
            return module(*args)

    return run
