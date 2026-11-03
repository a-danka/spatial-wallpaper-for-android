"""Estimate a stage's peak activation memory from its exported graph.

Walks the ops in execution order and keeps every intermediate tensor alive until its
last use, which is what a simple arena allocator does. Weights and graph inputs are
counted separately. This is backend-independent, so it shows where the peak is,
not exactly what XNNPACK or the GPU delegate will allocate.
"""

from __future__ import annotations

import dataclasses

import torch
from torch import nn


@dataclasses.dataclass
class MemoryReport:
    weights: int
    inputs: int
    peak_activations: int
    peak_at: str
    live_at_peak: list[tuple[str, tuple[int, ...], int]]  # (node, shape, bytes)
    largest: list[tuple[str, tuple[int, ...], int]]


def _nbytes(meta_val, bytes_per_element: int) -> int:
    if isinstance(meta_val, torch.Tensor):
        return meta_val.numel() * bytes_per_element
    if isinstance(meta_val, (list, tuple)):
        return sum(_nbytes(v, bytes_per_element) for v in meta_val)
    return 0


def _shape(meta_val) -> tuple[int, ...]:
    return tuple(meta_val.shape) if isinstance(meta_val, torch.Tensor) else ()


def analyze(module: nn.Module, sample_args: tuple[torch.Tensor, ...], bytes_per_element: int = 4) -> MemoryReport:
    with torch.no_grad():
        program = torch.export.export(module.eval(), sample_args)
    graph = program.graph_module.graph
    nodes = list(graph.nodes)
    order = {n: i for i, n in enumerate(nodes)}

    last_use = {n: max((order[u] for u in n.users), default=order[n]) for n in nodes}
    # Outputs stay alive to the end.
    for out in nodes[-1].args[0] if nodes[-1].op == "output" else ():
        if isinstance(out, torch.fx.Node):
            last_use[out] = len(nodes)

    sig = program.graph_signature
    weight_names = set(sig.inputs_to_parameters) | set(sig.inputs_to_buffers) | set(sig.inputs_to_lifted_tensor_constants)
    weights = inputs = 0
    live: dict[torch.fx.Node, int] = {}
    current = peak = 0
    peak_at = ""
    live_at_peak: list = []
    sizes: list = []

    for i, node in enumerate(nodes):
        val = node.meta.get("val")
        size = _nbytes(val, bytes_per_element)
        if node.op == "placeholder":
            if not node.users:
                continue  # Unused (e.g. the ViTs DepthDecoder holds via the SPN); conversion drops them.
            if node.name in weight_names:
                weights += size
            else:
                inputs += size
        elif node.op == "call_function":
            # Views don't allocate.
            is_view = getattr(node.target, "is_view", False) or "view" in str(node.target) or str(
                node.target
            ).endswith(("slice.Tensor", "permute.default", "unsqueeze.default", "squeeze.dim", "expand.default", "getitem"))
            if size and not is_view:
                live[node] = size
                current += size
                sizes.append((node.name, _shape(val), size))
        if current > peak:
            peak, peak_at = current, node.name
            live_at_peak = sorted(
                ((n.name, _shape(n.meta.get("val")), s) for n, s in live.items()), key=lambda t: -t[2]
            )
        for n in [n for n in live if last_use[n] <= i]:
            current -= live.pop(n)

    return MemoryReport(
        weights=weights,
        inputs=inputs,
        peak_activations=peak,
        peak_at=peak_at,
        live_at_peak=live_at_peak[:8],
        largest=sorted(sizes, key=lambda t: -t[2])[:8],
    )
