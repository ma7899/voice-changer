"""ONNX Runtime acceleration for the MeanVC2 DiT (runs inside the MeanVC2 environment).

The DiT is tiny (~18M parameters) and is called on 8-16 frames at a time, so
eager PyTorch spends most of its time on per-operator Python overhead. Once
every layer's KV cache has reached its fixed sliding-window length the
streaming call has static shapes, so we export exactly that steady-state call:

    inputs : x, t, r, cond, spks, k_mem, v_mem, freqs, k0, v0, k1, v1, ...
    outputs: u, k0', v0', k1', v1', ...

The first few DiT steps of a stream (while caches fill up) still run in
PyTorch. Every export is checked against PyTorch before it is used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

EXPORT_VERSION = 1
TOLERANCE = 2e-3  # max |onnx - torch| on the DiT velocity output


def cache_lengths(vc) -> list[int]:
    """Steady-state KV-cache frames per layer: (t_p + 1) * chunk_size."""
    out = []
    for block in vc.transformer_blocks:
        proc = block.attn.processor
        out.append((proc.t_p + 1) * proc.chunk_size)
    return out


class RopeTable:
    """Precomputed rotary table; replaces per-call recomputation for growing offsets."""

    def __init__(self, rotary, max_len: int = 4200):
        with torch.inference_mode():
            freqs, scale = rotary.forward(torch.arange(max_len, device=rotary.inv_freq.device))
        self.freqs = freqs.clone()
        self.scale = scale
        self.max_len = max_len

    def __call__(self, seq_len: int):
        if seq_len > self.max_len:
            raise ValueError("RoPE table too short")
        return self.freqs[:, :seq_len], self.scale


def install_rope_table(vc) -> RopeTable:
    table = RopeTable(vc.rotary_embed)
    vc.rotary_embed.forward_from_seq_len = table  # instance attribute shadows the method
    return table


class _SteadyStateDiT(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.vc = vc
        self._freqs = None
        # apply_rotary_pos_emb keeps the last `len(q/k)` positions, so hand it the whole window
        vc.rotary_embed.forward_from_seq_len = lambda n: (self._freqs, 1.0)

    def forward(self, x, t, r, cond, spks, k_mem, v_mem, freqs, *kv_flat):
        self._freqs = freqs
        kv = [(kv_flat[2 * i], kv_flat[2 * i + 1]) for i in range(len(kv_flat) // 2)]
        u, new_kv = self.vc(x, t, r, cache=None, cond=cond, spks=spks, offset=0,
                            is_inference=True, kv_cache=kv, gtm_kv=(k_mem, v_mem))
        flat = [tensor for pair in new_kv for tensor in pair]
        return (u, *flat)


def _example_inputs(vc, frames: int):
    spks = torch.randn(1, 256) * 0.5
    k_mem, v_mem = vc.gtm(spks)
    heads = vc.transformer_blocks[0].attn.heads
    head_dim = vc.transformer_blocks[0].attn.inner_dim // heads
    lengths = cache_lengths(vc)
    freqs = vc.rotary_embed.forward(torch.arange(max(lengths) + frames))[0]
    kv = []
    for n in lengths:
        kv += [torch.randn(1, heads, n, head_dim), torch.randn(1, heads, n, head_dim)]
    return [torch.randn(1, frames, 80), torch.ones(1), torch.full((1,), 0.5),
            torch.randn(1, frames, 256), spks, k_mem, v_mem, freqs, *kv]


def onnx_path(ckpt_dir: Path, model: str, ckpt_file: Path) -> Path:
    import onnxruntime

    digest = hashlib.sha256()
    with open(ckpt_file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    key = f"{EXPORT_VERSION}-{torch.__version__}-{onnxruntime.__version__}-{digest.hexdigest()[:16]}"
    return ckpt_dir / "onnx" / f"dit_{model}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.onnx"


def export(vc, frames: int, path: Path) -> dict:
    """Export the steady-state DiT call and verify it against PyTorch."""
    import onnxruntime as ort

    import copy

    path.parent.mkdir(parents=True, exist_ok=True)
    vc = copy.deepcopy(vc)  # export-only copy: the live model keeps its fast kernels
    vc.rotary_embed.__dict__.pop("forward_from_seq_len", None)
    for module in vc.modules():
        if hasattr(module, "native_rms_norm"):
            module.native_rms_norm = False  # upstream's exact manual path; aten::rms_norm has no ONNX op
    wrapper = _SteadyStateDiT(vc).eval()
    inputs = _example_inputs(vc, frames)
    n_layers = len(vc.transformer_blocks)
    in_names = ["x", "t", "r", "cond", "spks", "k_mem", "v_mem", "freqs"] + \
               [f"{kind}{i}" for i in range(n_layers) for kind in ("k", "v")]
    out_names = ["u"] + [f"{kind}{i}_out" for i in range(n_layers) for kind in ("k", "v")]
    tmp = path.with_suffix(".tmp")
    try:
        with torch.inference_mode():
            expected = wrapper(*inputs)
        torch.onnx.export(wrapper, tuple(inputs), str(tmp), input_names=in_names,
                          output_names=out_names, opset_version=17, do_constant_folding=True,
                          dynamo=False)
        session = make_session(tmp)
        got = session.run(None, {name: tensor.detach().numpy() for name, tensor in zip(in_names, inputs)})
        errors = [float(np.max(np.abs(g - e.detach().numpy()))) for g, e in zip(got, expected)]
        report = {"max_abs_error": max(errors), "velocity_error": errors[0], "frames": frames,
                  "inputs": in_names, "outputs": out_names}
        if errors[0] > TOLERANCE or max(errors) > TOLERANCE * 10:
            raise RuntimeError(f"ONNX export differs from PyTorch: {report}")
        tmp.replace(path)
        path.with_suffix(".json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        tmp.unlink(missing_ok=True)


def make_session(path: Path, threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")  # no busy-wait next to the game
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class OnnxDiT:
    """Runs the steady-state DiT call through ONNX Runtime."""

    def __init__(self, session, vc, frames: int, rope: RopeTable):
        self.session = session
        self.frames = frames
        self.lengths = cache_lengths(vc)
        self.key_len = max(self.lengths) + frames
        self.rope = rope
        self.n_layers = len(self.lengths)
        self.names = [i.name for i in session.get_inputs()]

    def ready(self, kv_cache) -> bool:
        return kv_cache is not None and all(
            pair[0].shape[2] == n for pair, n in zip(kv_cache, self.lengths))

    def __call__(self, x, t, r, cond, spks, gtm_kv, offset, kv_cache):
        freqs = self.rope(offset + self.frames)[0][:, -self.key_len:]
        feeds = {"x": x, "t": t, "r": r, "cond": cond, "spks": spks,
                 "k_mem": gtm_kv[0], "v_mem": gtm_kv[1], "freqs": freqs}
        for i, (k, v) in enumerate(kv_cache):
            feeds[f"k{i}"], feeds[f"v{i}"] = k, v
        out = self.session.run(None, {k: np.ascontiguousarray(v.numpy() if hasattr(v, "numpy") else v)
                                      for k, v in feeds.items()})
        u = torch.from_numpy(out[0])
        kv = [(torch.from_numpy(out[1 + 2 * i]), torch.from_numpy(out[2 + 2 * i]))
              for i in range(self.n_layers)]
        return u, kv
