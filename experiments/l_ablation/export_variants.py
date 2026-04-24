"""export_variants.py — G per-op ablation: six single-block variants.

All variants share blk00 weights, Path-C RMSNorm, (1, 304, 2048) fp16 I/O.
Single-input / single-output so CoreML graph partitioning stays identical;
deltas measure work, not output marshalling.

Aggregate-delta variants (G1):
  l_blk_full.mlpackage      — rms1 + attn + rms2 + MLP + residuals
  l_blk_no_mlp.mlpackage    — rms1 + attn + residual   (skips rms2 + MLP)
  l_blk_no_attn.mlpackage   — rms2 + MLP + residual    (skips rms1 + attention)

Op-isolated variants (G2):
  l_op_rms.mlpackage        — one Path-C RMSNorm (rms1 only)
  l_op_mlp.mlpackage        — gate + up + gelu + mul + down  (no rms, no residual)
  l_op_attn.mlpackage       — q/k/v/o + RoPE + softmax + matmul  (no rms, no residual)

Cost attribution:
  MLP pure  ≈ p50(l_op_mlp)
  Attn pure ≈ p50(l_op_attn)
  RMSNorm   ≈ p50(l_op_rms)
  MLP + rms2  ≈ p50(full) - p50(no_mlp)     (consistency check)
  Attn + rms1 ≈ p50(full) - p50(no_attn)    (consistency check)

Weights and Path-C RMSNorm follow realtime-vla-mac-impl/experiments/
l_stack/export_stack.py (which matches the shipped l_kv_blk*.mlpackage).

Run:
  uv run --with torch --with safetensors --with numpy --with coremltools \\
      realtime-vla-mac-impl/experiments/l_ablation/export_variants.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SAFETENSORS = (
    Path.home()
    / ".cache/huggingface/hub/models--lerobot--pi0_base"
    / "snapshots/26b99b9439acb1e352439e34ee9c67af0d76efa3/model.safetensors"
)
L_PREFIX = "paligemma_with_expert.paligemma.model.language_model.layers."

HIDDEN    = 2048
FFN       = 16384
N_HEAD    = 8
N_KV_HEAD = 1
HEAD_DIM  = 256
D_HALF    = HEAD_DIM // 2
RMS_EPS   = 1e-6
ROPE_BASE = 10000.0
SEQ_LEN   = 304

OUT = Path(__file__).resolve().parent / "outputs"


def precompute_rope(seq_len: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    d_half = head_dim // 2
    freq = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32)
    inv_ts = 1.0 / (base ** freq)
    pos = torch.arange(seq_len, dtype=torch.float32)
    rad = torch.einsum("l,h->lh", pos, inv_ts)
    return torch.sin(rad), torch.cos(rad)


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.split(D_HALF, dim=-1)
    s = sin[None, :, None, :]
    c = cos[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # Path-C: LayerNorm of concat([x, -x]) equals RMSNorm of x (mean=0).
    # Escapes ANE fp16 Σx² overflow. See research/ane-precision-findings.md.
    xc = torch.cat([x, -x], dim=-1)
    xn = F.layer_norm(xc, normalized_shape=(2 * HIDDEN,), eps=RMS_EPS)
    xn = xn[..., :HIDDEN]
    return xn * (1.0 + w)


class _BlockBase(nn.Module):
    def __init__(self, *, need_attn: bool, need_mlp: bool):
        super().__init__()
        self.need_attn = need_attn
        self.need_mlp  = need_mlp
        if need_attn:
            self.input_ln_w = nn.Parameter(torch.zeros(HIDDEN))
            self.q_proj = nn.Linear(HIDDEN, N_HEAD * HEAD_DIM, bias=False)
            self.k_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
            self.v_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
            self.o_proj = nn.Linear(N_HEAD * HEAD_DIM, HIDDEN, bias=False)
        if need_mlp:
            self.post_ln_w = nn.Parameter(torch.zeros(HIDDEN))
            self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
            self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
            self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        h = _rmsnorm(x, self.input_ln_w)
        q = self.q_proj(h).view(1, SEQ_LEN, N_HEAD,    HEAD_DIM)
        k = self.k_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        v = self.v_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        q = apply_rope(q, self.rope_sin, self.rope_cos)
        k = apply_rope(k, self.rope_sin, self.rope_cos)
        k_e = k.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        v_e = v.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        qh = q.transpose(1, 2)
        kh = k_e.transpose(1, 2)
        vh = v_e.transpose(1, 2)
        att = torch.matmul(qh, kh.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        attn = torch.matmul(probs, vh).transpose(1, 2).reshape(1, SEQ_LEN, N_HEAD * HEAD_DIM)
        return self.o_proj(attn)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h2 = _rmsnorm(x, self.post_ln_w)
        gate = F.gelu(self.gate_proj(h2), approximate="tanh")
        return self.down_proj(gate * self.up_proj(h2))


class LBlockFull(_BlockBase):
    def __init__(self):
        super().__init__(need_attn=True, need_mlp=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._attn(x)
        x = x + self._mlp(x)
        return x


class LBlockNoMLP(_BlockBase):
    def __init__(self):
        super().__init__(need_attn=True, need_mlp=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._attn(x)


class LBlockNoAttn(_BlockBase):
    def __init__(self):
        super().__init__(need_attn=False, need_mlp=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._mlp(x)


class LOpRMS(nn.Module):
    """Single Path-C RMSNorm (rms1 only). Output (1, 304, 2048) fp16."""
    def __init__(self):
        super().__init__()
        self.input_ln_w = nn.Parameter(torch.zeros(HIDDEN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rmsnorm(x, self.input_ln_w)


class LOpMLP(nn.Module):
    """MLP ops only (gate + up + gelu + mul + down). No RMSNorm, no residual.
    Input fed directly to gate_proj/up_proj — skips rms2 to isolate MLP compute."""
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.gelu(self.gate_proj(x), approximate="tanh")
        return self.down_proj(gate * self.up_proj(x))


class LOpAttn(nn.Module):
    """Attention ops only (q/k/v/o + RoPE + matmul + softmax). No RMSNorm,
    no residual. Input fed directly to q/k/v_proj — skips rms1 to isolate
    attention compute."""
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, N_HEAD * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_HEAD * HEAD_DIM, HIDDEN, bias=False)
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x).view(1, SEQ_LEN, N_HEAD,    HEAD_DIM)
        k = self.k_proj(x).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        v = self.v_proj(x).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        q = apply_rope(q, self.rope_sin, self.rope_cos)
        k = apply_rope(k, self.rope_sin, self.rope_cos)
        k_e = k.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        v_e = v.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        qh = q.transpose(1, 2)
        kh = k_e.transpose(1, 2)
        vh = v_e.transpose(1, 2)
        att = torch.matmul(qh, kh.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        attn = torch.matmul(probs, vh).transpose(1, 2).reshape(1, SEQ_LEN, N_HEAD * HEAD_DIM)
        return self.o_proj(attn)


def load_block_weights(blk_idx: int, target_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    keys = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    ]
    w: dict[str, torch.Tensor] = {}
    with safe_open(str(SAFETENSORS), framework="pt") as f:
        for name in keys:
            w[name] = f.get_tensor(f"{L_PREFIX}{blk_idx}.{name}").to(target_dtype)
    return w


def apply_weights(model: nn.Module, w: dict[str, torch.Tensor]) -> None:
    if isinstance(model, _BlockBase):
        if model.need_attn:
            model.input_ln_w.data.copy_(w["input_layernorm.weight"])
            model.q_proj.weight.data.copy_(w["self_attn.q_proj.weight"])
            model.k_proj.weight.data.copy_(w["self_attn.k_proj.weight"])
            model.v_proj.weight.data.copy_(w["self_attn.v_proj.weight"])
            model.o_proj.weight.data.copy_(w["self_attn.o_proj.weight"])
        if model.need_mlp:
            model.post_ln_w.data.copy_(w["post_attention_layernorm.weight"])
            model.gate_proj.weight.data.copy_(w["mlp.gate_proj.weight"])
            model.up_proj.weight.data.copy_(w["mlp.up_proj.weight"])
            model.down_proj.weight.data.copy_(w["mlp.down_proj.weight"])
    elif isinstance(model, LOpRMS):
        model.input_ln_w.data.copy_(w["input_layernorm.weight"])
    elif isinstance(model, LOpMLP):
        model.gate_proj.weight.data.copy_(w["mlp.gate_proj.weight"])
        model.up_proj.weight.data.copy_(w["mlp.up_proj.weight"])
        model.down_proj.weight.data.copy_(w["mlp.down_proj.weight"])
    elif isinstance(model, LOpAttn):
        model.q_proj.weight.data.copy_(w["self_attn.q_proj.weight"])
        model.k_proj.weight.data.copy_(w["self_attn.k_proj.weight"])
        model.v_proj.weight.data.copy_(w["self_attn.v_proj.weight"])
        model.o_proj.weight.data.copy_(w["self_attn.o_proj.weight"])
    else:
        raise TypeError(f"unknown model class: {type(model).__name__}")


def convert_and_save(model: nn.Module, pkg_name: str, sample: torch.Tensor) -> None:
    import coremltools as ct
    print(f"[l-ablation] tracing {pkg_name} …")
    with torch.no_grad():
        traced = torch.jit.trace(model, sample)
    print(f"[l-ablation] converting {pkg_name} to mlprogram (fp16, CPU+ANE) …")
    mlpkg = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=sample.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="y", dtype=np.float16)],
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
    )
    pkg_path = OUT / pkg_name
    mlpkg.save(str(pkg_path))
    print(f"[l-ablation] saved {pkg_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blk", type=int, default=0)
    ap.add_argument("--no-convert", action="store_true")
    ap.add_argument("--only",
                    choices=["full", "no_mlp", "no_attn",
                             "op_rms", "op_mlp", "op_attn"],
                    default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)

    w = load_block_weights(args.blk, torch.float16)

    x = torch.randn(1, SEQ_LEN, HIDDEN, dtype=torch.float16)
    # Persist a canned fp16 input alongside the mlpackages so the bench
    # driver doesn't depend on the l_stack ref tree. All variants share it.
    x.numpy().tofile(OUT / "x_in.bin")

    variants = [
        ("full",    "l_blk_full.mlpackage",    LBlockFull),
        ("no_mlp",  "l_blk_no_mlp.mlpackage",  LBlockNoMLP),
        ("no_attn", "l_blk_no_attn.mlpackage", LBlockNoAttn),
        ("op_rms",  "l_op_rms.mlpackage",      LOpRMS),
        ("op_mlp",  "l_op_mlp.mlpackage",      LOpMLP),
        ("op_attn", "l_op_attn.mlpackage",     LOpAttn),
    ]

    for tag, pkg_name, cls in variants:
        if args.only and args.only != tag:
            continue
        print(f"[l-ablation] building variant={tag} blk={args.blk}")
        model = cls().eval().half()
        apply_weights(model, w)
        with torch.no_grad():
            y = model(x)
        print(f"[l-ablation]   y shape={tuple(y.shape)}  |y|max={y.abs().max().item():.3f}")
        if args.no_convert:
            print(f"[l-ablation]   --no-convert: skipping {pkg_name}")
            continue
        convert_and_save(model, pkg_name, x)


if __name__ == "__main__":
    main()
