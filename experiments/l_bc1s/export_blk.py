"""export_blk.py — single L-block Conv2d-k1 BC1S prototype.

Goal: measure whether Apple's ml-ane-transformers BC1S recipe (every
nn.Linear rewritten as nn.Conv2d(kernel=1) on (B, C, 1, S) tensors)
drops ANE block latency vs. the shipped ae_l_kv_blk00.mlpackage.

Self-contained. Does NOT import from vla-impl-pytorch-pi0. Weights load
directly from the HuggingFace safetensors cache for lerobot/pi0_base.

Config (verified against safetensors + layout.json; note the π0 paper
has a typo at num_heads=18 — the real value is 8):
  width=2048  depth=18  mlp_dim=16384
  num_heads=8  num_kv_heads=1  head_dim=256
  rms_eps=1e-6  rope_theta=10000
  seq_len=304  (256 vision + 48 text; bidirectional attention, no mask)

Outputs (all under experiments/l_bc1s/outputs/):
  l_ane_bc1s_blk00.mlpackage  — BC1S block, ANE-biased fp16
  ref/linear_in.bin           — canned fp16 input, (1, 304, 2048)
  ref/linear_out.bin          — Linear baseline output
  ref/bc1s_out.bin            — BC1S PyTorch output
  ref/meta.txt                — shapes + cos_linear_vs_bc1s

Usage:
  uv run --with torch --with safetensors --with coremltools --with numpy \\
      realtime-vla-mac-impl/experiments/l_bc1s/export_blk.py
  uv run --with torch --with safetensors --with numpy \\
      realtime-vla-mac-impl/experiments/l_bc1s/export_blk.py --no-convert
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
RMS_EPS   = 1e-6
ROPE_BASE = 10000.0
SEQ_LEN   = 304

OUT = Path(__file__).resolve().parent / "outputs"


def precompute_rope(seq_len: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    d_half = head_dim // 2
    freq = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32)
    inv_timescale = 1.0 / (base ** freq)
    positions = torch.arange(seq_len, dtype=torch.float32)
    rad = torch.einsum("l,h->lh", positions, inv_timescale)
    return torch.sin(rad), torch.cos(rad)  # each (L, D/2)


D_HALF = HEAD_DIM // 2  # 128; constant so traced graph stays shape-free.


def apply_rope_blhd(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: (B, L, H, D); sin/cos: (L, D/2) → broadcast to (1, L, 1, D/2)
    x1, x2 = x.split(D_HALF, dim=-1)
    sin_b = sin[None, :, None, :]
    cos_b = cos[None, :, None, :]
    return torch.cat([x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b], dim=-1)


def apply_rope_bdls(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: (B, H, D, S); sin/cos: (L=S, D/2)
    x1, x2 = x.split(D_HALF, dim=-2)   # each (B, H, D/2, S)
    sin_b = sin.t()[None, None, :, :]  # (1, 1, D/2, S)
    cos_b = cos.t()[None, None, :, :]
    return torch.cat([x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b], dim=-2)


class LBlockLinear(nn.Module):
    """Apples-to-apples Linear reference. Tensor layout (B, L, C)."""

    def __init__(self):
        super().__init__()
        self.input_layernorm_w = nn.Parameter(torch.zeros(HIDDEN))
        self.post_attention_layernorm_w = nn.Parameter(torch.zeros(HIDDEN))
        self.q_proj = nn.Linear(HIDDEN, N_HEAD * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_HEAD * HEAD_DIM, HIDDEN, bias=False)
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Gemma RMSNorm: x / rms(x) * (1 + w). Compute in fp32 for stability.
        dt = x.dtype
        xf = x.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        return (xn * (1.0 + w.float())).to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (1, SEQ_LEN, HIDDEN). Shapes are hardcoded so the traced
        # graph never carries shape-derived ints.
        residual = x
        h = self._rmsnorm(x, self.input_layernorm_w)
        q = self.q_proj(h).view(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        k = self.k_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        v = self.v_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        q = apply_rope_blhd(q, self.rope_sin, self.rope_cos)
        k = apply_rope_blhd(k, self.rope_sin, self.rope_cos)
        k = k.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        v = v.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        q = q.transpose(1, 2)  # (1, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        attn_out = torch.matmul(probs, v)  # (1, H, L, D)
        attn_out = attn_out.transpose(1, 2).reshape(1, SEQ_LEN, N_HEAD * HEAD_DIM)
        x = residual + self.o_proj(attn_out)
        residual = x
        h2 = self._rmsnorm(x, self.post_attention_layernorm_w)
        gate = F.gelu(self.gate_proj(h2), approximate="tanh")
        mlp_out = self.down_proj(gate * self.up_proj(h2))
        return residual + mlp_out


class LBlockBC1S(nn.Module):
    """BC1S block per Apple ml-ane-transformers recipe. Tensor layout
    (B, C, 1, S). Every projection is nn.Conv2d(kernel=1). Attention
    reshapes channels → heads and uses torch.matmul (einsum avoided for
    coremltools conversion friendliness)."""

    def __init__(self):
        super().__init__()
        self.input_layernorm_w = nn.Parameter(torch.zeros(HIDDEN))
        self.post_attention_layernorm_w = nn.Parameter(torch.zeros(HIDDEN))
        self.q_proj = nn.Conv2d(HIDDEN, N_HEAD * HEAD_DIM, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(HIDDEN, N_KV_HEAD * HEAD_DIM, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(HIDDEN, N_KV_HEAD * HEAD_DIM, kernel_size=1, bias=False)
        self.o_proj = nn.Conv2d(N_HEAD * HEAD_DIM, HIDDEN, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv2d(HIDDEN, FFN, kernel_size=1, bias=False)
        self.up_proj   = nn.Conv2d(HIDDEN, FFN, kernel_size=1, bias=False)
        self.down_proj = nn.Conv2d(FFN, HIDDEN, kernel_size=1, bias=False)
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    @staticmethod
    def _rmsnorm_bc1s(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 1, S). Normalize on C (dim=1). fp32 for stability.
        dt = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=1, keepdim=True)
        xn = xf * torch.rsqrt(var + RMS_EPS)
        return (xn * (1.0 + w.float().view(1, -1, 1, 1))).to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (1, HIDDEN, 1, SEQ_LEN). Shapes hardcoded for trace-friendliness.
        residual = x
        h = self._rmsnorm_bc1s(x, self.input_layernorm_w)
        q = self.q_proj(h).view(1, N_HEAD,    HEAD_DIM, SEQ_LEN)
        k = self.k_proj(h).view(1, N_KV_HEAD, HEAD_DIM, SEQ_LEN)
        v = self.v_proj(h).view(1, N_KV_HEAD, HEAD_DIM, SEQ_LEN)
        q = apply_rope_bdls(q, self.rope_sin, self.rope_cos)
        k = apply_rope_bdls(k, self.rope_sin, self.rope_cos)
        k = k.expand(1, N_HEAD, HEAD_DIM, SEQ_LEN)
        v = v.expand(1, N_HEAD, HEAD_DIM, SEQ_LEN)
        # Attention with (B, H, D, S) layout throughout:
        # att[qi, ki] = sum_d q[d, qi] · k[d, ki]  →  qᵀ @ k  (1,H,S,S)
        att = torch.matmul(q.transpose(-1, -2), k) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        # out[d, qi] = sum_k p[qi, ki] · v[d, ki]  →  v @ pᵀ  (1,H,D,S)
        attn_out = torch.matmul(v, probs.transpose(-1, -2))
        attn_bc1s = attn_out.reshape(1, N_HEAD * HEAD_DIM, 1, SEQ_LEN)
        x = residual + self.o_proj(attn_bc1s)
        residual = x
        h2 = self._rmsnorm_bc1s(x, self.post_attention_layernorm_w)
        gate = F.gelu(self.gate_proj(h2), approximate="tanh")
        mlp_out = self.down_proj(gate * self.up_proj(h2))
        return residual + mlp_out


def load_block_weights(blk_idx: int) -> dict[str, torch.Tensor]:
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
            t = f.get_tensor(f"{L_PREFIX}{blk_idx}.{name}")
            w[name] = t.float()
    return w


def set_linear(m: LBlockLinear, w: dict[str, torch.Tensor]) -> None:
    m.input_layernorm_w.data.copy_(w["input_layernorm.weight"])
    m.post_attention_layernorm_w.data.copy_(w["post_attention_layernorm.weight"])
    m.q_proj.weight.data.copy_(w["self_attn.q_proj.weight"])
    m.k_proj.weight.data.copy_(w["self_attn.k_proj.weight"])
    m.v_proj.weight.data.copy_(w["self_attn.v_proj.weight"])
    m.o_proj.weight.data.copy_(w["self_attn.o_proj.weight"])
    m.gate_proj.weight.data.copy_(w["mlp.gate_proj.weight"])
    m.up_proj.weight.data.copy_(w["mlp.up_proj.weight"])
    m.down_proj.weight.data.copy_(w["mlp.down_proj.weight"])


def set_bc1s(m: LBlockBC1S, w: dict[str, torch.Tensor]) -> None:
    m.input_layernorm_w.data.copy_(w["input_layernorm.weight"])
    m.post_attention_layernorm_w.data.copy_(w["post_attention_layernorm.weight"])
    # Linear weight (out, in) → Conv2d weight (out, in, 1, 1).
    for src_name, dst in [
        ("self_attn.q_proj.weight",  m.q_proj),
        ("self_attn.k_proj.weight",  m.k_proj),
        ("self_attn.v_proj.weight",  m.v_proj),
        ("self_attn.o_proj.weight",  m.o_proj),
        ("mlp.gate_proj.weight",     m.gate_proj),
        ("mlp.up_proj.weight",       m.up_proj),
        ("mlp.down_proj.weight",     m.down_proj),
    ]:
        dst.weight.data.copy_(w[src_name].unsqueeze(-1).unsqueeze(-1))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).float(), b.reshape(-1).float()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blk", type=int, default=0)
    ap.add_argument("--no-convert", action="store_true", help="Skip coremltools conversion")
    args = ap.parse_args()

    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ref").mkdir(parents=True, exist_ok=True)

    w = load_block_weights(args.blk)
    linear = LBlockLinear().eval()
    bc1s   = LBlockBC1S().eval()
    set_linear(linear, w)
    set_bc1s(bc1s, w)

    x_blc = torch.randn(1, SEQ_LEN, HIDDEN, dtype=torch.float32)

    with torch.no_grad():
        y_lin  = linear(x_blc)                                      # (1, 304, 2048)
        x_bcs  = x_blc.transpose(1, 2).unsqueeze(2).contiguous()    # (1, 2048, 1, 304)
        y_bcs  = bc1s(x_bcs)                                        # fp32 ref
        y_bcs_blc = y_bcs.squeeze(2).transpose(1, 2).contiguous()

        # fp16-compute reference: matches ANE's native precision so the
        # correctness gate isn't penalised by fp16-vs-fp32 reference drift.
        bc1s_half = LBlockBC1S().eval()
        set_bc1s(bc1s_half, w)
        bc1s_half = bc1s_half.half()
        x_bcs_half = x_bcs.half()
        y_bcs_fp16 = bc1s_half(x_bcs_half)                          # (1, 2048, 1, 304) fp16

    c = cos_sim(y_lin, y_bcs_blc)
    max_abs = float((y_lin - y_bcs_blc).abs().max())
    print(f"[l-bc1s] blk{args.blk:02d}  cos(Linear,BC1S)={c:.7f}  max|diff|={max_abs:.3e}")

    c_fp16 = cos_sim(y_bcs_fp16, y_bcs)
    print(f"[l-bc1s] cos(BC1S-fp16, BC1S-fp32)={c_fp16:.7f}  "
          f"max|diff|={float((y_bcs_fp16.float() - y_bcs).abs().max()):.3e}")

    # Persist reference tensors for downstream Obj-C probe. The ANE is fp16,
    # so compare it against the fp16-compute reference.
    x_bcs.half().numpy().tofile(OUT / "ref" / "linear_in.bin")
    y_lin.half().numpy().tofile(OUT / "ref" / "linear_out.bin")
    y_bcs.half().numpy().tofile(OUT / "ref" / "bc1s_out.bin")
    y_bcs_fp16.numpy().tofile(OUT / "ref" / "bc1s_out_fp16.bin")
    with open(OUT / "ref" / "meta.txt", "w") as f:
        f.write(f"blk={args.blk}\n")
        f.write(f"input_bc1s_shape=(1, 2048, 1, 304)  dtype=fp16\n")
        f.write(f"output_bc1s_shape=(1, 2048, 1, 304) dtype=fp16\n")
        f.write(f"cos_linear_vs_bc1s_fp32={c:.7f}\n")
        f.write(f"cos_bc1s_fp16_vs_fp32={c_fp16:.7f}\n")
        f.write(f"max_abs_diff_linear_vs_bc1s={max_abs:.4e}\n")

    if args.no_convert:
        print("[l-bc1s] --no-convert: skipping coremltools export")
        return

    import coremltools as ct
    print("[l-bc1s] tracing BC1S block for coremltools…")
    bc1s_half = bc1s.half().eval()
    x_bcs_half = x_bcs.half()
    traced = torch.jit.trace(bc1s_half, x_bcs_half)

    print("[l-bc1s] converting to mlprogram (ANE-biased fp16)…")
    mlpkg = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x_bc1s", shape=x_bcs_half.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="y_bc1s", dtype=np.float16)],
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
    )
    pkg_path = OUT / f"l_ane_bc1s_blk{args.blk:02d}.mlpackage"
    mlpkg.save(str(pkg_path))
    print(f"[l-bc1s] saved {pkg_path}")


if __name__ == "__main__":
    main()
