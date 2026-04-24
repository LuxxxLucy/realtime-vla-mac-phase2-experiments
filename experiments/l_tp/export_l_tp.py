"""export_l_tp.py — Token-parallel L exporter for Pi0LPrefixTP.

Per L block, emits three mlpackages that together replicate one
`l_kv_blk*.mlpackage` under a TP-MLP split:

  l_tp_pre_blk{n}.mlpackage
    input  x (1, 304, 2048) fp16
    outputs
      attn_out (1, 304, 2048) fp16    post-residual1
      h        (1, 304, 2048) fp16    rms2(attn_out) — MLP input
      k        (1, 304, 1, 256) fp16  post-RoPE K
      v        (1, 304, 1, 256) fp16  post-RoPE V (pre-expand)
    ops: rms1 + q/k/v/o + RoPE + softmax + attn + residual1 + rms2.

  l_tp_mlp_ane_n{N_A}_blk{n}.mlpackage   (compiled for ANE)
    inputs attn_out (1, 304, 2048), h (1, 304, 2048)  fp16
    output y_ane (1, N_A, 2048) fp16
    ops: slice [0:N_A] on attn_out + h; MLP on h_slice; residual2.

  l_tp_mlp_gpu_n{N_G}_blk{n}.mlpackage   (compiled for GPU)
    inputs attn_out (1, 304, 2048), h (1, 304, 2048)  fp16
    output y_gpu (1, N_G, 2048) fp16
    ops: slice [N_A:304] on attn_out + h; MLP on h_slice; residual2.

Default split N_A=191, N_G=113 (measured optimum from G ablation:
ANE MLP 15.42 ms, GPU MLP 26.08 ms per block at 304 tokens → 1.69:1).

Weights + Path-C RMSNorm match experiments/l_stack/export_stack.py and
the shipped l_kv_blk*.mlpackage. The ANE shards receive full-304 inputs
and slice internally so the caller can hand one MLMultiArray directly —
no pre-slicing on the host.

Run:
  uv run --with torch --with safetensors --with numpy --with coremltools \\
      realtime-vla-mac-impl/experiments/l_tp/export_l_tp.py

  # single block (for iteration):
  uv run ... export_l_tp.py --only 0

  # different split:
  uv run ... export_l_tp.py --n-ane 176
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
N_LAYERS  = 18

OUT = Path(__file__).resolve().parent.parent.parent.parent / "_artifacts" / "models"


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
    # Escapes fp16 Σx² overflow on ANE. See research/ane-precision-findings.md.
    xc = torch.cat([x, -x], dim=-1)
    xn = F.layer_norm(xc, normalized_shape=(2 * HIDDEN,), eps=RMS_EPS)
    xn = xn[..., :HIDDEN]
    return xn * (1.0 + w)


class LTPPre(nn.Module):
    """rms1 + attn + residual1 + rms2. Emits (attn_out, h, k, v) so the
    caller can dispatch two MLP shards in parallel. K/V are post-RoPE but
    pre-expand, matching the shipped l_kv_blk*.mlpackage contract."""
    def __init__(self):
        super().__init__()
        self.input_ln_w = nn.Parameter(torch.zeros(HIDDEN))
        self.post_ln_w  = nn.Parameter(torch.zeros(HIDDEN))
        self.q_proj = nn.Linear(HIDDEN, N_HEAD * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_HEAD * HEAD_DIM, HIDDEN, bias=False)
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor):
        residual = x
        h1 = _rmsnorm(x, self.input_ln_w)
        q = self.q_proj(h1).view(1, SEQ_LEN, N_HEAD,    HEAD_DIM)
        k = self.k_proj(h1).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        v = self.v_proj(h1).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        q = apply_rope(q, self.rope_sin, self.rope_cos)
        k = apply_rope(k, self.rope_sin, self.rope_cos)
        k_out = k
        v_out = v
        k_e = k.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        v_e = v.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        qh = q.transpose(1, 2)
        kh = k_e.transpose(1, 2)
        vh = v_e.transpose(1, 2)
        att = torch.matmul(qh, kh.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(1, SEQ_LEN, N_HEAD * HEAD_DIM)
        attn_out = residual + self.o_proj(attn_out)
        h = _rmsnorm(attn_out, self.post_ln_w)
        return attn_out, h, k_out, v_out


class LTPMLPShard(nn.Module):
    """MLP shard for TP split. Takes full attn_out + h as inputs, slices
    internally to `[tok_start:tok_end]`, runs MLP on the slice, adds
    residual2 from the same slice of attn_out."""
    def __init__(self, tok_start: int, tok_end: int):
        super().__init__()
        self.tok_start = tok_start
        self.tok_end = tok_end
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, attn_out: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        a = attn_out[:, self.tok_start : self.tok_end, :]
        hs = h[:, self.tok_start : self.tok_end, :]
        gate = F.gelu(self.gate_proj(hs), approximate="tanh")
        mlp_out = self.down_proj(gate * self.up_proj(hs))
        return a + mlp_out


class LBlockRef(nn.Module):
    """Full reference block matching shipped l_kv_blk* semantics. Used only
    to cross-check that pre + mlp_ane + mlp_gpu assemble back into the same
    output as a full block forward."""
    def __init__(self):
        super().__init__()
        self.pre = LTPPre()
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor):
        attn_out, h, k, v = self.pre(x)
        gate = F.gelu(self.gate_proj(h), approximate="tanh")
        mlp_out = self.down_proj(gate * self.up_proj(h))
        y = attn_out + mlp_out
        return y, k, v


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


def load_pre_weights(m: LTPPre, w: dict[str, torch.Tensor]) -> None:
    m.input_ln_w.data.copy_(w["input_layernorm.weight"])
    m.post_ln_w.data.copy_(w["post_attention_layernorm.weight"])
    m.q_proj.weight.data.copy_(w["self_attn.q_proj.weight"])
    m.k_proj.weight.data.copy_(w["self_attn.k_proj.weight"])
    m.v_proj.weight.data.copy_(w["self_attn.v_proj.weight"])
    m.o_proj.weight.data.copy_(w["self_attn.o_proj.weight"])


def load_mlp_weights(m: LTPMLPShard | LBlockRef, w: dict[str, torch.Tensor]) -> None:
    m.gate_proj.weight.data.copy_(w["mlp.gate_proj.weight"])
    m.up_proj.weight.data.copy_(w["mlp.up_proj.weight"])
    m.down_proj.weight.data.copy_(w["mlp.down_proj.weight"])


def load_ref_weights(m: LBlockRef, w: dict[str, torch.Tensor]) -> None:
    load_pre_weights(m.pre, w)
    load_mlp_weights(m, w)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).float(), b.reshape(-1).float()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))


def convert_pre(model: LTPPre, pkg_path: Path, sample: torch.Tensor, target: str) -> None:
    import coremltools as ct
    with torch.no_grad():
        traced = torch.jit.trace(model, sample)
    cu = ct.ComputeUnit.CPU_AND_NE if target == "ane" else (
         ct.ComputeUnit.CPU_AND_GPU if target == "gpu" else ct.ComputeUnit.CPU_ONLY)
    mlpkg = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=sample.shape, dtype=np.float16)],
        outputs=[
            ct.TensorType(name="attn_out", dtype=np.float16),
            ct.TensorType(name="h",        dtype=np.float16),
            ct.TensorType(name="k",        dtype=np.float16),
            ct.TensorType(name="v",        dtype=np.float16),
        ],
        compute_units=cu,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
    )
    mlpkg.save(str(pkg_path))


def convert_mlp(model: LTPMLPShard, pkg_path: Path, samples: tuple[torch.Tensor, torch.Tensor],
                target: str, out_name: str) -> None:
    import coremltools as ct
    attn_out, h = samples
    with torch.no_grad():
        traced = torch.jit.trace(model, (attn_out, h))
    cu = ct.ComputeUnit.CPU_AND_NE if target == "ane" else (
         ct.ComputeUnit.CPU_AND_GPU if target == "gpu" else ct.ComputeUnit.CPU_ONLY)
    mlpkg = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="attn_out", shape=attn_out.shape, dtype=np.float16),
            ct.TensorType(name="h",        shape=h.shape,        dtype=np.float16),
        ],
        outputs=[ct.TensorType(name=out_name, dtype=np.float16)],
        compute_units=cu,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
    )
    mlpkg.save(str(pkg_path))


def validate_block(blk_idx: int, w: dict[str, torch.Tensor], n_ane: int, n_gpu: int) -> float:
    """Confirm pre + mlp_ane + mlp_gpu assembled in PyTorch == full block."""
    ref = LBlockRef().eval().half()
    load_ref_weights(ref, w)
    pre = LTPPre().eval().half()
    load_pre_weights(pre, w)
    mlp_ane = LTPMLPShard(0, n_ane).eval().half()
    mlp_gpu = LTPMLPShard(n_ane, n_ane + n_gpu).eval().half()
    load_mlp_weights(mlp_ane, w)
    load_mlp_weights(mlp_gpu, w)

    x = torch.randn(1, SEQ_LEN, HIDDEN, dtype=torch.float16)
    with torch.no_grad():
        y_ref, k_ref, v_ref = ref(x)
        attn_out, h, k_tp, v_tp = pre(x)
        y_ane = mlp_ane(attn_out, h)
        y_gpu = mlp_gpu(attn_out, h)
        y_tp = torch.cat([y_ane, y_gpu], dim=1)

    cos_y = cos_sim(y_ref, y_tp)
    cos_k = cos_sim(k_ref, k_tp)
    cos_v = cos_sim(v_ref, v_tp)
    max_y = float((y_ref - y_tp).abs().max())
    print(f"[validate] blk{blk_idx:02d}  cos(y)={cos_y:.7f}  "
          f"cos(k)={cos_k:.7f}  cos(v)={cos_v:.7f}  |y_diff|max={max_y:.3e}")
    return cos_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ane", type=int, default=191, help="ANE token count")
    ap.add_argument("--only",  type=int, default=None, help="export only this block index")
    ap.add_argument("--validate-only", action="store_true", help="skip CoreML export; PyTorch validate only")
    ap.add_argument("--skip-validate", action="store_true", help="skip PyTorch validation")
    ap.add_argument("--out-dir", type=str, default=str(OUT), help="output directory")
    args = ap.parse_args()

    n_ane = args.n_ane
    n_gpu = SEQ_LEN - n_ane
    assert 0 < n_ane < SEQ_LEN, f"bad split: {n_ane}/{n_gpu}"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pkg_pre_fmt = "l_tp_pre_blk{i:02d}.mlpackage"
    pkg_ane_fmt = f"l_tp_mlp_ane_n{n_ane}_blk{{i:02d}}.mlpackage"
    pkg_gpu_fmt = f"l_tp_mlp_gpu_n{n_gpu}_blk{{i:02d}}.mlpackage"

    torch.manual_seed(0)

    blk_indices = [args.only] if args.only is not None else list(range(N_LAYERS))

    for i in blk_indices:
        print(f"[export] === blk{i:02d}  split=(ANE {n_ane} / GPU {n_gpu}) ===")
        w = load_block_weights(i, torch.float16)

        if not args.skip_validate:
            validate_block(i, w, n_ane, n_gpu)

        if args.validate_only:
            continue

        # Build and export pre.
        pre = LTPPre().eval().half()
        load_pre_weights(pre, w)
        x_sample = torch.randn(1, SEQ_LEN, HIDDEN, dtype=torch.float16)

        pre_path = out_dir / pkg_pre_fmt.format(i=i)
        if not pre_path.exists():
            print(f"[export]   tracing + converting pre → {pre_path.name}")
            convert_pre(pre, pre_path, x_sample, target="ane")
        else:
            print(f"[export]   pre already present: {pre_path.name}")

        # For MLP shards, generate realistic (attn_out, h) samples by running pre.
        with torch.no_grad():
            attn_out_s, h_s, _, _ = pre(x_sample)

        # ANE shard.
        mlp_ane = LTPMLPShard(0, n_ane).eval().half()
        load_mlp_weights(mlp_ane, w)
        ane_path = out_dir / pkg_ane_fmt.format(i=i)
        if not ane_path.exists():
            print(f"[export]   tracing + converting mlp_ane → {ane_path.name}")
            convert_mlp(mlp_ane, ane_path, (attn_out_s, h_s), target="ane", out_name="y_ane")
        else:
            print(f"[export]   mlp_ane already present: {ane_path.name}")

        # GPU shard.
        mlp_gpu = LTPMLPShard(n_ane, SEQ_LEN).eval().half()
        load_mlp_weights(mlp_gpu, w)
        gpu_path = out_dir / pkg_gpu_fmt.format(i=i)
        if not gpu_path.exists():
            print(f"[export]   tracing + converting mlp_gpu → {gpu_path.name}")
            convert_mlp(mlp_gpu, gpu_path, (attn_out_s, h_s), target="gpu", out_name="y_gpu")
        else:
            print(f"[export]   mlp_gpu already present: {gpu_path.name}")

    print("[export] done")


if __name__ == "__main__":
    main()
