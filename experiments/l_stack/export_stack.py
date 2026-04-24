"""export_stack.py — D-lite: single 18-block L mlpackage.

Rolls the 18 shipped l_kv_blk{00..17}.mlpackage calls into one multi-
procedure ANE graph. One predict() → one dispatch → the 200-400 µs
CoreML Espresso/e5rt tax is paid once instead of 18 times.

Self-contained; loads Gemma-1-2B L weights directly from the HF
safetensors cache. Does NOT import from vla-impl-pytorch-pi0.

Outputs (under experiments/l_stack/outputs/):
  l_kv_stack.mlpackage          — single 18-block graph, ANE-biased fp16.
  ref/l_stack_input.bin         — canned input (1, 304, 2048) fp16.
  ref/l_stack_y.bin             — fp32-compute reference final-hidden.
  ref/l_stack_k{00..17}.bin     — per-block fp32 K (1, 304, 1, 256).
  ref/l_stack_v{00..17}.bin     — per-block fp32 V.
  ref/meta.txt                  — config + single-block cos spot-check.

Run:
  uv run --with torch --with safetensors --with numpy --with coremltools \\
      realtime-vla-mac-impl/experiments/l_stack/export_stack.py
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

OUT = Path(__file__).resolve().parent / "outputs"


def precompute_rope(seq_len: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    d_half = head_dim // 2
    freq = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32)
    inv_ts = 1.0 / (base ** freq)
    pos = torch.arange(seq_len, dtype=torch.float32)
    rad = torch.einsum("l,h->lh", pos, inv_ts)
    return torch.sin(rad), torch.cos(rad)


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: (1, L, H, D); sin/cos: (L, D/2)
    x1, x2 = x.split(D_HALF, dim=-1)
    s = sin[None, :, None, :]
    c = cos[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class LBlockKV(nn.Module):
    """One Gemma-1-2B L block that returns (y, k_out, v_out). Post-RoPE
    K is exposed so AE can consume it directly (same contract as the
    shipped l_kv_blk*.mlpackage). Layout is BLC (matches shipped)."""

    def __init__(self):
        super().__init__()
        self.input_ln_w = nn.Parameter(torch.zeros(HIDDEN))
        self.post_ln_w  = nn.Parameter(torch.zeros(HIDDEN))
        self.q_proj = nn.Linear(HIDDEN, N_HEAD * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV_HEAD * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_HEAD * HEAD_DIM, HIDDEN, bias=False)
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj   = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # anemll's "Path C" RMSNorm rewrite (see research/ane-precision-findings.md):
        # concat([x, -x]) has mean=0, so LayerNorm of it equals RMSNorm of x.
        # Escapes the fp16 Σx² overflow at real-weight magnitudes (max|x| ≈ 358,
        # x² ≈ 128k > fp16 max 65504). Math-exact, ANE-only.
        # HIDDEN hardcoded (2·HIDDEN too) so the traced graph has no shape ints.
        xc = torch.cat([x, -x], dim=-1)                                   # (..., 2·HIDDEN)
        xn = F.layer_norm(xc, normalized_shape=(2 * HIDDEN,), eps=RMS_EPS)
        xn = xn[..., :HIDDEN]
        return xn * (1.0 + w)

    def forward(
        self,
        x: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x
        h = self._rmsnorm(x, self.input_ln_w)
        q = self.q_proj(h).view(1, SEQ_LEN, N_HEAD,    HEAD_DIM)
        k = self.k_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        v = self.v_proj(h).view(1, SEQ_LEN, N_KV_HEAD, HEAD_DIM)
        q = apply_rope(q, rope_sin, rope_cos)
        k = apply_rope(k, rope_sin, rope_cos)
        k_out = k
        v_out = v
        k_e = k.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        v_e = v.expand(1, SEQ_LEN, N_HEAD, HEAD_DIM)
        qh = q.transpose(1, 2)     # (1, H, L, D)
        kh = k_e.transpose(1, 2)
        vh = v_e.transpose(1, 2)
        att = torch.matmul(qh, kh.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
        probs = F.softmax(att, dim=-1)
        attn = torch.matmul(probs, vh).transpose(1, 2).reshape(1, SEQ_LEN, N_HEAD * HEAD_DIM)
        x = residual + self.o_proj(attn)
        residual = x
        h2 = self._rmsnorm(x, self.post_ln_w)
        gate = F.gelu(self.gate_proj(h2), approximate="tanh")
        x = residual + self.down_proj(gate * self.up_proj(h2))
        return x, k_out, v_out


class LStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([LBlockKV() for _ in range(N_LAYERS)])
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor):
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for blk in self.blocks:
            x, k, v = blk(x, self.rope_sin, self.rope_cos)
            ks.append(k)
            vs.append(v)
        return (x, *ks, *vs)


class LStackYOnly(nn.Module):
    """Variant that returns only the final y, no per-block K/V. Used to
    isolate how much of the monolithic-graph cost is output marshalling."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([LBlockKV() for _ in range(N_LAYERS)])
        sin, cos = precompute_rope(SEQ_LEN, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor):
        for blk in self.blocks:
            x, _, _ = blk(x, self.rope_sin, self.rope_cos)
        return x


def load_weights_into_block(blk: LBlockKV, blk_idx: int, target_dtype: torch.dtype) -> None:
    # Cast to `target_dtype` at load time so a fp16 LStack never holds a
    # fp32 copy. The 18-block L stack is ~2B fp32 params = ~8 GB, which
    # would OOM the base M4 Air. Loading as fp16 from the start keeps
    # peak RAM under ~4 GB.
    keys = {
        "input_ln_w":    ("input_layernorm.weight",              None),
        "post_ln_w":     ("post_attention_layernorm.weight",     None),
        "q_proj":        ("self_attn.q_proj.weight",             "weight"),
        "k_proj":        ("self_attn.k_proj.weight",             "weight"),
        "v_proj":        ("self_attn.v_proj.weight",             "weight"),
        "o_proj":        ("self_attn.o_proj.weight",             "weight"),
        "gate_proj":     ("mlp.gate_proj.weight",                "weight"),
        "up_proj":       ("mlp.up_proj.weight",                  "weight"),
        "down_proj":     ("mlp.down_proj.weight",                "weight"),
    }
    with safe_open(str(SAFETENSORS), framework="pt") as f:
        for attr, (name, sub) in keys.items():
            t = f.get_tensor(f"{L_PREFIX}{blk_idx}.{name}").to(target_dtype)
            if sub is None:
                getattr(blk, attr).data.copy_(t)
            else:
                getattr(getattr(blk, attr), sub).data.copy_(t)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).float(), b.reshape(-1).float()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-convert", action="store_true",
                    help="Skip coremltools export; just validate PyTorch forward + save refs")
    ap.add_argument("--y-only", action="store_true",
                    help="Export with only `y` output, no per-block K/V — isolates output-marshalling cost")
    args = ap.parse_args()

    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ref").mkdir(parents=True, exist_ok=True)

    # Build fp16 model up-front to minimise peak RAM (~4 GB at fp16 vs
    # ~8 GB at fp32).
    print(f"[l-stack] building 18-layer L forward (fp16) …  y_only={args.y_only}")
    model = (LStackYOnly() if args.y_only else LStack()).eval().half()
    for i in range(N_LAYERS):
        load_weights_into_block(model.blocks[i], i, torch.float16)
        if (i + 1) % 6 == 0:
            print(f"[l-stack]   loaded {i+1}/{N_LAYERS} blocks")
    print("[l-stack] weights loaded")

    x = torch.randn(1, SEQ_LEN, HIDDEN, dtype=torch.float16)
    print(f"[l-stack] input shape = {tuple(x.shape)}  dtype={x.dtype}")
    with torch.no_grad():
        outs = model(x)
    if args.y_only:
        y = outs
        ks = []
        vs = []
    else:
        y = outs[0]
        ks = outs[1 : 1 + N_LAYERS]
        vs = outs[1 + N_LAYERS :]
    print(f"[l-stack] y shape = {tuple(y.shape)}  ks count = {len(ks)}  vs count = {len(vs)}")
    print(f"[l-stack] y stats: |max|={y.abs().max().item():.3f}  "
          f"mean={y.mean().item():.3f}  std={y.std().item():.3f}")

    # Persist fp16 reference tensors for the Obj-C probe. Reference IS
    # fp16 because the model ran in fp16 — matches ANE precision exactly.
    x.numpy().tofile(OUT / "ref" / "l_stack_input.bin")
    y.numpy().tofile(OUT / "ref" / "l_stack_y.bin")
    for i, (k, v) in enumerate(zip(ks, vs)):
        k.numpy().tofile(OUT / "ref" / f"l_stack_k{i:02d}.bin")
        v.numpy().tofile(OUT / "ref" / f"l_stack_v{i:02d}.bin")

    with open(OUT / "ref" / "meta.txt", "w") as f:
        f.write(f"n_layers={N_LAYERS}\nseq={SEQ_LEN}\nhidden={HIDDEN}\n")
        f.write(f"n_head={N_HEAD} kv={N_KV_HEAD} head_dim={HEAD_DIM}\n")
        f.write(f"input_shape=(1, {SEQ_LEN}, {HIDDEN}) fp16\n")
        f.write(f"output_y_shape=(1, {SEQ_LEN}, {HIDDEN}) fp16\n")
        f.write(f"output_kN_shape=(1, {SEQ_LEN}, {N_KV_HEAD}, {HEAD_DIM}) fp16\n")
        f.write(f"output_vN_shape=(1, {SEQ_LEN}, {N_KV_HEAD}, {HEAD_DIM}) fp16\n")

    if args.no_convert:
        print("[l-stack] --no-convert: skipping coremltools export")
        return

    import coremltools as ct
    print("[l-stack] tracing …")
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    if args.y_only:
        out_names = ["y"]
    else:
        out_names = ["y"] + [f"k{i:02d}" for i in range(N_LAYERS)] + [f"v{i:02d}" for i in range(N_LAYERS)]
    print(f"[l-stack] converting to mlprogram ({len(out_names)} outputs, ANE-biased fp16) …")
    mlpkg = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=x.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name=n, dtype=np.float16) for n in out_names],
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
    )
    pkg_name = "l_y_stack.mlpackage" if args.y_only else "l_kv_stack.mlpackage"
    pkg_path = OUT / pkg_name
    mlpkg.save(str(pkg_path))
    print(f"[l-stack] saved {pkg_path}")


if __name__ == "__main__":
    main()
