"""Export Gemma-300M Action Expert weights + PyTorch reference tensors.

Generates the inputs a standalone C direct-BNNS AE runner needs:

  weights/
    block_NN_{pre_rms,q,k,v,o,post_rms,gate,up,down}.bin    (fp16, layer-major dim first)
    final_rms.bin                                           (fp16)
    embed_state.{w,b}.bin  embed_action_in.{w,b}.bin
    embed_time_in.{w,b}.bin  embed_time_out.{w,b}.bin
    action_out.{w,b}.bin                                    (fp16)
    prefix_k_NN.bin  prefix_v_NN.bin   for NN = 00..17      (fp16, shape (1,304,1,256))
    suffix_embs.bin                                         (fp16, shape (1,51,1024))
    suffix_positions.bin                                    (int32, shape (1,51))
    suffix_mask.bin                                         (bool, shape (1,51,51))
    ae_ref_single_block.bin                                 (fp32, shape (1,51,1024))  — block-0 forward output, t=1
    ae_ref_action.bin                                       (fp32, shape (1,50,32))    — full AE final action output
    manifest.json

Layout convention for matmul weights:
  stored row-major as (out_features, in_features), fp16 — matches nn.Linear.weight
  BNNSMatMul expects A (M, K) @ B (K, N); our projections do x (M, K) @ W^T
  so we'll transpose on the C side (or pre-transpose here — see below).

Run:  cd vla-impl-pytorch-pi0 && uv run python ../realtime-vla-mac-impl/experiments/ae_direct/scripts/export_ae.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from vla_impl_pytorch_pi0._pi0.modeling_pi0 import PI0FlowMatching
from vla_impl_pytorch_pi0._pi0.paligemma_with_expert import PaliGemmaWithExpertConfig
from vla_impl_pytorch_pi0._pi0.utils import make_att_2d_masks, apply_rope

# Config (matches build_pi0_pytorch.Cfg).
class Cfg:
    attention_implementation = "eager"
    freeze_vision_encoder = True
    train_expert_only = True
    train_state_proj = False
    use_cache = True
    n_action_steps = 50
    num_steps = 10
    proj_width = 1024
    max_state_dim = 32
    max_action_dim = 32


REPO = Path(__file__).resolve().parents[3]  # realtime-vla-mac-impl/
OUT = Path(__file__).resolve().parent.parent / "weights"
REF = REPO / "reference"


def save_fp16(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().to(torch.float16).numpy()
    arr.tofile(path)


def save_fp32(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().to(torch.float32).numpy()
    arr.tofile(path)


def save_i32(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().to(torch.int32).numpy()
    arr.tofile(path)


def save_u8(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().cpu().to(torch.uint8).numpy()
    arr.tofile(path)


def load_real_weights(model: PI0FlowMatching) -> None:
    """Load real pi0_base weights — mirrors build_pi0_pytorch.load_real_weights."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    ckpt_dir = snapshot_download("lerobot/pi0_base")
    weight_files = sorted(Path(ckpt_dir).glob("*.safetensors"))
    state_dict = {}
    for wf in weight_files:
        state_dict.update(load_file(str(wf)))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # A few keys are optional (lm_head ties, norm weights), log for awareness.
    if missing:
        print(f"[export] missing keys ({len(missing)}): {missing[:4]}...")
    if unexpected:
        print(f"[export] unexpected keys ({len(unexpected)}): {unexpected[:4]}...")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Cfg()

    print("[export] instantiating PI0FlowMatching")
    model = PI0FlowMatching(cfg).eval()
    load_real_weights(model)
    model.eval()

    # Load pi0_batch.npz — canonical inputs.
    batch = np.load(REF / "pi0_batch.npz")
    images = torch.from_numpy(batch["images"])
    img_masks = torch.from_numpy(batch["img_masks"])
    lang_tokens = torch.from_numpy(batch["lang_tokens"])
    lang_masks = torch.from_numpy(batch["lang_masks"])
    state = torch.from_numpy(batch["state"])
    noise = torch.from_numpy(batch["noise"])

    # --- AE per-layer weights ----------------------------------------------------
    expert = model.paligemma_with_expert.gemma_expert.model
    print(f"[export] gemma_expert layers: {len(expert.layers)}")
    for i, layer in enumerate(expert.layers):
        # RMSNorm weights: Gemma adds 1 internally -> use .weight as-is; the
        # kernel is x * (weight + 1) / rms(x) per HF Gemma source. We dump
        # .weight (no +1) and add 1 in C to keep the data path obvious.
        save_fp16(OUT / f"block_{i:02d}_pre_rms.bin", layer.input_layernorm.weight)
        save_fp16(OUT / f"block_{i:02d}_post_rms.bin", layer.post_attention_layernorm.weight)
        # Projections — store as (out, in) fp16.
        save_fp16(OUT / f"block_{i:02d}_q.bin", layer.self_attn.q_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_k.bin", layer.self_attn.k_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_v.bin", layer.self_attn.v_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_o.bin", layer.self_attn.o_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_gate.bin", layer.mlp.gate_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_up.bin", layer.mlp.up_proj.weight)
        save_fp16(OUT / f"block_{i:02d}_down.bin", layer.mlp.down_proj.weight)
    save_fp16(OUT / "final_rms.bin", expert.norm.weight)

    # Suffix-embed MLP + action-out projection — stored with (w, optional b).
    sd = model.state_dict()
    for k in ["state_proj", "action_in_proj", "action_time_mlp_in", "action_time_mlp_out", "action_out_proj"]:
        w = sd[f"{k}.weight"]
        save_fp16(OUT / f"{k}.w.bin", w)
        if f"{k}.bias" in sd:
            save_fp16(OUT / f"{k}.b.bin", sd[f"{k}.bias"])

    print("[export] weight dump complete")

    # --- prefix K/V per layer (from PaliGemma LLM) -------------------------------
    print("[export] running L prefix forward to produce prefix_K / prefix_V per layer")
    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_kv = model.paligemma_with_expert.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
    for i in range(18):
        save_fp16(OUT / f"prefix_k_{i:02d}.bin", past_kv[i]["key_states"])
        save_fp16(OUT / f"prefix_v_{i:02d}.bin", past_kv[i]["value_states"])
    prefix_k0 = past_kv[0]["key_states"]
    print(f"[export] prefix K/V shape: {tuple(prefix_k0.shape)}  dtype={prefix_k0.dtype}")

    # --- suffix embeddings at t=1 (first Euler step) -----------------------------
    print("[export] computing suffix_embs @ t=1 and reference block-0 forward")
    with torch.no_grad():
        time = torch.tensor(1.0, dtype=state.dtype)
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(
            state, noise, time.expand(state.shape[0])
        )
        save_fp16(OUT / "suffix_embs.bin", suffix_embs)
        # Positions and mask.
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        suffix_positions = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        save_i32(OUT / "suffix_positions.bin", suffix_positions)
        suffix_mask_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)  # (1,51,51) bool
        save_u8(OUT / "suffix_mask.bin", suffix_mask_2d.to(torch.uint8))
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(state.shape[0], suffix_pad_masks.shape[1], prefix_pad_masks.shape[1])
        save_u8(OUT / "prefix_pad_2d.bin", prefix_pad_2d.to(torch.uint8))

        # --- Block-0 reference forward (fp32) --------------------------------
        # Replicate the layer-0 forward we expect the C runner to reproduce.
        layer0 = expert.layers[0]
        x = suffix_embs.float()
        # pre RMSNorm: x * (w+1) / sqrt(mean(x**2) + eps)
        def rms_norm(x, w, eps=1e-6):
            d = x.to(torch.float32)
            var = d.pow(2).mean(dim=-1, keepdim=True)
            return (d * torch.rsqrt(var + eps) * (w.to(torch.float32) + 1.0)).to(x.dtype)
        hidden = rms_norm(x, layer0.input_layernorm.weight)
        q = layer0.self_attn.q_proj(hidden).view(1, 51, 8, 256)
        k = layer0.self_attn.k_proj(hidden).view(1, 51, 1, 256)
        v = layer0.self_attn.v_proj(hidden).view(1, 51, 1, 256)
        q = apply_rope(q, suffix_positions)
        k = apply_rope(k, suffix_positions)
        k_full = torch.cat([past_kv[0]["key_states"].float(), k], dim=1)    # (1, 355, 1, 256)
        v_full = torch.cat([past_kv[0]["value_states"].float(), v], dim=1)  # (1, 355, 1, 256)
        # Broadcast to 8 heads.
        k_rep = k_full.repeat_interleave(8, dim=2)
        v_rep = v_full.repeat_interleave(8, dim=2)
        att_weights = torch.einsum("blhd,bkhd->bhlk", q, k_rep) / (256 ** 0.5)
        full_mask_2d = torch.cat([prefix_pad_2d, suffix_mask_2d], dim=2)  # (1,51,355)
        big_neg = -2.3819763e38
        att_weights = torch.where(full_mask_2d[:, None, :, :], att_weights, big_neg)
        probs = torch.softmax(att_weights, dim=-1)
        att_out = torch.einsum("bhlk,bkhd->blhd", probs, v_rep).reshape(1, 51, 2048)
        out = layer0.self_attn.o_proj(att_out)
        out = out + x
        x_saved = out.clone()
        out = rms_norm(out, layer0.post_attention_layernorm.weight)
        gate = layer0.mlp.gate_proj(out)
        up = layer0.mlp.up_proj(out)
        mlp_out = torch.nn.functional.gelu(gate, approximate="tanh") * up
        out = layer0.mlp.down_proj(mlp_out)
        out = out + x_saved
        save_fp32(OUT / "ae_ref_single_block.bin", out)
        print(f"[export] ae_ref_single_block shape: {tuple(out.shape)}  mean={out.mean().item():.6f} std={out.std().item():.6f}")

    # Manifest ---------------------------------------------------------------------
    manifest = {
        "hidden_size": 1024,
        "head_dim": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "num_hidden_layers": 18,
        "intermediate_size": 4096,
        "prefix_seq_len": int(prefix_embs.shape[1]),
        "suffix_seq_len": int(suffix_embs.shape[1]),
        "rms_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_max_wavelength": 10000.0,
        "rope_dtype": "float32",
        "num_euler_steps": cfg.num_steps,
        "n_action_steps": cfg.n_action_steps,
        "max_state_dim": cfg.max_state_dim,
        "max_action_dim": cfg.max_action_dim,
        "weights_dtype": "float16",
        "dumped": sorted(p.name for p in OUT.glob("*.bin")),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[export] manifest.json written")


if __name__ == "__main__":
    main()
