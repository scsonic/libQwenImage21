#!/usr/bin/env python3
"""
ASFT (Android-Optimized Streaming Format for Tensors) — Qwen-Image-2.1 Converter
--------------------------------------------------------------------------------
Packs Qwen-Image-2.1 GGUF (Q4_K or Q8_0) + DMD2 2-step V1.5 LoRA into a single
4KB-page-aligned `.asft` layer-streaming container (model-specific header magic
"ASFTQI21") shared across ARM64 CPU (NEON FP16), OpenCL, Vulkan Compute, and
Qualcomm Hexagon NPU (QNN HTP).

Layout (Magic "ASFTQI21", version 1 = Q4 W4A16, version 2 = Q8 W8A16):
  [0 .. 4096)                4KB Fixed C Struct Header ("ASFTQI21")
  [global_offset .. )        Global FP16/FP32 weights (txt_in, img_in, timestep, AdaLN, proj_out)
  [layers_offset + i*stride) Layer i self-contained 4KB-aligned blob:
      - norm_q [128] fp32, norm_k [128] fp32
      - 6 pre-transposed GPU/CPU-coalesced SoA linears (to_q, to_k, to_v, to_out, gate_up, mlp_out):
          Q4 (v1): q_packed uint8[K/32, N, 16] (1x uint4) + scale_min fp16[K/32, N, 2]
          Q8 (v2): q_packed uint8[K/32, N, 32] (2x uint4 int8) + scale_min fp16[K/32, N, 2]
      - 4 rank-32 FP16 DMD2 LoRA branches (to_q, to_k, to_v, to_out)
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import gguf
from safetensors import safe_open

ASFT_QI21_MAGIC = b"ASFTQI21"
PAGE = 4096
ALIGN64 = 64
DIM = 4096
HEADS = 32
HEAD_DIM = 128
MLP = 12288
IN_CH = 64


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def load_bf16_gguf(tensor) -> np.ndarray:
    data = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    shape = [int(x) for x in reversed(tensor.shape.tolist())]
    return np.ascontiguousarray(data, dtype=np.float32).reshape(shape)


def q4k_to_gpu_soa(raw_bytes, oc: int, ic: int):
    nb = ic // 256
    b = np.ascontiguousarray(raw_bytes).reshape(oc, nb, 144)
    d = b[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    dmin = b[:, :, 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    s = b[:, :, 4:16].astype(np.uint16)
    qs = b[:, :, 16:144]

    sc = np.empty((oc, nb, 8), np.float32)
    mn = np.empty((oc, nb, 8), np.float32)
    for j in range(4):
        sc[..., j] = s[..., j] & 63
        mn[..., j] = s[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (s[..., j + 4] & 0xF) | ((s[..., j - 4] >> 6) << 4)
        mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)

    scale = (d[..., None] * sc).reshape(oc, ic // 32)
    minv = (dmin[..., None] * mn).reshape(oc, ic // 32)

    q = np.empty((oc, nb, 8, 32), np.uint8)
    for c in range(4):
        ql = qs[:, :, 32 * c:32 * c + 32]
        q[:, :, 2 * c] = ql & 0xF
        q[:, :, 2 * c + 1] = ql >> 4
    q = q.reshape(oc, ic // 32, 32)

    q_packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).transpose(1, 0, 2)
    q_packed = np.ascontiguousarray(q_packed, dtype=np.uint8)
    sm = np.ascontiguousarray(np.stack([scale.T, minv.T], axis=-1).astype(np.float16))
    return q_packed, sm


def q8_0_to_gpu_soa(tensor, oc: int, ic: int):
    kb = ic // 32
    if tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        b = np.ascontiguousarray(tensor.data).reshape(oc, kb, 34)
        d = b[:, :, 0:2].copy().view(np.float16)[..., 0]
        qs = b[:, :, 2:34]
        q_packed = np.ascontiguousarray(qs.transpose(1, 0, 2), dtype=np.uint8)
        sm = np.ascontiguousarray(np.stack([d.T, np.zeros_like(d.T)], axis=-1).astype(np.float16))
        return q_packed, sm
    w = load_bf16_gguf(tensor).reshape(oc, kb, 32)
    amax = np.max(np.abs(w), axis=-1)
    scale = (amax / 127.0).astype(np.float32)
    inv_s = np.where(scale > 0, 1.0 / scale, 0.0)
    q = np.clip(np.round(w * inv_s[..., None]), -127, 127).astype(np.int8).view(np.uint8)
    q_packed = np.ascontiguousarray(q.transpose(1, 0, 2), dtype=np.uint8)
    d = scale.astype(np.float16)
    sm = np.ascontiguousarray(np.stack([d.T, np.zeros_like(d.T)], axis=-1).astype(np.float16))
    return q_packed, sm


def load_lora(path: str):
    tensors = {}
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k).float().numpy()
    cfg = json.loads(meta.get("lora_adapter_metadata", "{}"))
    inferred_r = None
    for k, v in tensors.items():
        if k.endswith(".lora.down.weight") or k.endswith(".lora_A.weight"):
            inferred_r = int(v.shape[0])
            break
    r = int(cfg.get("transformer.r", inferred_r or 32))
    alpha = float(cfg.get("transformer.lora_alpha", r))
    scale = alpha / r if r else 1.0
    return tensors, r, scale


def get_lora_ab(lora_tensors, layer_idx: int, proj_name: str, scale: float):
    base = f"transformer.transformer_blocks.{layer_idx}.attn.{proj_name}"
    for a_suf, b_suf in ((".lora.down.weight", ".lora.up.weight"), (".lora_A.weight", ".lora_B.weight")):
        ka, kb = base + a_suf, base + b_suf
        if ka in lora_tensors and kb in lora_tensors:
            a = np.ascontiguousarray(lora_tensors[ka], dtype=np.float16)
            b = np.ascontiguousarray(lora_tensors[kb] * scale, dtype=np.float16)
            return a, b
    raise KeyError(f"Missing LoRA weights for {base}")


def convert(gguf_path: str, lora_path: str, out_path: str, quant: str = "q4", layers: int = 32):
    is_q8 = (quant == "q8")
    q_bpb = 32 if is_q8 else 16
    fmt_ver = 2 if is_q8 else 1

    t0 = time.time()
    reader = gguf.GGUFReader(gguf_path)
    gt = {t.name.removeprefix("model.diffusion_model."): t for t in reader.tensors}
    lora_t, rank, scale = load_lora(lora_path)
    print(f"[ASFT-QI21] Packing {layers} layers ({quant.upper()} v{fmt_ver}) -> {out_path} (LoRA r={rank})", flush=True)

    global_items = [
        ("txt_norm_w", (load_bf16_gguf(gt["txt_in.text_norm.weight"]) + 1.0).astype(np.float32)),
        ("txt_in_w1", load_bf16_gguf(gt["txt_in.in_layer.weight"]).astype(np.float16)),
        ("txt_in_w2", load_bf16_gguf(gt["txt_in.out_layer.weight"]).astype(np.float16)),
        ("img_in_w", load_bf16_gguf(gt["img_in.weight"]).astype(np.float16)),
        ("t_lin1_w", load_bf16_gguf(gt["time_text_embed.timestep_embedder.linear_1.weight"]).astype(np.float16)),
        ("t_lin2_w", load_bf16_gguf(gt["time_text_embed.timestep_embedder.linear_2.weight"]).astype(np.float16)),
        ("mod_w", load_bf16_gguf(gt["modulation.1.weight"]).astype(np.float16)),
        ("norm_out_w", load_bf16_gguf(gt["norm_out.linear.weight"]).astype(np.float16)),
        ("proj_out_w", load_bf16_gguf(gt["proj_out.weight"]).astype(np.float16)),
    ]
    global_offsets = []
    cur = 0
    for _, arr in global_items:
        cur = align_up(cur, ALIGN64)
        global_offsets.append(cur)
        cur += arr.nbytes
    global_bytes = align_up(cur, PAGE)

    layer_shapes = [
        ("norm_q", HEAD_DIM * 4),
        ("norm_k", HEAD_DIM * 4),
        ("to_q_q", (DIM // 32) * DIM * q_bpb),
        ("to_q_sm", (DIM // 32) * DIM * 4),
        ("to_k_q", (DIM // 32) * DIM * q_bpb),
        ("to_k_sm", (DIM // 32) * DIM * 4),
        ("to_v_q", (DIM // 32) * DIM * q_bpb),
        ("to_v_sm", (DIM // 32) * DIM * 4),
        ("to_out_q", (DIM // 32) * DIM * q_bpb),
        ("to_out_sm", (DIM // 32) * DIM * 4),
        ("gate_up_q", (DIM // 32) * (MLP * 2) * q_bpb),
        ("gate_up_sm", (DIM // 32) * (MLP * 2) * 4),
        ("mlp_out_q", (MLP // 32) * DIM * q_bpb),
        ("mlp_out_sm", (MLP // 32) * DIM * 4),
        ("to_q_la", rank * DIM * 2),
        ("to_q_lb", DIM * rank * 2),
        ("to_k_la", rank * DIM * 2),
        ("to_k_lb", DIM * rank * 2),
        ("to_v_la", rank * DIM * 2),
        ("to_v_lb", DIM * rank * 2),
        ("to_out_la", rank * DIM * 2),
        ("to_out_lb", DIM * rank * 2),
    ]
    layer_offsets = []
    lcur = 0
    for _, nbytes in layer_shapes:
        lcur = align_up(lcur, ALIGN64)
        layer_offsets.append(lcur)
        lcur += nbytes
    layer_stride = align_up(lcur, PAGE)

    global_offset = PAGE
    layers_offset = global_offset + global_bytes

    hdr = struct.pack(
        "<8s8I4Q9Q22Q",
        ASFT_QI21_MAGIC,
        fmt_ver, layers, DIM, HEADS, HEAD_DIM, MLP, IN_CH, rank,
        global_offset, global_bytes, layers_offset, layer_stride,
        *global_offsets,
        *layer_offsets,
    )
    hdr = hdr + b"\x00" * (PAGE - len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        gbuf = bytearray(global_bytes)
        for off, (_, arr) in zip(global_offsets, global_items):
            b = arr.tobytes()
            gbuf[off:off + len(b)] = b
        f.write(gbuf)
        del gbuf

        lbuf = bytearray(layer_stride)
        q_specs = [
            ("attn.to_q.weight", DIM, DIM, 2),
            ("attn.to_k.weight", DIM, DIM, 4),
            ("attn.to_v.weight", DIM, DIM, 6),
            ("attn.to_out.0.weight", DIM, DIM, 8),
            ("img_mlp.gate_up.weight", MLP * 2, DIM, 10),
            ("img_mlp.out.weight", DIM, MLP, 12),
        ]
        lora_specs = [("to_q", 14), ("to_k", 16), ("to_v", 18), ("to_out.0", 20)]
        for i in range(layers):
            nq = load_bf16_gguf(gt[f"transformer_blocks.{i}.attn.norm_q.weight"]).astype(np.float32)
            nk = load_bf16_gguf(gt[f"transformer_blocks.{i}.attn.norm_k.weight"]).astype(np.float32)
            lbuf[layer_offsets[0]:layer_offsets[0] + nq.nbytes] = nq.tobytes()
            lbuf[layer_offsets[1]:layer_offsets[1] + nk.nbytes] = nk.tobytes()
            def pack_q_tensor(t, oc, ic):
                if is_q8:
                    return q8_0_to_gpu_soa(t, oc, ic)
                if t.tensor_type == gguf.GGMLQuantizationType.Q4_K:
                    return q4k_to_gpu_soa(t.data, oc, ic)
                w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(oc, ic // 32, 32)
                wmin = np.min(w, axis=-1)
                wmax = np.max(w, axis=-1)
                sc = np.maximum((wmax - wmin) / 15.0, 1e-8)
                mn = -wmin
                q = np.clip(np.round((w + mn[..., None]) / sc[..., None]), 0, 15).astype(np.uint8)
                packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
                qp = np.ascontiguousarray(packed.transpose(1, 0, 2), dtype=np.uint8)
                sm = np.ascontiguousarray(np.stack([sc.T, mn.T], axis=-1).astype(np.float16))
                return qp, sm

            for suffix, oc, ic, idx in q_specs:
                key = f"transformer_blocks.{i}.{suffix}"
                if suffix == "img_mlp.gate_up.weight" and key not in gt:
                    # Diffusers-style split MLP: gate_layer [MLP, DIM] + proj [MLP, DIM] -> fused [2*MLP, DIM]
                    t_gate = gt[f"transformer_blocks.{i}.img_mlp.gate_layer.weight"]
                    t_proj = gt[f"transformer_blocks.{i}.img_mlp.proj.weight"]
                    qpg, smg = pack_q_tensor(t_gate, MLP, ic)
                    qpp, smp = pack_q_tensor(t_proj, MLP, ic)
                    qp = np.ascontiguousarray(np.concatenate([qpg, qpp], axis=1))
                    sm = np.ascontiguousarray(np.concatenate([smg, smp], axis=1))
                else:
                    qp, sm = pack_q_tensor(gt[key], oc, ic)
                lbuf[layer_offsets[idx]:layer_offsets[idx] + qp.nbytes] = qp.tobytes()
                lbuf[layer_offsets[idx + 1]:layer_offsets[idx + 1] + sm.nbytes] = sm.tobytes()
            for proj, idx in lora_specs:
                la, lb = get_lora_ab(lora_t, i, proj, scale)
                lbuf[layer_offsets[idx]:layer_offsets[idx] + la.nbytes] = la.tobytes()
                lbuf[layer_offsets[idx + 1]:layer_offsets[idx + 1] + lb.nbytes] = lb.tobytes()
            f.write(lbuf)
            if (i + 1) % 8 == 0 or i == layers - 1:
                print(f"  packed layer {i+1}/{layers}", flush=True)

    print(f"[ASFT-QI21] Done! {out_path} ({os.path.getsize(out_path)/1073741824:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen-Image-2.1 GGUF (Q4_K / Q8_0) + DMD2 LoRA to .asft")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", "--output", dest="out", required=True)
    ap.add_argument("--quant", choices=["q4", "q8"], default="q4")
    ap.add_argument("--layers", type=int, default=32)
    args = ap.parse_args()
    convert(args.gguf, args.lora, args.out, args.quant, args.layers)


if __name__ == "__main__":
    main()
