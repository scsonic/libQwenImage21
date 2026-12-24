"""Pack Qwen-Image-2.1 Q4_K GGUF + DMD2 2-step LoRA into a 4KB-aligned layer-streaming .qi21 file.

Layout (Version 1, magic "QI21CL01"):
  [0 .. 4096)                Header (4096 bytes)
  [global_offset .. )        Global FP16/FP32 weights (txt_in, img_in, timestep embed, modulation, norm_out, proj_out)
  [layers_offset + i*stride) Layer i blob (4KB-aligned, self-contained for 2-slot Ring streaming):
      - norm_q [128] fp32, norm_k [128] fp32
      - 6 Q4 linears (to_q, to_k, to_v, to_out, gate_up, mlp_out):
          each stored as GPU-coalesced SoA:
            q_packed  : uint8 [K/32, N, 16]   (32 x 4-bit unsigned ints in [0..15], low nibble first)
            scale_min : fp16  [K/32, N, 2]    (scale, minv) where w = scale * q - minv
      - 4 LoRA pairs (to_q, to_k, to_v, to_out):
          lora_A : fp16 [R, K]
          lora_B : fp16 [N, R]  (alpha/r baked in)
"""
import argparse
import json
import os
import struct
import sys
import time
import numpy as np
import gguf
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q4k

PAGE = 4096
ALIGN64 = 64
DIM = 4096
HEADS = 32
HEAD_DIM = 128
MLP = 12288
IN_CH = 64


def align_up(x, a):
    return (x + a - 1) // a * a


def q4k_to_gpu_soa(raw_bytes, oc, ic):
    """Lossless Q4_K -> GPU-coalesced SoA:
       q_packed: uint8 [ic//32, oc, 16]
       scale_min: float16 [ic//32, oc, 2]  where w = scale * q - minv
    """
    nb = ic // 256
    b = np.ascontiguousarray(raw_bytes).reshape(oc, nb, 144)
    d = b[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32)       # [oc, nb]
    dmin = b[:, :, 2:4].copy().view(np.float16)[..., 0].astype(np.float32)    # [oc, nb]
    s = b[:, :, 4:16].astype(np.uint16)                                       # [oc, nb, 12]
    qs = b[:, :, 16:144]                                                      # [oc, nb, 128]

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

    # Extract 8 sub-blocks of 32 4-bit weights -> [oc, nb, 8, 32]
    q = np.empty((oc, nb, 8, 32), np.uint8)
    for c in range(4):
        ql = qs[:, :, 32 * c:32 * c + 32]
        q[:, :, 2 * c] = ql & 0xF
        q[:, :, 2 * c + 1] = ql >> 4
    q = q.reshape(oc, ic // 32, 32)  # [oc, kb, 32]

    # Pack pairs (even = low nibble, odd = high nibble) -> [oc, kb, 16] -> transpose to [kb, oc, 16]
    q_packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).transpose(1, 0, 2)
    q_packed = np.ascontiguousarray(q_packed, dtype=np.uint8)

    # Pack scale_min -> [kb, oc, 2] fp16
    sm = np.stack([scale.T, minv.T], axis=-1).astype(np.float16)
    sm = np.ascontiguousarray(sm)
    return q_packed, sm


def q8_0_to_gpu_soa(tensor, oc, ic):
    """Lossless Q8_0 (or fallback dequant->Q8_0) -> GPU-coalesced SoA:
       q_packed  : uint8 [ic//32, oc, 32]  (int8 bit pattern, 2x uint4 per block)
       scale_min : float16 [ic//32, oc, 2] (.x = scale, .y = 0)
    """
    kb = ic // 32
    if tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        b = np.ascontiguousarray(tensor.data).reshape(oc, kb, 34)
        d = b[:, :, 0:2].copy().view(np.float16)[..., 0]            # [oc, kb]
        qs = b[:, :, 2:34]                                          # [oc, kb, 32] uint8 (int8 bits)
        q_packed = np.ascontiguousarray(qs.transpose(1, 0, 2), dtype=np.uint8)
        sm = np.stack([d.T, np.zeros_like(d.T)], axis=-1).astype(np.float16)
        return q_packed, np.ascontiguousarray(sm)
    # Fallback: dequantize and symmetric Q8_0 quantize per 32-block
    w = load_bf16_gguf(tensor).reshape(oc, kb, 32)
    amax = np.max(np.abs(w), axis=-1)                               # [oc, kb]
    scale = (amax / 127.0).astype(np.float32)
    inv_s = np.where(scale > 0, 1.0 / scale, 0.0)
    q = np.clip(np.round(w * inv_s[..., None]), -127, 127).astype(np.int8).view(np.uint8)
    q_packed = np.ascontiguousarray(q.transpose(1, 0, 2), dtype=np.uint8)
    d = scale.astype(np.float16)
    sm = np.stack([d.T, np.zeros_like(d.T)], axis=-1).astype(np.float16)
    return q_packed, np.ascontiguousarray(sm)


def load_bf16_gguf(tensor):
    data = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    shape = [int(x) for x in reversed(tensor.shape.tolist())]
    return np.ascontiguousarray(data, dtype=np.float32).reshape(shape)


def load_lora(path):
    tensors = {}
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k).float().numpy()
    cfg = json.loads(meta.get("lora_adapter_metadata", "{}"))
    r = int(cfg.get("transformer.r", 32))
    alpha = float(cfg.get("transformer.lora_alpha", 32))
    scale = alpha / r if r else 1.0
    return tensors, r, scale


def get_lora_ab(lora_tensors, layer_idx, proj_name, scale):
    base = f"transformer.transformer_blocks.{layer_idx}.attn.{proj_name}"
    for a_suf, b_suf in ((".lora.down.weight", ".lora.up.weight"), (".lora_A.weight", ".lora_B.weight")):
        ka, kb = base + a_suf, base + b_suf
        if ka in lora_tensors and kb in lora_tensors:
            a = np.ascontiguousarray(lora_tensors[ka], dtype=np.float16)
            b = np.ascontiguousarray(lora_tensors[kb] * scale, dtype=np.float16)
            return a, b
    raise KeyError(f"Missing LoRA weights for {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=os.path.join(HERE, "../models/gguf/qwen_image_2.1-Q4_K.gguf"))
    ap.add_argument("--lora", default=os.path.join(HERE, "../models/dmd2_2step/pytorch_lora_weights_v1_5.safetensors"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--quant", choices=["q4", "q8"], default="q4")
    args = ap.parse_args()

    is_q8 = (args.quant == "q8")
    q_bpb = 32 if is_q8 else 16
    fmt_ver = 2 if is_q8 else 1

    t0 = time.time()
    reader = gguf.GGUFReader(args.gguf)
    gt = {t.name.removeprefix("model.diffusion_model."): t for t in reader.tensors}
    lora_t, rank, scale = load_lora(args.lora)
    print(f"Packing {args.layers} layers ({args.quant.upper()} v{fmt_ver}) -> {args.out} (LoRA rank={rank}, scale={scale})", flush=True)

    # 1. Build global blob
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

    # 2. Compute fixed per-layer layout offsets (identical for every layer 0..31)
    # Order inside each layer blob:
    #   0: norm_q [128] fp32
    #   1: norm_k [128] fp32
    #   2..13: (q, sm) x 6 linears: to_q, to_k, to_v, to_out, gate_up, mlp_out
    #   14..21: (lora_A, lora_B) x 4 attn linears: to_q, to_k, to_v, to_out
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
    print(f"global_bytes={global_bytes/1048576:.2f} MiB, layer_stride={layer_stride/1048576:.2f} MiB, "
          f"total={(layers_offset + args.layers * layer_stride)/1048576:.1f} MiB", flush=True)

    # 3. Build 4096-byte header
    # Format:
    #   8s magic ("QI21CL01")
    #   8I: version, num_layers, dim, heads, head_dim, mlp_dim, in_ch, lora_rank
    #   4Q: global_offset, global_bytes, layers_offset, layer_stride
    #   9Q: global_offsets[0..8]
    #   22Q: layer_offsets[0..21]
    hdr = struct.pack(
        "<8s8I4Q9Q22Q",
        b"QI21CL01",
        fmt_ver, args.layers, DIM, HEADS, HEAD_DIM, MLP, IN_CH, rank,
        global_offset, global_bytes, layers_offset, layer_stride,
        *global_offsets,
        *layer_offsets,
    )
    assert len(hdr) <= PAGE
    hdr = hdr + b"\x00" * (PAGE - len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(hdr)

        # Write global blob
        gbuf = bytearray(global_bytes)
        for off, (_, arr) in zip(global_offsets, global_items):
            b = arr.tobytes()
            gbuf[off:off + len(b)] = b
        f.write(gbuf)
        del gbuf

        # Stream-pack layers one by one (low host RAM!)
        lbuf = bytearray(layer_stride)
        q4_specs = [
            ("attn.to_q.weight", DIM, DIM, 2),
            ("attn.to_k.weight", DIM, DIM, 4),
            ("attn.to_v.weight", DIM, DIM, 6),
            ("attn.to_out.0.weight", DIM, DIM, 8),
            ("img_mlp.gate_up.weight", MLP * 2, DIM, 10),
            ("img_mlp.out.weight", DIM, MLP, 12),
        ]
        lora_specs = [
            ("to_q", 14),
            ("to_k", 16),
            ("to_v", 18),
            ("to_out.0", 20),
        ]
        for i in range(args.layers):
            tl = time.time()
            # Clear padding
            nq = load_bf16_gguf(gt[f"transformer_blocks.{i}.attn.norm_q.weight"]).astype(np.float32)
            nk = load_bf16_gguf(gt[f"transformer_blocks.{i}.attn.norm_k.weight"]).astype(np.float32)
            lbuf[layer_offsets[0]:layer_offsets[0] + nq.nbytes] = nq.tobytes()
            lbuf[layer_offsets[1]:layer_offsets[1] + nk.nbytes] = nk.tobytes()

            for suffix, oc, ic, idx in q4_specs:
                t = gt[f"transformer_blocks.{i}.{suffix}"]
                if is_q8:
                    qp, sm = q8_0_to_gpu_soa(t, oc, ic)
                else:
                    qp, sm = q4k_to_gpu_soa(t.data, oc, ic)
                lbuf[layer_offsets[idx]:layer_offsets[idx] + qp.nbytes] = qp.tobytes()
                lbuf[layer_offsets[idx + 1]:layer_offsets[idx + 1] + sm.nbytes] = sm.tobytes()

            for proj, idx in lora_specs:
                la, lb = get_lora_ab(lora_t, i, proj, scale)
                lbuf[layer_offsets[idx]:layer_offsets[idx] + la.nbytes] = la.tobytes()
                lbuf[layer_offsets[idx + 1]:layer_offsets[idx + 1] + lb.nbytes] = lb.tobytes()

            f.write(lbuf)
            if (i + 1) % 8 == 0 or i == args.layers - 1:
                print(f"  packed layer {i+1}/{args.layers} ({time.time()-tl:.2f}s)", flush=True)

    print(f"Done! Wrote {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
