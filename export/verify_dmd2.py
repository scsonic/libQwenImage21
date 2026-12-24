"""Verify Qwen-Image-2.1 DMD2 2-step V1.5 LoRA with Q4_K base weights in PyTorch.

Runs the full 32-layer 2-step flow-matching schedule (sigmas=[1.0, 0.5, 0.0], true_cfg_scale=1.0),
decodes with Tiny VAE (TAEQI2.1) to PNG, and saves golden tensors for C++/OpenCL verification.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from safetensors import safe_open
import safetensors.torch as stt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen_image21_mnn as Q
from export_mnn import GGUFWeights
from export_vae_tiny import f16_decoder, convert_diffusers_sd_to_taesd


class DMD2LoRAWeights:
    """Weight provider for linoyts/Qwen-Image-2.1-DMD2-2steps (.lora.down.weight / .lora.up.weight)."""

    def __init__(self, path):
        self.t = {}
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                self.t[k] = f.get_tensor(k).float()
        cfg = json.loads(meta.get("lora_adapter_metadata", "{}"))
        r = cfg.get("transformer.r", 32)
        alpha = cfg.get("transformer.lora_alpha", 32)
        self.scale = alpha / r if r and alpha else 1.0
        self.targets = set()
        for k in self.t:
            if k.endswith(".lora.down.weight"):
                name = k[len("transformer."):-len(".lora.down.weight")]
                self.targets.add(name)
            elif k.endswith(".lora_A.weight"):
                name = k[len("transformer."):-len(".lora_A.weight")]
                self.targets.add(name)
        print(f"DMD2 LoRA {os.path.basename(path)}: {len(self.targets)} targets, r={r}, alpha={alpha}, scale={self.scale}",
              flush=True)

    def has(self, name):
        return name in self.targets

    def _key(self, base, which):
        if which == "lora_A":
            for suf in (".lora.down.weight", ".lora_A.weight"):
                k = f"transformer.{base}{suf}"
                if k in self.t:
                    return k
        else:
            for suf in (".lora.up.weight", ".lora_B.weight"):
                k = f"transformer.{base}{suf}"
                if k in self.t:
                    return k
        raise KeyError(f"Missing LoRA key for {base} {which}")

    def rank(self, name):
        return self.t[self._key(name, "lora_A")].shape[0]

    def __call__(self, name):
        base, which = name.rsplit(".", 1)
        w = self.t[self._key(base, which)]
        return w * self.scale if which == "lora_B" else w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=os.path.join(HERE, "../models/gguf/qwen_image_2.1-Q4_K.gguf"))
    ap.add_argument("--lora", default=os.path.join(HERE, "../models/dmd2_2step/pytorch_lora_weights_v1_5.safetensors"))
    ap.add_argument("--tae", default=os.path.join(HERE, "../models/taeqi2_1/taeqi2_1.safetensors"))
    ap.add_argument("--golden", default=os.path.join(HERE, "../outputs/golden"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.golden, exist_ok=True)
    text_path = os.path.join(args.golden, "text_hidden.f32")
    text_np = np.fromfile(text_path, dtype=np.float32).reshape(1, -1, 4096)
    L = text_np.shape[1]
    H = W = args.size // 16
    N = H * W
    print(f"L={L}, H={H}, W={W}, N={N}, layers={args.layers}, device={args.device}", flush=True)

    # Deterministic Gaussian noise (same Box-Muller / torch RNG)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn((1, N, 64), generator=gen, dtype=torch.float32)
    noise.numpy().tofile(os.path.join(args.golden, "noise.f32"))

    cos, sin = Q.rope_tables(L, H, W)
    sigmas = [1.0, 0.5, 0.0]

    W_ = GGUFWeights(args.gguf)
    lora = DMD2LoRAWeights(args.lora)

    dev = torch.device(args.device)
    dtype = torch.float16 if dev.type == "mps" else torch.float32

    t0 = time.time()
    with torch.no_grad():
        txt_in = Q.TxtIn(W_, W_.param).eval()
        img_in = Q.ImgIn(W_).eval()
        dit = Q.DiT(W_, W_.param, layers=args.layers, lora=lora).eval()

        # Run layer-by-layer on target device to keep peak RAM low!
        text_t = torch.from_numpy(text_np).to(dev, dtype)
        # Move small modules directly
        txt_h = Q.rms_norm(text_t, (W_.param("txt_in.text_norm.weight") + 1.0).to(dev, dtype))
        txt_h = torch.nn.functional.linear(txt_h, W_("txt_in.in_layer").to(dev, dtype))
        txt_h = torch.nn.functional.gelu(txt_h, approximate="tanh")
        txt_h = torch.nn.functional.linear(txt_h, W_("txt_in.out_layer").to(dev, dtype))
        txt_h.float().cpu().numpy().tofile(os.path.join(args.golden, "txt_h.f32"))
        print(f"txt_in done ({time.time()-t0:.1f}s), shape={tuple(txt_h.shape)}", flush=True)

        # Helper to run DiT layer-by-layer (streaming on MPS/CPU)
        def run_dit(hidden_in, timestep_val, rope_cos, rope_sin, mask, past_kv_list, save_block0_prefix=None):
            t_in = torch.tensor([timestep_val], device=dev, dtype=torch.float32)
            half = 128
            freqs = torch.exp(-np.log(10000.0) * torch.arange(half, device=dev, dtype=torch.float32) / half)
            ang = (1000.0 * t_in).reshape(1, 1) * freqs.reshape(1, -1)
            emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(1, 1, 256).to(dtype)
            temb = torch.nn.functional.linear(emb, W_("time_text_embed.timestep_embedder.linear_1").to(dev, dtype))
            temb = torch.nn.functional.silu(temb)
            temb = torch.nn.functional.linear(temb, W_("time_text_embed.timestep_embedder.linear_2").to(dev, dtype))
            mod = torch.nn.functional.linear(torch.nn.functional.silu(temb), W_("modulation.1").to(dev, dtype))
            scale1, gate1, scale2, gate2 = torch.split(mod, 4096, dim=-1)

            rc = rope_cos.to(dev, dtype)
            rs = rope_sin.to(dev, dtype)
            mk = mask.to(dev, dtype)

            def lin_lora(x, name):
                w = W_(name).to(dev, dtype)
                y = torch.nn.functional.linear(x, w)
                if lora.has(name):
                    wa = lora(f"{name}.lora_A").to(dev, dtype)
                    wb = lora(f"{name}.lora_B").to(dev, dtype)
                    y = y + torch.nn.functional.linear(torch.nn.functional.linear(x, wa), wb)
                return y

            h = hidden_in
            presents = []
            for i in range(args.layers):
                p = f"transformer_blocks.{i}"
                x = Q.layer_norm(h.float()).to(dtype) * (1 + scale1)
                q = lin_lora(x, f"{p}.attn.to_q").reshape(1, -1, 32, 128)
                k = lin_lora(x, f"{p}.attn.to_k").reshape(1, -1, 32, 128)
                v = lin_lora(x, f"{p}.attn.to_v").reshape(1, -1, 32, 128)
                nq = W_.param(f"{p}.attn.norm_q.weight").to(dev, dtype)
                nk = W_.param(f"{p}.attn.norm_k.weight").to(dev, dtype)
                q = Q.apply_rope(Q.rms_norm(q, nq), rc, rs)
                k = Q.apply_rope(Q.rms_norm(k, nk), rc, rs)
                presents.append(torch.stack([k[0], v[0]], dim=0).float().cpu())

                pk = past_kv_list[i][0:1].to(dev, dtype)
                pv = past_kv_list[i][1:2].to(dev, dtype)
                k_all = torch.cat([pk, k], dim=1).permute(0, 2, 3, 1)
                v_all = torch.cat([pv, v], dim=1).permute(0, 2, 1, 3)
                qh = q.permute(0, 2, 1, 3)
                scores = torch.matmul(qh.float(), k_all.float()) * (1.0 / np.sqrt(128.0)) + mk.float()
                attn = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v_all)
                attn = attn.permute(0, 2, 1, 3).reshape(1, -1, 4096)
                h = h + torch.tanh(gate1.float()).to(dtype) * lin_lora(attn, f"{p}.attn.to_out.0")

                x = Q.layer_norm(h.float()).to(dtype) * (1 + scale2)
                g = torch.nn.functional.linear(x, W_(f"{p}.img_mlp.gate_layer").to(dev, dtype))
                pr = torch.nn.functional.linear(x, W_(f"{p}.img_mlp.proj").to(dev, dtype))
                m = torch.nn.functional.silu(g.float()).to(dtype) * pr
                h = h + torch.tanh(gate2.float()).to(dtype) * torch.nn.functional.linear(m, W_(f"{p}.img_mlp.out").to(dev, dtype))
                if i == 0 and save_block0_prefix:
                    h.float().cpu().numpy().tofile(os.path.join(args.golden, f"{save_block0_prefix}_blk0.f32"))

            scale_out = torch.nn.functional.linear(torch.nn.functional.silu(temb), W_("norm_out.linear").to(dev, dtype))
            out = torch.nn.functional.linear(Q.layer_norm(h.float()).to(dtype) * (1 + scale_out),
                                             W_("proj_out").to(dev, dtype))
            return out.float().cpu(), presents

        # 1. Prefix pass
        t1 = time.time()
        dummy_kv = [torch.zeros(2, 1, 32, 128) for _ in range(args.layers)]
        _, prefix_kv = run_dit(txt_h, 0.0, cos[:L], sin[:L], Q.prefix_mask(L), dummy_kv, save_block0_prefix="prefix")
        print(f"Prefix pass done in {time.time()-t1:.1f}s", flush=True)
        for i in range(min(2, args.layers)):
            prefix_kv[i].numpy().tofile(os.path.join(args.golden, f"prefix_kv_{i}.f32"))

        # 2. 2-step denoising
        lat = noise.clone()
        img_w = W_("img_in").to(dev, dtype)
        step_mask = torch.zeros(1, 1, N, L + N)
        for step_idx in range(2):
            ts = time.time()
            sigma = sigmas[step_idx]
            img_h = torch.nn.functional.linear(lat.to(dev, dtype), img_w)
            v, _ = run_dit(img_h, sigma, cos[L:], sin[L:], step_mask, prefix_kv,
                           save_block0_prefix=f"step{step_idx}")
            v.numpy().tofile(os.path.join(args.golden, f"step{step_idx}_v.f32"))
            dt = sigmas[step_idx + 1] - sigma
            lat = lat + dt * v
            print(f"Step {step_idx+1}/2 (sigma={sigma}) done in {time.time()-ts:.1f}s, v_rms={v.pow(2).mean().sqrt():.4f}",
                  flush=True)

        lat.numpy().tofile(os.path.join(args.golden, "latents.f32"))

        # 3. Decode with Tiny VAE
        if args.layers == 32 and os.path.exists(args.tae):
            dec = f16_decoder().eval()
            sd = convert_diffusers_sd_to_taesd(stt.load_file(args.tae))
            dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
            dec.load_state_dict(dec_sd)
            lat_nchw = lat.reshape(1, H, W, 64).permute(0, 3, 1, 2).float()
            img = dec(lat_nchw).clamp(0, 1)[0]  # [4, 512, 512]
            arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            out_png = os.path.join(args.golden, f"ref_dmd2_2step_{args.size}.png")
            Image.fromarray(arr).save(out_png)
            print(f"Saved {out_png} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
