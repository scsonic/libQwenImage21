#!/usr/bin/env python3
"""Generate diverse prompts and fit Ridge regression projector: Qwen3-VL-4B (2560) -> Qwen3-VL-8B (4096)."""
import argparse
import os
import struct
import numpy as np

PROMPTS = [
    # Portraits & people (wholesome)
    "a friendly high school girl wearing a navy sailor school uniform standing by a sunlit classroom window, soft natural light, photorealistic",
    "portrait of a smiling elderly craftsman carving wood in a warm workshop, shallow depth of field, 85mm lens",
    "a young chef decorating a strawberry shortcake in a cozy bakery, warm golden lighting, crisp details",
    "a cheerful boy riding a bicycle along a tree-lined riverside path in spring, cherry blossoms falling",
    "a classical violinist playing on a wooden stage under a soft spotlight, realistic photography",
    "a hiker wearing a red jacket standing on a misty mountain ridge at sunrise, wide angle landscape",
    "two friends drinking iced coffee at a sunny outdoor cafe in Paris, candid street photography",
    "a young woman in a pastel yellow summer dress holding a bouquet of sunflowers in a green park",
    "a librarian organizing vintage books on tall wooden shelves, dust motes in sunbeams",
    "a portrait of a smiling astronaut in a white spacesuit inside a bright modern laboratory",
    # Animals & nature
    "a fluffy orange tabby cat sleeping on a stack of books near a rainy window, cozy atmosphere",
    "a golden retriever puppy running across a green meadow with dandelions, sunny afternoon",
    "a red fox sitting calmly in a snowy pine forest during golden hour, wildlife photography",
    "a colorful kingfisher perched on a mossy branch above a crystal clear stream, macro detail",
    "a giant panda eating fresh green bamboo shoots in a misty mountain valley",
    "a sea turtle gliding gracefully over a vibrant coral reef in clear turquoise ocean water",
    "a majestic snowy owl in flight over a winter tundra, crisp feather detail",
    "a close-up macro photograph of a monarch butterfly resting on a purple lavender flower",
    "a herd of deer drinking from a calm mirror-like alpine lake at dawn",
    "a tiny green tree frog sitting on a wet tropical leaf after rain",
    # Landscapes & architecture
    "a peaceful Japanese wooden temple surrounded by red autumn maple leaves, soft morning mist",
    "a futuristic eco-friendly city skyline with lush vertical gardens and glass bridges at sunset",
    "a dramatic coastal lighthouse standing on rocky cliffs against crashing ocean waves at twilight",
    "a winding cobblestone street in a medieval Italian hill town bathed in warm afternoon sunlight",
    "the northern lights glowing bright green and violet over a snow-covered cabin in Iceland",
    "a serene lavender field stretching to the horizon in Provence under a pastel pink sunrise sky",
    "a traditional wooden sailboat anchored in a quiet Mediterranean cove with turquoise water",
    "a grand glass botanical conservatory filled with exotic palms and orchids, sunlit interior",
    "a cozy wooden cabin with glowing warm windows nestled in a snowy mountain forest at night",
    "an ancient stone bridge arching over a clear mountain river surrounded by emerald hills",
    # Objects, food, still life
    "a steaming ceramic cup of matcha latte with delicate leaf foam art on a rustic oak table",
    "a freshly baked artisan sourdough loaf sliced on a wooden cutting board with butter and herbs",
    "a vintage brass mechanical pocket watch resting on an antique nautical map, studio lighting",
    "a shiny red apple with fresh water droplets on a clean white marble countertop",
    "a minimalist Scandinavian desk setup with a laptop, ceramic mug, and small succulent plant",
    "a colorful bowl of Japanese ramen with soft-boiled egg, nori, and green onions, food photography",
    "a crystal glass vase holding white tulips on a sunlit linen tablecloth, soft shadows",
    "a classic leather-bound notebook and fountain pen beside a warm desk lamp at dusk",
    "a hand-painted ceramic teapot and two matching cups on a bamboo tea tray",
    "a basket of fresh strawberries, blueberries, and peaches on a picnic blanket in the grass",
    # Art styles & illustration
    "a whimsical watercolor painting of a floating island with waterfalls and tiny cottages in the clouds",
    "clean anime illustration of a high school girl with a ponytail looking at the starry night sky from a rooftop",
    "an oil painting of a vibrant flower market in impressionist style, rich brushstrokes and warm colors",
    "a detailed isometric 3D render of a cozy miniature bookstore with glowing warm windows",
    "a vintage travel poster of Mount Fuji with cherry blossoms and a bullet train, bold flat colors",
    "a pastel colored pencil sketch of a sleepy corgi curled up on a knitted blanket",
    "cyberpunk neon rainy street in Tokyo at night with reflections on wet asphalt, cinematic lighting",
    "a charming Studio Ghibli inspired countryside train station surrounded by wildflowers in summer",
    "a clean minimalist vector illustration of a mountain sunrise with geometric shapes and warm gradients",
    "a detailed ink and wash painting of misty Chinese mountains and a small wooden fishing boat",
    # Image editing style instructions
    "change her hair to a neat high ponytail and keep her face and uniform unchanged",
    "replace the background with a sunny beach at golden hour while keeping the subject identical",
    "change the jacket color from navy blue to warm beige linen and add a small woven handbag",
    "turn the daytime street scene into a cozy evening with warm glowing streetlamps",
    "add soft falling cherry blossom petals in the air and warm spring sunlight",
    "change her pose to waving cheerfully with one hand while smiling at the camera",
    "convert the photograph into a delicate watercolor illustration with soft paper texture",
    "remove the crowd in the background and make the park path quiet and peaceful",
    "add a pair of thin round glasses and a cozy knit scarf while preserving identity",
    "shift the lighting to dramatic sunset rim light from the left side",
    # Chinese & bilingual prompts
    "一位穿著白色連衣裙的年輕女孩站在海邊木棧道上，夕陽餘暉灑在海面上，電影感寫實攝影",
    "清晨的台北街頭，剛下過雨的柏油路倒映著溫暖的早餐店燈光，寫實紀實攝影",
    "一隻可愛的柴犬戴著紅色領巾坐在櫻花樹下微笑，自然柔光，淺景深",
    "傳統中式茶室，木窗透進溫暖陽光，桌上擺放著青瓷茶壺與熱氣騰騰的烏龍茶",
    "水墨畫風格的壯麗山水，雲霧繚繞的奇峰與一條靜靜流淌的碧綠江水",
    "二次元動漫風格，陽光明媚的夏日午後，高中女生在圖書館窗邊安靜看書",
    "高解析度美食攝影，一碗熱騰騰的台灣牛肉麵，蔥花與青江菜點綴，木質餐桌",
    "未來感十足的綠色科技都市，空中花園與高速磁浮列車，晴朗藍天白雲",
    "精緻的陶瓷咖啡杯裝著拉花拿鐵，旁邊放著剛出爐的可頌麵包，溫馨咖啡廳",
    "把女孩的頭髮改成俐落的短髮，換上白色針織毛衣，保持原本的臉部特徵與表情",
    # Technical & compositional variety
    "overhead flat lay photograph of art supplies, watercolors, brushes, and a sketchbook on a white table",
    "low angle dramatic shot of a classic red steam locomotive crossing a stone viaduct in the highlands",
    "macro shot of glistening morning dew drops on a spider web catching golden sunrise light",
    "silhouette of a lone sailboat on a calm orange ocean horizon at sunset, minimal composition",
    "bright airy modern living room with floor-to-ceiling windows, oak floors, and indoor olive tree",
    "close-up of colorful hot air balloons rising over rocky Cappadocia valleys at sunrise",
    "symmetrical architectural photograph of a white spiral staircase with soft skylight illumination",
    "a wooden bookshelf shaped like a tree filled with colorful novels in a sunny children's library",
    "a crystal clear mountain waterfall cascading into a mossy emerald pool in a lush rainforest",
    "a rustic farmer's market stall overflowing with fresh tomatoes, peppers, lemons, and herbs",
    # More diverse prompts for generalization
    "a cheerful baker dusting flour over fresh croissants in a sunlit French patisserie",
    "a peaceful Zen rock garden with carefully raked white gravel and a small moss-covered lantern",
    "a vintage turquoise convertible car parked along a scenic Pacific coastal highway at sunset",
    "a colorful stained glass window casting rainbow light patterns across a quiet stone cathedral floor",
    "a cozy reading nook by a bay window with plush cushions, a knitted throw, and rain outside",
    "a flock of white origami cranes suspended from the ceiling in a bright minimalist gallery",
    "a hand-crafted wooden violin resting on sheet music next to a warm candle",
    "a bright sunflower field under dramatic cumulus clouds on a breezy summer afternoon",
    "a serene snowy bamboo forest in Kyoto with a narrow stone pathway disappearing into the mist",
    "a modern electric tram gliding down a sunlit European boulevard lined with autumn trees",
    "a playful red panda climbing a mossy cedar branch in a misty mountain sanctuary",
    "a golden sunrise illuminating terraced rice fields filled with reflective water in Yunnan",
    "a sleek white sailboat slicing through deep blue ocean waves under crisp white sails",
    "a quaint coastal village with whitewashed houses and blue domes overlooking the Aegean Sea",
    "a vibrant coral pink hibiscus flower blooming in a sunlit tropical greenhouse",
    "a cozy autumn picnic with warm apple cider, plaid blanket, and fallen golden leaves",
    "a detailed miniature diorama of a snowy alpine train station inside a glass snow globe",
    "a dramatic wide shot of the Milky Way arching over red sandstone arches in the desert",
    "a cheerful ceramic mug shaped like a smiling cat filled with hot cocoa and marshmallows",
    "a sunlit conservatory table with freshly cut peonies in a vintage glass pitcher",
]

def load_dump(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(), dtype=np.float32).reshape(n, d)
    return arr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-prompts", help="Write prompt list to text file and exit")
    ap.add_argument("--x4b", help="4B hidden dump .bin")
    ap.add_argument("--y8b", help="8B hidden dump .bin")
    ap.add_argument("--out", help="Output proj_4b_to_8b.bin")
    ap.add_argument("--alpha", type=float, default=100.0, help="Ridge regularization strength")
    args = ap.parse_args()

    if args.write_prompts:
        with open(args.write_prompts, "w", encoding="utf-8") as f:
            for p in PROMPTS:
                f.write(p + "\n")
        print(f"Wrote {len(PROMPTS)} prompts to {args.write_prompts}")
        return

    X = load_dump(args.x4b)
    Y = load_dump(args.y8b)
    assert X.shape[0] == Y.shape[0], f"Token count mismatch: {X.shape} vs {Y.shape}"
    N, D_in = X.shape
    D_out = Y.shape[1]
    print(f"Loaded paired hidden states: X={X.shape}, Y={Y.shape}")

    # 90% train, 10% held-out validation
    split = int(N * 0.9)
    X_tr, Y_tr = X[:split].astype(np.float64), Y[:split].astype(np.float64)
    X_va, Y_va = X[split:].astype(np.float64), Y[split:].astype(np.float64)

    # Center inputs/outputs for bias
    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Yc = Y_tr - y_mean

    # Try multiple Ridge alphas and pick best held-out validation cosine
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    best_cos = -1.0
    best_W, best_b, best_a = None, None, None
    for alpha in [1.0, 10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]:
        A = XtX + alpha * np.eye(D_in, dtype=np.float64)
        W = np.linalg.solve(A, XtY)  # [D_in, D_out]
        b = (y_mean - x_mean @ W)[0]  # [D_out]
        pred = X_va @ W + b
        dots = np.sum(pred * Y_va, axis=1)
        norms = np.linalg.norm(pred, axis=1) * np.linalg.norm(Y_va, axis=1) + 1e-8
        cos = float(np.mean(dots / norms))
        rel_err = float(np.linalg.norm(pred - Y_va) / (np.linalg.norm(Y_va) + 1e-8))
        print(f"  alpha={alpha:8.1f}  val_cos={cos:.6f}  val_rel_err={rel_err:.4f}")
        if cos > best_cos:
            best_cos, best_W, best_b, best_a = cos, W, b, alpha

    print(f"Best alpha={best_a}: val_cos={best_cos:.6f}")

    # Refit on 100% of data using best_a
    x_mean = X.astype(np.float64).mean(axis=0, keepdims=True)
    y_mean = Y.astype(np.float64).mean(axis=0, keepdims=True)
    Xc = X.astype(np.float64) - x_mean
    Yc = Y.astype(np.float64) - y_mean
    W_full = np.linalg.solve(Xc.T @ Xc + best_a * np.eye(D_in), Xc.T @ Yc)  # [D_in, D_out]
    b_full = (y_mean - x_mean @ W_full)[0]  # [D_out]

    # Store W transposed as [D_out, D_in] FP16 + b [D_out] FP32
    W_fp16 = np.ascontiguousarray(W_full.T.astype(np.float16))
    b_fp32 = np.ascontiguousarray(b_full.astype(np.float32))

    # Verify FP16 quantized cosine on val set
    pred16 = X_va.astype(np.float32) @ W_fp16.astype(np.float32).T + b_fp32
    dots = np.sum(pred16 * Y_va.astype(np.float32), axis=1)
    norms = np.linalg.norm(pred16, axis=1) * np.linalg.norm(Y_va.astype(np.float32), axis=1) + 1e-8
    print(f"Final FP16 projector val_cos={float(np.mean(dots / norms)):.6f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<4sIII", b"Q4B8", D_in, D_out, 0))
        f.write(W_fp16.tobytes())
        f.write(b_fp32.tobytes())
    print(f"Wrote {args.out} ({os.path.getsize(args.out) / 1048576:.2f} MiB)")

if __name__ == "__main__":
    main()
