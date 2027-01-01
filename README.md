# libQwenImage21 — Qwen-Image-2.1 on Android

Run [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) **text-to-image and image editing fully on-device**
on Android, with [MNN](https://github.com/alibaba/MNN) and the OpenCL GPU backend.

**[中文說明 ↓](#中文說明)**

Android library (`qwenimage21`, AAR), demo app, adb CLI, and model conversion scripts.
Converted models: **[evankuo/ASFT](https://huggingface.co/evankuo/ASFT)** (`.asft` streaming DiT Q4/Q8) & **[evankuo/Qwen-Image-2.1-MNN](https://huggingface.co/evankuo/Qwen-Image-2.1-MNN)** (Text Encoder & Tiny VAE).
Prebuilt APK/AAR: **[Releases](https://github.com/scsonic/libQwenImage21/releases)**.

> **Native OpenCL / Vulkan / NPU / CPU Layer-by-Layer Streaming + [DMD2 2-step V1.5](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps) & [LightX2V Lightning 4-step](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning) + [LiteCa](https://github.com/samynhn/LiteCa) (ICLR 2027)** ([`qwen-image-2.1-dmd2-2step-q4.asft`](https://huggingface.co/evankuo/ASFT) / [`qwen-image-2.1-lightning-4step-q4.asft`](https://huggingface.co/evankuo/ASFT)).
> - **LiteCa Feature Caching (UI Checkbox):** Built-in low-RAM AdaLN gate-transported caching + Test-Time Correction (TTC) — skips Step 2/4 on the 4-step Lightning model (**~25% faster**) and caches tail-block residuals (layers 26–31) on 2-step DMD2 (**~10% faster**) with minimal RAM overhead.
> Inspired by [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela), the DiT runs on a standalone bare-metal C++17 + OpenCL engine with **2-slot double-buffered layer streaming** (`pread` + `posix_fadvise(POSIX_FADV_DONTNEED)`), custom Adreno `mad()` 4×4 W4A16 GEMM, rank-32 FP16 LoRA `:branch`, and tiled **FlashAttention-2**.
> - **DiT Peak RAM drops from ~5.5 GB → ~745 MiB** (7.4× lower, flat across all 32 layers) — scales cleanly from **256×256** all the way to **native 1080p Full HD (`1920×1088`, 8,160 tokens)** on-device with **zero OOM**!
> - **Speed (Snapdragon 8 Gen 2 / Adreno 740):** **41.5 s** (256²) · **45.0 s** (320² App) · **105.4 s** (512²) · **121.1 s** (640×480) · **~96 s** (384² Edit) · **457 s** (720p) · **531 s** (1024²) · **25.6 min** (native 1080p).

### On-Device DMD2 2-step Showcase (Snapdragon 8 Gen 2, OpenCL Layer Streaming)

**10 Smartphone-Ratio On-Device Demos (`512×512` to `544×1152` 9:19 & `576×1024` 9:16, 2 Steps, 0 OOM):**

<p><img src="docs/demo_mobile_10_showcase.jpg" width="98%"/></p>

*All 10 renders generated fully on-device on QCS8550 (Adreno 740 OpenCL + Qwen3-VL-8B + `.asft` Q4): #1 Taipei Rainy Alley (`576×1024`, 255 s) · #2 Kyoto Portrait (`576×1024`, 252 s) · #3 I2I Autumn Coat Edit (`576×1024`, 470 s) · #4 Cyberpunk `"QWEN 2.1"` (`544×1152` 9:19, 270 s) · #5 Tonkotsu Ramen (`576×1024`, 251 s) · #6 Dolomites Alpine Lake (`576×1024`, 250 s) · #7 Shiba Inu Café (`608×928` 2:3, 238 s) · #8 Anime Mecha (`640×864` 3:4, 232 s) · #9 Titanium Watch Macro (`512×896`, 186 s) · #10 Matcha Latte & Cake (`512×512`, 107 s).*

**Native High-Resolution 16:9 & 1 MP Renders (2 steps, 0 OOM on phone):**

<p>
<img src="docs/dmd2_1920x1088_harbor.png" width="49%"/>
<img src="docs/dmd2_1280x736_valley.png" width="49%"/>
</p>

*Left: Native **1080p Full HD (`1920×1088`, 8,160 tokens)** coastal harbor sunset (1534.5 s, Tiny VAE 1.46 s). Right: Native **720p HD (`1280×736`, 3,680 tokens)** misty pine valley at sunrise (457.0 s).*

**Common Aspect Ratios & Demo App (256² · 320² App · 640×480 4:3 · 800×448 · 960×544 · 1024×1024):**

<p>
<img src="docs/dmd2_640x480_bookstore.png" width="26%"/>
<img src="docs/dmd2_800x448_shinkansen.png" width="35%"/>
<img src="docs/dmd2_960x544_nightmarket.png" width="35%"/>
</p>

<p>
<img src="docs/dmd2_t2i_256_cafe.png" width="19%"/>
<img src="docs/dmd2_t2i_512_apple.png" width="23%"/>
<img src="docs/dmd2_t2i_1024_temple.png" width="28%"/>
<img src="docs/dmd2_demo_app.png" width="16%"/>
</p>

*Top row: 640×480 (4:3, 121.1 s) · 800×448 (16:9, 142.6 s) · 960×544 (16:9 qHD, 214.7 s). Bottom row: 256×256 café (41.5 s) · 512×512 apple (DiT 87.0 s, cos 0.9995 vs PyTorch) · 1024×1024 autumn temple (531.1 s) · Demo App screenshot (320×320 in **45.0 s** end-to-end).*

**Image Editing (Base 512×512 T2I → 384×384 Edits in ~96 s each, 2 steps):**

<p>
<img src="docs/dmd2_t2i_512_student.png" width="23%"/>
<img src="docs/dmd2_edit_hair_ponytail.png" width="23%"/>
<img src="docs/dmd2_edit_outfit_sweater.png" width="23%"/>
<img src="docs/dmd2_edit_pose_reading.png" width="23%"/>
</p>

*Left: Base 512×512 T2I portrait (105.4 s). Right three (each ~96 s at 384×384): hairstyle edit (high ponytail) · outfit edit (cream knit sweater & plaid scarf) · pose edit (sitting on a bench reading a book).*

### 2×2 Model Matrix Comparison (DiT Q4 / Q8 × Text Encoder 4B / 8B)

All 8 renders below were generated on-device on **QCS8550 (Snapdragon 8 Gen 2 / Adreno 740)** using the native OpenCL Layer-by-Layer Streaming engine (2 steps, `seed=42`), comparing **4-bit Q4** (`qwen-image-2.1-dmd2-2step-q4.asft`, 4.4 GB) vs **8-bit Q8** (`qwen-image-2.1-dmd2-2step-q8.asft`, 7.6 GB) and **Qwen3-VL-4B + 4B→8B Ridge Adapter** (`proj_4b_to_8b.bin`, 20 MB) vs native **Qwen3-VL-8B**:

**1. Text-to-Image 2×2 (`512×512`, 2 steps):**

<p><img src="docs/matrix_t2i_2x2.jpg" width="96%"/></p>

| DiT \ Text Encoder | **Qwen3-VL-4B (+ 4B→8B Adapter)** | **Qwen3-VL-8B (Native)** |
|---|---|---|
| **DiT 4-bit (Q4)** | **102.2 s** (TE 11.6 s + DiT 89.5 s) · **Peak 3.51 GB** | **111.6 s** (TE 22.5 s + DiT 88.1 s) · **Peak 5.34 GB** |
| **DiT 8-bit (Q8)** | **219.1 s** (TE 14.0 s + DiT 203.6 s) · **Peak 3.50 GB** | **250.3 s** (TE 31.5 s + DiT 217.1 s) · **Peak 4.49 GB** |

**2. Image-to-Image Edit 2×2 (`384×384`, 2 steps — *"high ponytail + warm beige knit sweater"*):**

<p><img src="docs/matrix_i2i_2x2.jpg" width="96%"/></p>

| DiT \ Text Encoder | **Qwen3-VL-4B (+ 4B→8B Adapter)** | **Qwen3-VL-8B (Native)** |
|---|---|---|
| **DiT 4-bit (Q4)** | **89.9 s** (VL 16.0 s + DiT 72.5 s) · **Peak 3.51 GB** | **141.2 s** (VL 26.4 s + DiT 113.3 s) · **Peak 5.34 GB** |
| **DiT 8-bit (Q8)** | **202.2 s** (VL 19.3 s + DiT 181.0 s) · **Peak 3.51 GB** | **197.2 s** (VL 32.1 s + DiT 163.5 s) · **Peak 5.09 GB** |

> **Takeaways:** **Q4 + 4B** is the lightest & fastest combo (**3.51 GB Peak RAM** — fits comfortably on 8 GB phones, ~90–102 s). **Q4 + 8B** gives the strongest multi-attribute I2I edit instruction following while staying fast. **Q8** preserves slightly smoother micro-detail/lighting at ~1.8–2× DiT compute cost.

### Redesigned 4-Tab Demo App UI (All English · OpenCL & Vulkan)

<p>
<img src="docs/screenshots/tab1_models_settings_bench.png" width="23%"/>
<img src="docs/app_tab2_t2i.png" width="23%"/>
<img src="docs/app_tab3_i2i.png" width="23%"/>
<img src="docs/app_tab4_queue.png" width="23%"/>
</p>

*Left to right: **Models & Settings** (OpenCL / Vulkan backend toggle, live on-device GEMM Micro-Benchmark, categorized Text Encoder 8B/4B + DiT Q4/Q8 + Shared Tiny VAE downloads, DMD2 HF & GitHub links) · **Text → Image** (presets 256²–1080p + Custom ×32, semi-transparent blocker when models missing) · **Image → Image** (multi-select up to 5 reference images) · **Queue** (persistent job history, Pause/Resume All, elapsed time, one-tap Retry/Re-run with randomized seed).*

### On-Device Benchmarks (QCS8550 / Snapdragon 8 Gen 2 / Adreno 740)

| Mode & Resolution | Aspect | Tokens (`N`) | Text Encoder | Prefix (32L) | DiT (2 steps, 32L) | Tiny VAE | **Total** |
|---|---|---:|---:|---:|---:|---:|---:|
| T2I **256×256** | 1:1 | 256 | 15.9 s | 5.1 s | 2 × 9.8 s = 19.6 s | 0.41 s | **41.5 s** |
| T2I **320×320** (App) | 1:1 | 400 | 8.8 s | 5.0 s | 2 × 15.1 s = 30.3 s | 0.27 s | **45.0 s** |
| T2I **512×512** | 1:1 | 1,024 | 17.0 s | 5.1 s | 2 × 41.2 s = 82.4 s | 0.38 s | **105.4 s** |
| T2I **640×480** | 4:3 | 1,200 | 15.9 s | 5.0 s | 2 × 49.4 s = 98.8 s | 0.72 s | **121.1 s** |
| T2I **480×640** | 3:4 | 1,200 | 17.2 s | 5.1 s | 2 × 49.5 s = 99.1 s | 0.55 s | **122.5 s** |
| T2I **800×448** | 16:9 | 1,400 | 17.0 s | 5.0 s | 2 × 59.8 s = 119.6 s | 0.43 s | **142.6 s** |
| T2I **960×544** (qHD) | 16:9 | 2,040 | 15.9 s | 5.1 s | 2 × 96.3 s = 192.6 s | 0.52 s | **214.7 s** |
| T2I **1280×736** (720p) | 16:9 | 3,680 | 16.8 s | 5.1 s | 2 × 216.9 s = 433.7 s | 0.87 s | **457.0 s** |
| T2I **1024×1024** (1 MP) | 1:1 | 4,096 | 15.9 s | 5.0 s | 2 × 254.4 s = 508.8 s | 0.90 s | **531.1 s** |
| T2I **1920×1088** (1080p) | 16:9 | 8,160 | 17.3 s | 5.1 s | 2 × 755.0 s = 1510.1 s | 1.46 s | **1534.5 s** |
| Edit **384×384** (1 ref) | 1:1 | 576 (P≈615) | 22.7 s (+VL) | 23.5 s | 2 × 24.3 s = 48.6 s | 0.61 s | **96.0 s** |

*(DiT Peak RAM at 512²: **~745 MiB** via 2-slot layer streaming, vs ~5.5 GB in the previous MNN 6-step Turbo / 20-step base builds.)*

### Cross-Device & 8 GB RAM Support (Google Pixel 7 · Tensor G2 / Mali-G710 · Auto Vulkan)

The engine automatically detects **Qualcomm vs non-Qualcomm** SoCs (`Auto` backend mode):
- **Qualcomm Snapdragon / QCS**: Uses **OpenCL W4A16** (670 GFLOPS on Adreno 740) or optional **Qualcomm NPU W4A16** (`QNN Hexagon HTP` via QAIRT `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK`).
- **Non-Qualcomm (Google Pixel / MediaTek Dimensity / Exynos)**: Automatically disables Qualcomm NPU and selects the tuned **Vulkan Compute W4A16** backend (shared-memory `4×1` tile, `(32, 2)` workgroup) + **ARM64 NEON FP16 CPU** fallback.

**Google Pixel 7 (8 GB RAM, Tensor G2 / Mali-G710, Android 17) Real Measurements:**

| Benchmark / Mode | Backend | Result | Peak RAM |
|---|---|---|---:|
| GEMM W4A16 (`256×4096×4096`) | **Vulkan Compute** (tuned shared-mem `4×1`) | **39.3 ms · 218.8 GFLOPS** (`cos=0.99999`, **5.6× faster** than unoptimized Vulkan) | — |
| GEMM **W4A8** (`1024×4096×4096`, Q4) | **Vulkan 1.3 `OpSDot` (`dp4a`)** (default · per-32 INT8) | **104.6 ms · 328.6 GFLOPS** (`cos=0.99997` vs W4A16, **1.46×–1.49× faster**) | — |
| GEMM **W8A8** (`1024×4096×4096`, Q8) | **Vulkan 1.3 `OpSDot` (`dp4a`)** (default · per-32 INT8) | **126.0 ms · 272.7 GFLOPS** (`cos=0.99999` vs W8A16, **16.57× faster** than W8A16!) | — |
| GEMM W4A16 (`256×4096×4096`) | **CPU** (ARM64 NEON FP16, 8 threads) | **117–140 ms · 61–73 GFLOPS** (`cos=1.00000`, **2.8× faster** than scalar) | — |
| GEMM W4A16 (`256×4096×4096`) | **OpenCL** (`Mali-G710`) | **145–155 ms · 55–59 GFLOPS** | — |
| **End-to-End T2I `320×320` (App, 2 steps)** | **Auto → Vulkan + Qwen3-VL-4B (`proj_4b_to_8b.bin`)** | **74.7 s** (TE 11.0 s + Prefix 5.5 s + Step1 27.9 s + Step2 29.8 s + VAE 0.4 s) | **3.56 GiB (0 OOM!)** |
| **End-to-End I2I Edit `1280×736` (W4A16)** | **Auto → Vulkan W4A16 + Qwen3-VL-4B** | **21.6 – 23.0 min / image** (2 × ~575 s DiT + 1.0 s VAE) | **3.72 GiB Peak (0 OOM!)** |
| **End-to-End I2I Edit `1280×736` (W4A8)** | **Auto → Vulkan 1.3 W4A8 `OpSDot` + Qwen3-VL-4B** | **14.5 – 16.6 min / image** (**1.37×–1.49× faster**, PSNR **26.5–34.3 dB**, Cos **0.996–0.9995**) | **3.66 GiB Peak (0 OOM!)** |

<p>
<img src="docs/screenshots/pixel7/tab1_models.png" width="19%"/>
<img src="docs/screenshots/pixel7/tab2_t2i.png" width="19%"/>
<img src="docs/screenshots/pixel7/tab3_i2i.png" width="19%"/>
<img src="docs/screenshots/pixel7/tab4_history.png" width="19%"/>
<img src="docs/screenshots/pixel7/tab4_preview.png" width="19%"/>
</p>

**Google Pixel 7 (8 GB RAM) On-Device `1280×736` (720p HD) Image Editing Showcase (4 Consecutive Edits, 2 Steps, 0 OOM):**

<p><img src="docs/pixel7_720p_edit_showcase.jpg" width="96%"/></p>

**Vulkan W4A16 vs Vulkan 1.3 W4A8 (`OpSDot`) Quality & Speed A/B Comparison (`1280×736`, Same Seed):**

<p><img src="docs/pixel7_w4a16_vs_w4a8.jpg" width="96%"/></p>

**Also in this repo:** a distilled [Tiny VAE](docs/TINY_VAE.md) (default — ~200x faster decode, near-identical
output), [multi-reference editing](docs/MULTI_REF.md) (up to 2 images), and a [Download tab](#quick-start-demo-app)
with per-file size/status so you only fetch what you use.

## Status

| | |
|---|---|
| Modes | text-to-image, image editing (1–2 reference images) |
| Resolution | any size, sides a multiple of 32, 128×128 up; 7 ratios × 6 pixel-budget tiers in the app ([Sizes](#sizes)) |
| Tested device | Snapdragon 8 Gen 2 (Adreno 740), 16 GB RAM, Android 13 |
| Speed | int4+Turbo ~220 s end to end at ~512² (6 steps); base int4 ~450 s (20 steps) |
| Model download | ~9.9 GB default (text encoder+vision 5.4 GB, DiT 4.5 GB, tiny VAE 30 MB); Turbo DiT +5.2 GB |
| Requirements | arm64 Android 8.0+, OpenCL GPU, **12 GB+ RAM recommended**, ~11 GB free storage |
| 2-bit DiT | **Not recommended** — see the callout above and [docs/TWOBIT.md](docs/TWOBIT.md) |

Full per-step timings (text-to-image, image editing, Turbo, multiple reference images): [docs/MORE.md](docs/MORE.md#timings).

## Quick start (demo app)

1. Install: grab the APK from [Releases](https://github.com/scsonic/libQwenImage21/releases), or build it:
   ```bash
   git clone https://github.com/scsonic/libQwenImage21.git && cd libQwenImage21
   ./gradlew :demo:installDebug
   ```
2. Open the **Download** tab, check **Standard** + **Turbo** (recommended) or any other combination, tap
   **Download models from Hugging Face** (resumable, checksum-verified) — or from a computer:
   ```bash
   hf download evankuo/Qwen-Image-2.1-MNN --local-dir models/qwen_image21 --exclude "dit_2bit*"
   scripts/push_models.sh models/qwen_image21
   ```
3. On **Text → Image** or **Image Edit**, enter a prompt (or reuse one from **History**), pick a size or an
   input image, and tap **Generate** / **Edit image**. Any option whose model file isn't downloaded yet is
   grayed out with a note on what to fetch.

If a stage doesn't fit in memory the app shows a retryable *out of memory* dialog; if Android kills the app
anyway, the next launch reports which stage and settings ran out.

## Using the library

```groovy
// settings.gradle
include ':qwenimage21'
project(':qwenimage21').projectDir = new File('/path/to/libQwenImage21/qwenimage21')
// app/build.gradle
android { defaultConfig { ndk { abiFilters 'arm64-v8a' } } }
dependencies { implementation project(':qwenimage21') }
```

```java
File modelDir = new File(context.getExternalFilesDir(null), "qwen_image21");

// Background thread — everything below blocks for seconds to minutes.
if (QwenImage21.missingTurboDitFiles(modelDir) != null) {
    new ModelDownloader().download(modelDir, false, true, true, (file, done, total) -> { /* progress */ });
}

QwenImage21.Options options = new QwenImage21.Options();  // DiT on GPU, text encoder + VAE on CPU
options.turbo = true;  // dit_turbo.mnn, fixed 6 steps — the recommended setup
try (QwenImage21 qi = new QwenImage21(modelDir, options)) {
    Bitmap a = qi.generate("A red apple on a wooden table", QwenImage21.Size.LANDSCAPE_4_3, 6, 42,
                           new File(context.getCacheDir(), "a.png"), p -> Log.d("QI", p + "%"));
    Bitmap b = qi.edit("Change the background to a sunset beach", inputJpgOrPng,
                       QwenImage21.Size.Tier.STANDARD, 6, 42, new File(context.getCacheDir(), "b.png"), null);
} catch (QwenImage21Exception e) {
    if (e.isOutOfMemory()) { /* the instance is still usable — retry later */ }
}
```

- **Memory:** each stage checks `MemAvailable` first and throws `QwenImage21Exception.OUT_OF_MEMORY` instead of
  getting killed; buffers are released on failure so calling again is safe. `Options.crashMarkerFile` +
  `QwenImage21.readCrashMarker(file)` catch runs the low-memory killer ends outright.
- Output is **RGBA** — Qwen-Image-2.1 can generate transparent images directly.
- Key `Options`: `turbo` (6-step Turbo — recommended), `dit2Bit` (not recommended, see above), `tinyVae`
  (default true), `refSize` (`FULL`/`HALF` for a 2nd reference image). Logcat tags: `MNNJNI`, `QwenImage21`.

## Sizes

Pick an **aspect ratio** and a **pixel budget** (`Size.of(Ratio, Tier)`; `Size.all()` lists every combination).
Sides keep the area and round to a multiple of 32, so short sides only approximate the ratio — the app shows the
exact output.

| Ratio | Standard ~512² | Fast ~384² | Tiny ~320² (default) | Micro ~256² | Nano ~192² | Pico ~128² |
|---|---|---|---|---|---|---|
| 1:1 | 512×512 | 384×384 | 320×320 | 256×256 | 192×192 | 128×128 |
| 16:9 | 672×384 | 512×288 | 416×256 | 352×192 | 256×160 | 160×96 |
| 9:16 | 384×672 | 288×512 | 256×416 | 192×352 | 160×256 | 96×160 |

(4:3/3:4/3:2/2:3 also available — see `Size.Ratio` / the app's spinner.) Standard wants 16 GB+ RAM; Fast/Tiny
12 GB+; Micro/Nano/Pico are for RAM-constrained devices and aren't quality-evaluated the way the first three are.
**Fast holds an edited subject's identity better than Standard** (same portrait/prompt/seed: Standard tends to
redraw the person, Fast keeps face/hair/pose).

## How it works

```
prompt ─► Qwen3-VL-8B (MNN LLM, int4, CPU) ─► DiT text prefix (cached K/V, once per prompt)
noise  ─► [DiT step over image tokens, attending to cached K/V] × N ─► Euler (flow matching) ─► VAE ─► RGBA PNG
```

- **Image editing** adds the input image through the vision tower and the VAE encoder; the prefix becomes
  `[text | image latents | text]`, cached the same way.
- **DiT weights are GGUF Q4_K, copied losslessly** into MNN's int4 format (`export/q4k.py`) — no re-quantization.
  The optional 2-bit variant does the same with Q2_K (`export/q2k.py`), block size 16.
- **Text encoder** is byte-identical to Qwen3-VL-8B-Instruct, so the existing MNN build is reused as-is.
- **VAE runs in fp16** via a residual-stream rescale (`÷256` + RMSNorm pre-divide) that doesn't change output.
- K/V cache is one tensor per layer, not one big blob, to stay under OpenCL's 1 GiB buffer limit on long edit
  prefixes.

Why MNN/OpenCL over alternatives, and more implementation detail: [docs/MORE.md](docs/MORE.md).
Inference code: [`scsonic/MNN` branch `qwen-image-21`](https://github.com/scsonic/MNN/tree/qwen-image-21).

## Limitations

- ~19 s/DiT step at ~512² on the base model (Turbo: ~22 s/step × 6 instead of 20+).
- VAE decode runs on CPU (it exhausted GPU memory at 512×512 on the test phone) — not an issue with the default
  Tiny VAE, which is small enough for GPU.
- Editing takes 1–2 input images; no CFG (steps default to 20, official default is 40).
- Untested on phones under 12 GB RAM.

## License

Code: Apache-2.0 (`LICENSE`; MNN is also Apache-2.0). Model weights: derived from Qwen-Image-2.1 under the
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) — check its terms
before non-research use.

## Acknowledgements

[Qwen-Image](https://github.com/QwenLM/Qwen-Image-2.1) (Alibaba Qwen team), [MNN](https://github.com/alibaba/MNN),
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) for the GGUF conversion, and
[diffusers](https://github.com/huggingface/diffusers) for the reference implementation.

---

## 中文說明

在 Android 手機上**完全離線**跑 Qwen-Image-2.1 文生圖與圖片編輯：MNN、OpenCL GPU。

> **最新推薦：原生 OpenCL / Vulkan / NPU / CPU 逐層串流 + [DMD2 2-step V1.5](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps)**（[`evankuo/ASFT`](https://huggingface.co/evankuo/ASFT) 統一 `.asft` 格式：`qwen-image-2.1-dmd2-2step-q4.asft` / `q8.asft`，固定 **2 步**）。參考 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) 的逐層串流概念，以裸機 C++17 + OpenCL 實作 2-slot 雙緩衝預取、手寫 Adreno `mad()` 4×4 W4A16 GEMM、rank-32 FP16 LoRA `:branch` 與 **FlashAttention-2**：
> - **DiT 峰值記憶體從 ~5.5 GB 降至 ~745 MiB**（降幅 **7.4×**，32 層全程平滑不隨模型大小增長），從 256×256 一路到 **原生 1080p Full HD（1920×1088，8,160 tokens）** 皆可在手機上 0 OOM 跑完！
> - **Snapdragon 8 Gen 2（Adreno 740）實測**：256² **41.5 秒**、320² App **45.0 秒**、512² **105.4 秒**、640×480 **121.1 秒**、800×448 **142.6 秒**、960×544 **214.7 秒**、720p **457 秒**、1024² **531 秒**、1080p **25.6 分鐘**、384² 圖片編輯 **~96 秒**。

- **快速開始**：安裝 [Releases](https://github.com/scsonic/libQwenImage21/releases) 的 APK → App 裡切到
  **Download** 分頁，勾選 Standard + Turbo（推薦）後按「Download models」（可續傳、會驗證 checksum）→ 切到
  **Text → Image** 或 **Image Edit** → 輸入 prompt → Generate。選項旁邊若變灰色，代表該功能需要的模型檔案還
  沒下載，小字會說明要去 Download 分頁抓什麼。
- **尺寸**：比例（1:1/4:3/3:4/3:2/2:3/16:9/9:16）和大小（Standard ~512²、Fast ~384²、Tiny ~320²【App 預設】、
  Micro/Nano/Pico 更小，給記憶體吃緊的裝置用，畫質未完整評估）分開選，App 會顯示實際輸出尺寸。**編輯時 Fast
  比 Standard 更容易保住原本人物**（同張人像同 prompt/seed，Standard 容易整個換掉）。
- **為什麼用 MNN / OpenCL**：OpenCL 是目前 Android 上最快的通用 GPU 路徑；NPU 需要針對每代晶片各自轉檔，且
  圖片編輯用的 vision tower 還沒辦法上 NPU。詳見 [docs/MORE.md](docs/MORE.md)。
- **記憶體不足**：各階段執行前會先檢查可用記憶體，不夠就跳出可重試的 *Out of memory* 對話框；若系統直接把
  App 殺掉，下次開啟會顯示是哪個階段、哪組設定不足。
- **當函式庫用**：`generate(prompt, Size, steps, seed, outPng, listener)` 文生圖、
  `edit(prompt, inputImage, Tier, steps, seed, outPng, listener)` 圖片編輯，錯誤丟 `QwenImage21Exception`
  （`isOutOfMemory()`），需在背景執行緒呼叫。
- **轉檔重點**：DiT 用 GGUF Q4_K 無損搬進 MNN int4；文字編碼器直接重用 Qwen3-VL-8B-Instruct 的 MNN 版；VAE
  用殘差流 ÷256 + RMSNorm 預除 max|x| 讓 fp16 不溢位。細節見 [docs/MORE.md](docs/MORE.md)。
- **Turbo（推薦）**：[Viggle-turbo](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo) LoRA，6 步取代
  20–40 步、總時間約減半，以「不合併」方式套用（原 int4 權重不動，LoRA 另存一個 fp16 小分支）。細節見
  [docs/TURBO.md](docs/TURBO.md)。
- **雙參考圖編輯（實驗中）**：編輯模式可加第二張參考圖，不需新模型檔案。細節見 [docs/MULTI_REF.md](docs/MULTI_REF.md)。
- **CI**：push 到 `main` 或打 tag 會自動編出 APK/AAR；打 `v*` tag 會附加到對應的 GitHub Release。
- **更多**：adb command line、原始碼編譯、repo 目錄結構、完整效能表格見 [docs/MORE.md](docs/MORE.md)。
- **授權**：程式碼 Apache-2.0；模型依 Qwen Research License。
