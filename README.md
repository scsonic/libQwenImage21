# libQwenImage21 — Qwen-Image-2.1 on Android

Run [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) **text-to-image and image editing fully on-device**
on Android, with [MNN](https://github.com/alibaba/MNN) and the OpenCL GPU backend.

**[中文說明 ↓](#中文說明)**

Android library (`qwenimage21`, AAR), demo app, adb CLI, and model conversion scripts.
Converted models: **[evankuo/ASFT](https://huggingface.co/evankuo/ASFT)** (`.asft` streaming DiT `qwen-image-2.1-uc-lightning-4step-q4.asft`) & **[evankuo/Qwen-Image-2.1-MNN](https://huggingface.co/evankuo/Qwen-Image-2.1-MNN)** (Text Encoder & Tiny VAE).
Prebuilt APK/AAR: **[Releases](https://github.com/scsonic/libQwenImage21/releases)**.

> **Native OpenCL / Vulkan / NPU / CPU Layer-by-Layer Streaming + UC-Q4_K_M [LightX2V Lightning 4-step](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning) + [LiteCa](https://github.com/samynhn/LiteCa) (ICLR 2027)** ([`qwen-image-2.1-uc-lightning-4step-q4.asft`](https://huggingface.co/evankuo/ASFT), 4.35 GiB; also compatible with local DMD2 2-step `.asft` models).
> - **LiteCa Feature Caching (UI Checkbox, default ON):** Built-in low-RAM AdaLN gate-transported caching + Test-Time Correction (TTC) — skips Step 3/4 on the 4-step Lightning model (**~0.35–0.43 s** instead of ~41–49 s, **~20–25% faster end-to-end**, PSNR `25.25 dB` / Cos `0.9976`) with minimal RAM overhead.
> - **Zero-OOM `.asft` Layer Streaming:** Inspired by [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela), the DiT runs on a standalone bare-metal C++17 engine (OpenCL / Vulkan 1.3 `OpSDot` W4A8 & W8A8 / Qualcomm QNN NPU / ARM64 NEON CPU) with **2-slot double-buffered layer streaming** (`pread` + `posix_fadvise(POSIX_FADV_DONTNEED)`) and tiled **FlashAttention-2**.
> - **DiT Peak RAM is flat at ~745 MiB** (~3.5–3.7 GiB total app RSS with Qwen3-VL-4B) — runs smoothly on **8 GB RAM phones** (e.g. Google Pixel 7) all the way from **256×256** to **720p / 1080p Full HD**!

### On-Device UC-Q4_K_M 4-Step Lightning (+ LiteCa) vs DMD2 2-Step Showcase (`512×512`)

**1. `512×512` Text-to-Image (QCS8550 / Adreno 740 OpenCL + Qwen3-VL-4B, Peak RSS 3.51 GiB):**

<p><img src="docs/uc4_vs_dmd2_t2i_grid.jpg" width="96%"/></p>

*UC-Q4_K_M 4-step Lightning + LiteCa (`137.7–146.9 s`, Step 3/4 skipped in `0.35–0.43 s`, PSNR `25.25 dB` vs LiteCa OFF) delivers noticeably sharper hair, skin, fabric, and fur micro-detail than DMD2 2-step (`98.0–102.5 s`).*

**2. `512×512` Sketch-Guided Image Editing — Hat / Glasses / Cat Ears (`210.3–210.8 s` with UC 4-step + LiteCa):**

<p><img src="docs/uc4_sketch_edit_grid.jpg" width="96%"/></p>

*Left: Charcoal outline sketch drawn directly on the base portrait · Center: **UC 4-step Lightning + LiteCa** (`210.3–210.8 s`, preserves natural lighting & background while accurately rendering straw hat, gold-rimmed eyeglasses, and plush cat-ears headband) · Right: DMD2 2-step (`161.7–162.0 s`).*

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

**Also in this repo:** a distilled [Tiny VAE](docs/TINY_VAE.md) (default — ~200× faster decode, ~30 MB total) and a 4-tab Android demo app (**Models & Settings**, **Text → Image**, **Image → Image**, **History**) with resumable Hugging Face downloads.

## Status

| | |
|---|---|
| Modes | Text-to-image, image editing (1–5 reference images in UI; streaming 1–2 ref native path) |
| DiT Format | **ASFT (`.asft`)** — 4096-byte page-aligned, 32-layer double-buffered streaming (`qwen-image-2.1-uc-lightning-4step-q4.asft`, 4.35 GiB) |
| Compute Backends | **Auto** · **OpenCL** (Adreno W4A16) · **Vulkan 1.3** (`OpSDot` W4A8 / W8A8 / W4A16) · **Qualcomm QNN NPU** (Hexagon HTP) · **ARM64 NEON FP16 CPU** |
| Resolution | Any `W×H` multiple of 32 (presets from `256×256` up to `1920×1088` 1080p + Custom `×32`) |
| Tested Devices | Snapdragon 8 Gen 2 / QCS8550 (Adreno 740, OpenCL) & **Google Pixel 7 (8 GB RAM, Tensor G2 / Mali-G710, Vulkan 1.3 W4A8)** |
| Peak RAM | **~3.5 – 3.7 GiB** total app RSS with Qwen3-VL-4B (DiT streaming peak ~745 MiB — runs smoothly on **8 GB RAM** phones) |
| Model Download | ~7.1 GB with Qwen3-VL-4B (DiT `.asft` 4.35 GiB + Qwen3-VL-4B 2.7 GB + Tiny VAE 30 MB); or ~9.5 GB with Qwen3-VL-8B |
| Requirements | arm64 Android 8.0+ (API 26+, target API 36), **8 GB+ RAM**, ~8–10 GB free storage |

## Quick start (demo app)

1. Install: grab the latest signed APK from [Releases](https://github.com/scsonic/libQwenImage21/releases) (automatically versioned & signed with a fixed debug keystore so newer APKs always upgrade in-place), or build locally:
   ```bash
   git clone https://github.com/scsonic/libQwenImage21.git && cd libQwenImage21
   ./gradlew :demo:installDebug
   ```
2. Open **Models & Settings**:
   - Choose **Text Encoder** (`Qwen3-VL-4B` recommended for 8 GB phones, or `Qwen3-VL-8B`), **DiT** (`UC Lightning 4-Step Q4 .asft`, default), and **LiteCa** (default ON).
   - Tap **Download Selected Models** (resumable downloads from [`evankuo/ASFT`](https://huggingface.co/evankuo/ASFT) and [`evankuo/Qwen-Image-2.1-MNN`](https://huggingface.co/evankuo/Qwen-Image-2.1-MNN)) — or push a local folder via `scripts/push_models.sh models/qwen_image21`.
   - Optionally tap **Run GEMM Micro-Benchmark** to measure OpenCL vs Vulkan vs CPU GFLOPS on your device.
3. Switch to **Text → Image** or **Image → Image**, enter your prompt, select a resolution preset or custom `×32` size, and tap **Add to Queue**. View, save, or one-tap **Re-run** past results from the **History** tab.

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

QwenImage21.Options options = new QwenImage21.Options();
options.backendMode = QwenImage21.BACKEND_AUTO; // Auto-picks OpenCL on Qualcomm, Vulkan W4A8 on Pixel/Mali
options.useDit4Step = true;                     // qwen-image-2.1-uc-lightning-4step-q4.asft
options.useLiteCa = true;                       // LiteCa Step-3/4 feature cache (~25% faster)
options.useTextEncoder4B = true;                // Qwen3-VL-4B + proj_4b_to_8b.bin (~3.5 GiB peak RAM)

try (QwenImage21 qi = new QwenImage21(modelDir, options)) {
    Bitmap a = qi.generate("A cute Shiba Inu wearing a red scarf in a Kyoto cafe",
                           512, 512, 4, 42, new File(context.getCacheDir(), "a.png"), p -> Log.d("QI", p + "%"));
    Bitmap b = qi.edit("Make the woman wear a woven straw sun hat", inputJpgOrPng,
                       512, 512, 4, 42, new File(context.getCacheDir(), "b.png"), null);
}
```

## How ASFT streaming works

```
prompt (+ ref image) ─► Qwen3-VL-4B (+ 4B→8B adapter) or Qwen3-VL-8B (MNN int4, CPU) ─► DiT Prefix K/V cache
noise                ─► [32-layer double-buffered .asft streaming DiT + LiteCa] × 4  ─► Euler flow matching ─► Tiny VAE ─► PNG
```

- **`.asft` (`ASFTQI21`) format** (`export/convert_qwen_image_21_to_asft.py`): converts GGUF Q4_K_M / Q8_0 DiT weights + Lightning / DMD2 LoRA into a 4096-byte page-aligned binary packed for coalesced GPU `uint4` + `half2` loads.
- **2-slot double-buffered layer streaming** (`ring_streamer.cpp`): while the GPU computes layer `L`, a background I/O thread `pread`s layer `L+1` and evicts finished pages via `posix_fadvise(POSIX_FADV_DONTNEED)`, keeping DiT memory flat (~745 MiB) regardless of total model size.
- **Cross-SoC acceleration**: Adreno OpenCL W4A16 (`dit_engine.cpp`), Vulkan 1.3 `OpSDot` W4A8/W8A8 & W4A16 (`vk_engine.cpp`), Qualcomm QNN HTP (`qnn_htp.cpp`), and ARM64 NEON FP16 CPU (`cpu_engine.cpp`).
- **LiteCa caching** (`liteca_cache.h`): AdaLN gate-energy transport + Test-Time Correction skips Step 3/4 in `< 0.5 s` with near-identical output.

## Building from source

A prebuilt `libMNN.so` and headers are checked in under `qwenimage21/src/main/`, so building the APK/AAR requires only Android SDK 36 + NDK `28.2.13676358` (no `third_party/MNN` checkout needed):

```bash
./gradlew :demo:assembleDebug :qwenimage21:assembleRelease
```

To convert a GGUF DiT + Lightning/DMD2 LoRA into `.asft`:

```bash
python3 export/convert_qwen_image_21_to_asft.py \
  --gguf qwen-image-2.1-UC-Q4_K_M.gguf \
  --lora pytorch_lora_weights.safetensors \
  --out qwen-image-2.1-uc-lightning-4step-q4.asft
```

## License

Code: Apache-2.0 (`LICENSE`; MNN is also Apache-2.0). Model weights: derived from Qwen-Image-2.1 under the
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) — check its terms
before non-research use. Privacy policy for the Android app: [PRIVACY_POLICY.md](PRIVACY_POLICY.md).

## Acknowledgements

[Qwen-Image](https://github.com/QwenLM/Qwen-Image-2.1) (Alibaba Qwen team),
[KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF](https://huggingface.co/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF),
[lightx2v/Qwen-Image-2.1-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning),
[LiteCa](https://github.com/samynhn/LiteCa),
[sfumato-ai/tela](https://github.com/sfumato-ai/tela),
[MNN](https://github.com/alibaba/MNN), and [diffusers](https://github.com/huggingface/diffusers).

---

## 中文說明

在 Android 手機上**完全離線**執行 Qwen-Image-2.1 文生圖與圖片編輯，採用 **`.asft` 逐層串流格式**與原生 GPU / NPU / CPU 引擎，**8 GB 記憶體手機即可穩定順跑（無 OOM）**。

> **最新預設模型：UC-Q4_K_M + [LightX2V 4-Step Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning) + [LiteCa](https://github.com/samynhn/LiteCa) 加速**（[`evankuo/ASFT`](https://huggingface.co/evankuo/ASFT) → `qwen-image-2.1-uc-lightning-4step-q4.asft`，4.35 GiB）：
> - **32 層雙緩衝逐層串流**：DiT 峰值記憶體僅 **~745 MiB**（搭配 Qwen3-VL-4B 整支 App 峰值約 **3.5 – 3.7 GiB**），在 **Pixel 7（8 GB RAM）** 可連續跑完 `1280×736` 修圖，在 **QCS8550 / 8 Gen 2** 可一路跑到原生 **1080p Full HD (`1920×1088`)**。
> - **LiteCa 特徵快取（UI 預設勾選）**：4 步模式下 Step 3/4 僅需 **0.35 – 0.43 秒**（整體提速約 20–25%，畫質 `PSNR 25.25 dB` / `Cos 0.9976`）。
> - **跨晶片自動後端 (`Auto`)**：高通裝置自動走 OpenCL W4A16（支援可選 QNN NPU）；Google Pixel / 聯發科 / Exynos 等裝置自動走 **Vulkan 1.3 `OpSDot` W4A8 / W8A8**（Pixel 7 達 328.6 GFLOPS）並附帶 ARM64 NEON FP16 CPU 後備。

- **快速開始**：到 [Releases](https://github.com/scsonic/libQwenImage21/releases) 下載最新 APK（由 GitHub CI/CD 自動遞增版號並以固定金鑰簽章，可直接覆蓋升級）→ 進 **Models & Settings** 選擇 Text Encoder（8 GB 手機推薦 `Qwen3-VL-4B`）與 `UC Lightning 4-Step Q4 (.asft)` 後一鍵下載 → 切到 **Text → Image** 或 **Image → Image** 即可離線生圖與修圖，完成紀錄會保存在 **History** 分頁並支援存檔與一鍵 Re-run。
- **CI/CD 自動建置**：每次推送到 `main` 會自動遞增版號、以固定簽章金鑰編譯 APK / AAR 並發佈至 GitHub Releases。
- **授權**：程式碼採 Apache-2.0；模型權重請遵循 Qwen Research License。App 隱私權政策見 [PRIVACY_POLICY.md](PRIVACY_POLICY.md)。
