// JNI bridge for com.scsonic.qwenimage21.QwenImage21 -> MNN QwenImage21Diffusion + native OpenCL/Vulkan Streaming DiT.
#include <jni.h>
#include <android/log.h>
#include <sys/stat.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <vector>
#include <MNN/expr/Module.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <llm/llm.hpp>
#include <cv/cv.hpp>
#include "diffusion/qwen_image21_diffusion.hpp"
#include "dit_cl/dit_engine.h"
#include "dit_cl/vk_engine.h"
#include "dit_cl/cpu_engine.h"
#include "dit_cl/qnn_htp.h"
#include "dit_cl/gemm_bench.h"

using namespace MNN::DIFFUSION;

#define LOG_TAG "QwenImage21"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {
struct Handle {
    std::string modelDir;
    bool useGpu = true;
    int backendMode = 0;  // 0=AUTO, 1=CPU, 2=OPENCL, 3=VULKAN, 4=QNN_NPU
    bool useDitQ8 = false;
    bool useTextEncoder4B = false;
    bool useDit4Step = false;
    bool useLiteCa = false;
    std::unique_ptr<Diffusion> model;
    QwenImage21Diffusion* qwen = nullptr;  // same object, typed
    std::mutex mutex;
    int errorCode = 0;
    std::string error;
};

std::string toString(JNIEnv* env, jstring s) {
    if (s == nullptr) return std::string();
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r(c);
    env->ReleaseStringUTFChars(s, c);
    return r;
}

bool fileExists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

void generateGaussianNoise(std::vector<float>& out, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : out) v = dist(rng);
}

inline float fp16ToF32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while ((m & 0x400) == 0) { m <<= 1; e--; } m &= 0x3FF; f = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7F800000 | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

// Projects Qwen3-VL-4B hidden states [L, in_dim(2560)] -> Qwen3-VL-8B space [L, out_dim(4096)]
// using learned linear adapter file `proj_4b_to_8b.bin`:
//   Header: char magic[4]="Q4B8", uint32 in_dim, uint32 out_dim, uint32 reserved
//   Body:   uint16 W[out_dim, in_dim] (fp16), float b[out_dim] (fp32)
bool project4BTo8B(const std::string& projPath, const float* src, int L, int inDim,
                   std::vector<float>& dst, std::string& err) {
    std::ifstream f(projPath, std::ios::binary);
    if (!f) { err = "Missing 4B->8B projector: " + projPath; return false; }
    char magic[4] = {};
    uint32_t dims[3] = {};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(dims), 12);
    if (!f || memcmp(magic, "Q4B8", 4) != 0 || (int)dims[0] != inDim || dims[1] != 4096) {
        err = "Invalid 4B->8B projector header";
        return false;
    }
    const int outDim = 4096;
    std::vector<uint16_t> W((size_t)outDim * inDim);
    std::vector<float> b(outDim);
    f.read(reinterpret_cast<char*>(W.data()), W.size() * sizeof(uint16_t));
    f.read(reinterpret_cast<char*>(b.data()), b.size() * sizeof(float));
    if (!f) { err = "Truncated 4B->8B projector"; return false; }

    dst.resize((size_t)L * outDim);
    for (int t = 0; t < L; ++t) {
        const float* x = src + (size_t)t * inDim;
        float* y = dst.data() + (size_t)t * outDim;
        for (int o = 0; o < outDim; ++o) {
            const uint16_t* wp = W.data() + (size_t)o * inDim;
            float acc = b[o];
#if defined(__ARM_FP16_FORMAT_IEEE)
            const __fp16* wh = reinterpret_cast<const __fp16*>(wp);
            for (int k = 0; k < inDim; ++k) acc += x[k] * (float)wh[k];
#else
            for (int k = 0; k < inDim; ++k) acc += x[k] * fp16ToF32(wp[k]);
#endif
            y[o] = acc;
        }
    }
    return true;
}

// Encodes text prompt using Qwen3-VL-4B (MNN) and projects 2560 -> 4096 via proj_4b_to_8b.bin
bool encodeText4B(const std::string& modelDir, const std::string& prompt,
                  std::vector<float>& out4096, int& outL, std::string& err) {
    constexpr int kDropIdx = 14;
    const char* kSysPrompt = "Comprehend and analyze the provided prompt.";
    std::string teDir = modelDir + "/text_encoder_4b";
    std::string cfg = teDir + "/te_config.json";
    if (!fileExists(cfg)) { err = "Missing Qwen3-VL-4B config: " + cfg; return false; }

    std::shared_ptr<MNN::Transformer::Llm> te(MNN::Transformer::Llm::createLLM(cfg), MNN::Transformer::Llm::destroy);
    if (!te) { err = "Cannot create Qwen3-VL-4B encoder"; return false; }
    te->set_config("{\"backend_type\":\"cpu\",\"thread_num\":4}");
    if (!te->load()) { err = "Qwen3-VL-4B load failed"; return false; }

    std::string fullPrompt = std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n<|im_start|>user\n" +
                             prompt + "<|im_end|>\n<|im_start|>assistant\n";
    auto ids = te->tokenizer_encode(fullPrompt);
    if ((int)ids.size() <= kDropIdx || te->forward(ids) == nullptr) {
        err = "Qwen3-VL-4B forward failed";
        return false;
    }
    std::vector<float> hidden2560;
    int inDim = 2560;
    {
        auto outs = te->getOutputs();
        if (outs.empty()) { err = "Qwen3-VL-4B returned no outputs"; return false; }
        // Use the last hidden-state output (dimension [1, T, 2560])
        MNN::Express::VARP hvar;
        for (int i = (int)outs.size() - 1; i >= 0; --i) {
            auto info = outs[i]->getInfo();
            if (info && info->dim.size() == 3 && info->dim[2] >= 2048) {
                hvar = MNN::Express::_Convert(outs[i], MNN::Express::NCHW);
                inDim = info->dim[2];
                break;
            }
        }
        if (!hvar.get()) { err = "Cannot find 4B hidden state output"; return false; }
        int T = hvar->getInfo()->dim[1];
        outL = T - kDropIdx;
        hidden2560.resize((size_t)outL * inDim);
        memcpy(hidden2560.data(), hvar->readMap<float>() + (size_t)kDropIdx * inDim, hidden2560.size() * 4);
        outs.clear();
        te->reset();
    }
    te.reset();
    return project4BTo8B(teDir + "/proj_4b_to_8b.bin", hidden2560.data(), outL, inDim, out4096, err);
}

template <typename DitEngineT>
bool runStreamingDmd2T2IImpl(Handle* handle, const std::string& qi21Path, const std::string& prompt,
                             const std::string& outputPng, int seed, int width, int height,
                             std::function<void(int)> cb) {
    int w = std::max(32, ((width > 0 ? width : 512) / 32) * 32);
    int h = std::max(32, ((height > 0 ? height : 512) / 32) * 32);
    int latW = w / 16, latH = h / 16, N = latW * latH;

    // 1. Encode prompt with selected Text Encoder (Qwen3-VL-8B or Qwen3-VL-4B + projector)
    if (cb) cb(2);
    int L = 0;
    std::vector<float> textHost;
    if (handle->useTextEncoder4B && fileExists(handle->modelDir + "/text_encoder_4b/llm.mnn.weight")) {
        LOGI("Encoding prompt with Qwen3-VL-4B + 4B->8B projector");
        if (!encodeText4B(handle->modelDir, prompt, textHost, L, handle->error)) {
            handle->errorCode = QwenImage21Diffusion::kRuntimeError;
            return false;
        }
    } else {
        if (!handle->qwen) {
            handle->errorCode = QwenImage21Diffusion::kModelError;
            handle->error = "Qwen3-VL-8B text encoder not loaded";
            return false;
        }
        handle->qwen->setImageSize(w, h);
        auto textHidden = handle->qwen->encodePrompt(prompt);
        if (textHidden.get() == nullptr) {
            handle->errorCode = QwenImage21Diffusion::kRuntimeError;
            handle->error = "Text encoder failed";
            return false;
        }
        L = textHidden->getInfo()->dim[1];
        textHost.resize((size_t)L * 4096);
        memcpy(textHost.data(), textHidden->readMap<float>(), textHost.size() * sizeof(float));
        textHidden = nullptr;
    }
    if (cb) cb(15);

    // 2. Run native Streaming DiT (DMD2 2-step, Q4 or Q8)
    DitEngineT dit;
    if (!dit.load(qi21Path, false)) {
        handle->errorCode = QwenImage21Diffusion::kModelError;
        handle->error = "Failed to load streaming DiT: " + qi21Path;
        return false;
    }

    std::vector<uint16_t> txtH;
    if (!dit.embedText(textHost.data(), L, txtH)) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Streaming DiT embedText failed";
        return false;
    }
    textHost.clear();
    textHost.shrink_to_fit();

    std::vector<float> cosTab, sinTab;
    qi21::Qi21Engine::buildT2IRope(L, latH, latW, cosTab, sinTab);

    std::vector<std::vector<uint16_t>> pk, pv;
    qi21::StepTimings tmPre;
    if (!dit.runPrefix(txtH.data(), L, cosTab.data(), sinTab.data(), pk, pv, &tmPre)) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Streaming DiT prefix pass failed";
        return false;
    }
    LOGI("Streaming DMD2 (backend=%d, v%u) prefix P=%d: %.1f ms (peak RSS %.0f MiB)",
         handle->backendMode, dit.header().version, L, tmPre.total_ms, tmPre.peak_rss_mb);
    if (cb) cb(25);

    std::vector<float> noise((size_t)N * 64);
    generateGaussianNoise(noise, seed);

    const int numSteps = (handle->useDit4Step && qi21Path.find("4step") != std::string::npos) ? 4 : 2;
    std::vector<float> latents;
    bool ok = dit.denoiseSteps(
        noise.data(), N,
        cosTab.data() + (size_t)L * 64, sinTab.data() + (size_t)L * 64,
        pk, pv, L, numSteps, handle->useLiteCa, latents,
        [&](int stepIdx, double ms) {
            LOGI("Streaming DiT (backend=%d, liteca=%d) step %d/%d: %.1f ms",
                 handle->backendMode, handle->useLiteCa ? 1 : 0, stepIdx + 1, numSteps, ms);
            if (cb) cb(25 + (stepIdx + 1) * 65 / numSteps);
        });
    dit.unload();
    if (!ok) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Streaming DiT 2-step denoise failed";
        return false;
    }

    // 3. Decode latents [N, 64] -> [1, 64, latH, latW] with Tiny VAE directly (supports ANY resolution!)
    std::vector<float> nchw((size_t)64 * N);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < 64; ++c) nchw[(size_t)c * N + n] = latents[(size_t)n * 64 + c];

    MNN::ScheduleConfig sc;
    MNN::BackendConfig bc;
    sc.type = MNN_FORWARD_CPU;
    sc.numThread = 4;
    bc.memory = MNN::BackendConfig::Memory_Low;
    bc.precision = MNN::BackendConfig::Precision_Low;
    sc.backendConfig = &bc;
    std::shared_ptr<MNN::Express::Executor::RuntimeManager> vaeRt(
        MNN::Express::Executor::RuntimeManager::createRuntimeManager(sc));
    MNN::Express::Module::Config mcfg;
    mcfg.shapeMutable = true;
    mcfg.rearrange = true;
    std::string vaePath = handle->modelDir + "/vae_decoder_tiny.mnn";
    std::unique_ptr<MNN::Express::Module> vae(
        MNN::Express::Module::load({"latent"}, {"image"}, vaePath.c_str(), vaeRt, &mcfg));
    if (!vae) {
        handle->errorCode = QwenImage21Diffusion::kModelError;
        handle->error = "Failed to load vae_decoder_tiny.mnn";
        return false;
    }
    auto latVar = MNN::Express::_Input({1, 64, latH, latW}, MNN::Express::NCHW, halide_type_of<float>());
    memcpy(latVar->writeMap<float>(), nchw.data(), nchw.size() * sizeof(float));
    auto vaeOut = vae->onForward({latVar});
    if (vaeOut.empty()) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Tiny VAE decode failed";
        return false;
    }
    auto img = MNN::Express::_Convert(vaeOut[0], MNN::Express::NCHW);
    if (!QwenImage21Diffusion::saveRGBA(img, outputPng)) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Failed to save output PNG";
        return false;
    }
    if (cb) cb(100);
    return true;
}

template <typename DitEngineT>
bool runStreamingDmd2EditImpl(Handle* handle, const std::string& qi21Path, const std::string& prompt,
                              const std::string& inputImagesJoined, const std::string& outputPng,
                              int seed, int reqW, int reqH, std::function<void(int)> cb) {
    using namespace CV;
    constexpr int kDim = 4096;
    constexpr int kDropIdx = 14;
    constexpr int kImagePadId = 151655;
    const char* kSysPrompt = "Comprehend and analyze the provided prompt.";
    const char* kTeOut = "/Add_182_output_0";

    std::vector<std::string> paths;
    size_t start = 0;
    while (start <= inputImagesJoined.size() && paths.size() < 5) {
        size_t bar = inputImagesJoined.find('|', start);
        std::string p = (bar == std::string::npos) ? inputImagesJoined.substr(start)
                                                   : inputImagesJoined.substr(start, bar - start);
        if (!p.empty()) paths.push_back(p);
        if (bar == std::string::npos) break;
        start = bar + 1;
    }
    if (paths.empty()) {
        handle->errorCode = QwenImage21Diffusion::kModelError;
        handle->error = "No reference images provided";
        return false;
    }

    int outW = std::max(32, ((reqW > 0 ? reqW : 384) / 32) * 32);
    int outH = std::max(32, ((reqH > 0 ? reqH : outW) / 32) * 32);
    int outLatW = outW / 16, outLatH = outH / 16, outN = outLatW * outLatH;

    double refAreaScale = (paths.size() == 1) ? 1.0 : std::max(0.25, 1.0 / (double)paths.size());
    struct RefItem { MNN::Express::VARP bgr, rgb; int w, h, hc, wc, nc; };
    std::vector<RefItem> refs;
    for (size_t i = 0; i < paths.size(); ++i) {
        auto src = imread(paths[i]);
        if (!src.get() || !src->getInfo()) {
            handle->errorCode = QwenImage21Diffusion::kModelError;
            handle->error = "Cannot read input image: " + paths[i];
            return false;
        }
        int srcH = src->getInfo()->dim[0], srcW = src->getInfo()->dim[1];
        double ar = (double)srcW / srcH;
        double area = (double)outW * outH * refAreaScale;
        // Cap reference conditioning area to ~768x448 so 720p/1080p edits stay fast
        // and OOM-safe on 8 GB Android devices while generating full-resolution output.
        constexpr double kMaxRefArea = 768.0 * 448.0;
        if (area > kMaxRefArea) area = kMaxRefArea;
        double fw = std::sqrt(area * ar);
        int rw = std::max(64, (int)std::lround(fw / 32.0) * 32);
        int rh = std::max(64, (int)std::lround(fw / ar / 32.0) * 32);
        if (paths.size() == 1 && reqW > 0 && reqH > 0 && (double)outW * outH <= kMaxRefArea) { rw = outW; rh = outH; }
        auto bgr = resize(src, {rw, rh}, 0, 0, INTER_CUBIC);
        bgr.fix(MNN::Express::VARP::CONSTANT);
        auto rgb = cvtColor(bgr, COLOR_BGR2RGB);
        rgb.fix(MNN::Express::VARP::CONSTANT);
        refs.push_back({bgr, rgb, rw, rh, rh / 16, rw / 16, (rh / 16) * (rw / 16)});
    }

    if (cb) cb(2);
    bool use4B = handle->useTextEncoder4B && fileExists(handle->modelDir + "/text_encoder_4b/llm.mnn.weight");
    std::string teSub = use4B ? "/text_encoder_4b" : "/text_encoder";
    std::string cfg = handle->modelDir + teSub + "/te_vl_config.json";
    std::shared_ptr<MNN::Transformer::Llm> te(MNN::Transformer::Llm::createLLM(cfg), MNN::Transformer::Llm::destroy);
    if (!te) { handle->error = "Cannot create VL encoder: " + cfg; return false; }
    te->set_config("{\"backend_type\":\"cpu\",\"thread_num\":4}");
    if (!te->load()) { handle->error = "VL encoder load failed"; return false; }

    MNN::Transformer::MultimodalPrompt mp;
    std::string imgTags;
    for (size_t i = 0; i < refs.size(); ++i) {
        std::string key = "cond" + std::to_string(i + 1);
        imgTags += "<image" + std::to_string(i + 1) + "><img>" + key + "</img>";
        mp.images[key] = MNN::Transformer::PromptImagePart{refs[i].bgr, refs[i].w, refs[i].h};
    }
    mp.prompt_template = std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n<|im_start|>user\n" +
                         imgTags + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    auto ids = te->tokenizer_encode(mp);
    if ((int)ids.size() <= kDropIdx || te->forward(ids) == nullptr) {
        handle->error = "VL encoder forward failed";
        return false;
    }
    int L = 0;
    std::vector<float> textFull;
    std::vector<char> isPad;
    {
        auto outs = te->getOutputs();
        MNN::Express::VARP hidden;
        int inDim = kDim;
        if (!use4B) {
            int idx = te->getOutputIndex(kTeOut);
            hidden = MNN::Express::_Convert(outs[idx], MNN::Express::NCHW);
        } else {
            for (int i = (int)outs.size() - 1; i >= 0; --i) {
                auto info = outs[i]->getInfo();
                if (info && info->dim.size() == 3 && info->dim[2] >= 2048) {
                    hidden = MNN::Express::_Convert(outs[i], MNN::Express::NCHW);
                    inDim = info->dim[2];
                    break;
                }
            }
        }
        if (!hidden.get()) { handle->error = "VL encoder hidden state missing"; return false; }
        int T = hidden->getInfo()->dim[1];
        L = T - kDropIdx;
        isPad.resize(L);
        for (int i = 0; i < L; ++i) isPad[i] = (ids[kDropIdx + i] == kImagePadId);
        if (use4B && inDim != kDim) {
            std::vector<float> raw((size_t)L * inDim);
            memcpy(raw.data(), hidden->readMap<float>() + (size_t)kDropIdx * inDim, raw.size() * 4);
            outs.clear();
            te->reset();
            te.reset();
            if (!project4BTo8B(handle->modelDir + "/text_encoder_4b/proj_4b_to_8b.bin",
                               raw.data(), L, inDim, textFull, handle->error)) {
                return false;
            }
        } else {
            textFull.resize((size_t)L * kDim);
            memcpy(textFull.data(), hidden->readMap<float>() + (size_t)kDropIdx * kDim, textFull.size() * 4);
            outs.clear();
            te->reset();
            te.reset();
        }
    }
    if (cb) cb(12);

    MNN::ScheduleConfig sc;
    MNN::BackendConfig bc;
    sc.type = MNN_FORWARD_CPU;
    sc.numThread = 4;
    bc.memory = MNN::BackendConfig::Memory_Low;
    bc.precision = MNN::BackendConfig::Precision_Low;
    sc.backendConfig = &bc;
    std::shared_ptr<MNN::Express::Executor::RuntimeManager> vaeRt(
        MNN::Express::Executor::RuntimeManager::createRuntimeManager(sc));
    MNN::Express::Module::Config mcfg;
    mcfg.shapeMutable = true;
    mcfg.rearrange = true;

    std::vector<std::vector<float>> condLats(refs.size());
    {
        std::string encPath = handle->modelDir + "/vae_encoder_tiny.mnn";
        std::unique_ptr<MNN::Express::Module> enc(
            MNN::Express::Module::load({"image"}, {"latent"}, encPath.c_str(), vaeRt, &mcfg));
        if (!enc) { handle->error = "Failed to load vae_encoder_tiny.mnn"; return false; }
        for (size_t r = 0; r < refs.size(); ++r) {
            int rw = refs[r].w, rh = refs[r].h, rn = refs[r].nc;
            const uint8_t* sp = refs[r].rgb->template readMap<uint8_t>();
            std::vector<float> rgba((size_t)4 * rh * rw);
            for (int i = 0; i < rh * rw; ++i) {
                for (int c = 0; c < 3; ++c) rgba[(size_t)c * rh * rw + i] = sp[i * 3 + c] / 127.5f - 1.0f;
                rgba[(size_t)3 * rh * rw + i] = 1.0f;
            }
            auto inVar = MNN::Express::_Input({1, 4, rh, rw}, MNN::Express::NCHW, halide_type_of<float>());
            memcpy(inVar->writeMap<float>(), rgba.data(), rgba.size() * 4);
            auto out = enc->onForward({inVar});
            if (out.empty()) { handle->error = "Tiny VAE encode failed"; return false; }
            auto lat = MNN::Express::_Convert(out[0], MNN::Express::NCHW);
            const float* lp = lat->readMap<float>();
            condLats[r].resize((size_t)rn * 64);
            for (int c = 0; c < 64; ++c)
                for (int n = 0; n < rn; ++n) condLats[r][(size_t)n * 64 + c] = lp[(size_t)c * rn + n];
        }
    }
    if (cb) cb(15);

    std::vector<int> padPos;
    for (int i = 0; i < L; ++i) if (isPad[i]) padPos.push_back(i);
    int expectedSlots = 0;
    for (auto& r : refs) expectedSlots += r.nc / 4;
    if ((int)padPos.size() != expectedSlots) { handle->error = "Vision slots mismatch"; return false; }

    struct Seg { bool isImg; int len; int refIdx; };
    std::vector<Seg> segs;
    int cursor = 0, slotCursor = 0;
    for (size_t i = 0; i < refs.size(); ++i) {
        int nslots = refs[i].nc / 4;
        int firstP = padPos[slotCursor];
        if (firstP > cursor) segs.push_back({false, firstP - cursor, -1});
        segs.push_back({true, refs[i].nc, (int)i});
        cursor = firstP + nslots;
        slotCursor += nslots;
    }
    if (cursor < L) segs.push_back({false, L - cursor, -1});

    int textLen = 0, P = 0;
    for (auto& s : segs) { P += s.len; if (!s.isImg) textLen += s.len; }
    std::vector<float> textRows((size_t)textLen * kDim);
    for (int i = 0, dst = 0; i < L; ++i) {
        if (!isPad[i]) {
            memcpy(textRows.data() + (size_t)dst * kDim, textFull.data() + (size_t)i * kDim, kDim * 4);
            ++dst;
        }
    }
    textFull.clear(); textFull.shrink_to_fit();

    DitEngineT dit;
    if (!dit.load(qi21Path, false)) { handle->error = "Failed to load streaming DiT"; return false; }
    std::vector<uint16_t> txtH;
    dit.embedText(textRows.data(), textLen, txtH);
    textRows.clear(); textRows.shrink_to_fit();

    std::vector<std::vector<uint16_t>> condHs(refs.size());
    for (size_t i = 0; i < refs.size(); ++i) dit.embedImage(condLats[i].data(), refs[i].nc, condHs[i]);

    std::vector<uint16_t> prefixH((size_t)P * kDim);
    std::vector<int> f, hp, wp;
    auto addTxt = [&](int st, int cnt) {
        for (int i = 0; i < cnt; ++i) { f.push_back(st + i); hp.push_back(st + i); wp.push_back(st + i); }
    };
    auto addGrid = [&](int fv, int gh, int gw) {
        for (int y = -(gh - gh / 2); y < gh / 2; ++y)
            for (int x = -(gw - gw / 2); x < gw / 2; ++x) { f.push_back(fv); hp.push_back(y); wp.push_back(x); }
    };
    int dst = 0, txtCur = 0, pos = 0;
    int b0s = 0, b0e = 0, b1s = 0, b1e = 0;
    for (auto& s : segs) {
        if (!s.isImg) {
            addTxt(pos, s.len);
            memcpy(prefixH.data() + (size_t)dst * kDim, txtH.data() + (size_t)txtCur * kDim, (size_t)s.len * kDim * 2);
            txtCur += s.len; dst += s.len; pos += s.len;
        } else {
            if (s.refIdx == 0) { b0s = dst; b0e = dst + s.len; }
            else if (s.refIdx == 1) { b1s = dst; b1e = dst + s.len; }
            addGrid(pos, refs[s.refIdx].hc, refs[s.refIdx].wc);
            memcpy(prefixH.data() + (size_t)dst * kDim, condHs[s.refIdx].data(), (size_t)s.len * kDim * 2);
            dst += s.len; pos += std::max(refs[s.refIdx].hc, refs[s.refIdx].wc);
        }
    }
    addGrid(pos, outLatH, outLatW);
    std::vector<float> cosTab, sinTab;
    QwenImage21Diffusion::ropeFromPositions(f, hp, wp, cosTab, sinTab);

    std::vector<std::vector<uint16_t>> pk, pv;
    qi21::StepTimings tmPre;
    if (!dit.runPrefix(prefixH.data(), P, cosTab.data(), sinTab.data(), pk, pv, &tmPre, 0, b0s, b0e, b1s, b1e)) {
        handle->error = "Streaming Edit prefix failed";
        return false;
    }
    if (cb) cb(30);

    std::vector<float> noise((size_t)outN * 64);
    generateGaussianNoise(noise, seed);
    const int numSteps = (handle->useDit4Step && qi21Path.find("4step") != std::string::npos) ? 4 : 2;
    std::vector<float> latents;
    bool ok = dit.denoiseSteps(
        noise.data(), outN,
        cosTab.data() + (size_t)P * 64, sinTab.data() + (size_t)P * 64,
        pk, pv, P, numSteps, handle->useLiteCa, latents,
        [&](int stepIdx, double ms) {
            LOGI("Streaming Edit (backend=%d, liteca=%d) step %d/%d: %.1f ms",
                 handle->backendMode, handle->useLiteCa ? 1 : 0, stepIdx + 1, numSteps, ms);
            if (cb) cb(30 + (stepIdx + 1) * 62 / numSteps);
        });
    dit.unload();
    if (!ok) { handle->error = "Streaming Edit denoise failed"; return false; }

    std::vector<float> nchw((size_t)64 * outN);
    for (int n = 0; n < outN; ++n)
        for (int c = 0; c < 64; ++c) nchw[(size_t)c * outN + n] = latents[(size_t)n * 64 + c];
    std::string decPath = handle->modelDir + "/vae_decoder_tiny.mnn";
    std::unique_ptr<MNN::Express::Module> vae(
        MNN::Express::Module::load({"latent"}, {"image"}, decPath.c_str(), vaeRt, &mcfg));
    if (!vae) { handle->error = "Failed to load vae_decoder_tiny.mnn"; return false; }
    auto latVar = MNN::Express::_Input({1, 64, outLatH, outLatW}, MNN::Express::NCHW, halide_type_of<float>());
    memcpy(latVar->writeMap<float>(), nchw.data(), nchw.size() * 4);
    auto vaeOut = vae->onForward({latVar});
    if (vaeOut.empty()) { handle->error = "Tiny VAE decode failed"; return false; }
    auto img = MNN::Express::_Convert(vaeOut[0], MNN::Express::NCHW);
    if (!QwenImage21Diffusion::saveRGBA(img, outputPng)) { handle->error = "Failed to save output PNG"; return false; }
    if (cb) cb(100);
    return true;
}

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeCreate(JNIEnv* env, jclass, jstring modelDir, jboolean useGpu,
                                                      jboolean textEncoderOnCpu, jboolean vaeOnCpu,
                                                      jint memoryMode, jint threads) {
    std::string dir = toString(env, modelDir);
    auto handle = new Handle;
    handle->modelDir = dir;
    handle->useGpu = (useGpu == JNI_TRUE);
    try {
        // Load MNN Diffusion wrapper if 8B text encoder is present; if only 4B is installed, allow streaming-only mode!
        if (fileExists(dir + "/text_encoder/llm.mnn.weight")) {
            handle->model.reset(Diffusion::createDiffusion(dir, QWEN_IMAGE_21,
                                                           useGpu ? MNN_FORWARD_OPENCL : MNN_FORWARD_CPU, memoryMode, 512,
                                                           512, textEncoderOnCpu, vaeOnCpu, GPU_MEMORY_BUFFER,
                                                           PRECISION_LOW, CFG_MODE_AUTO, threads));
            handle->qwen = static_cast<QwenImage21Diffusion*>(handle->model.get());
            if (!handle->model || !handle->model->load()) {
                LOGE("MNN 8B wrapper load failed (continuing if streaming 4B available)");
                handle->model.reset();
                handle->qwen = nullptr;
            }
        }
    } catch (const std::bad_alloc&) {
        LOGE("out of memory while loading");
        delete handle;
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeSetStreamingConfig(JNIEnv*, jclass, jlong ptr,
                                                                  jint backendMode, jboolean useDitQ8,
                                                                  jboolean useTextEncoder4B,
                                                                  jboolean useDit4Step,
                                                                  jboolean useLiteCa) {
    auto handle = reinterpret_cast<Handle*>(ptr);
    if (!handle) return;
    std::lock_guard<std::mutex> lock(handle->mutex);
    handle->backendMode = (int)backendMode;
    handle->useDitQ8 = (useDitQ8 == JNI_TRUE);
    handle->useTextEncoder4B = (useTextEncoder4B == JNI_TRUE);
    handle->useDit4Step = (useDit4Step == JNI_TRUE);
    handle->useLiteCa = (useLiteCa == JNI_TRUE);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeDetectEnvironment(JNIEnv* env, jclass, jstring qnnLibDir) {
    auto info = qi21::detectDeviceEnvironment(toString(env, qnnLibDir));
    return env->NewStringUTF(info.summary.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeBenchmarkGemm(JNIEnv* env, jclass, jstring qnnLibDir) {
    auto r = qi21::runGemmMicroBenchmark(toString(env, qnnLibDir));
    return env->NewStringUTF(r.summary.c_str());
}

extern "C" JNIEXPORT jint JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeGenerate(JNIEnv* env, jclass, jlong ptr, jstring prompt,
                                                        jstring inputImage, jstring inputImage2, jstring outputPng,
                                                        jint steps, jint seed, jint width, jint height,
                                                        jboolean turbo, jfloat refAreaScale, jboolean tinyVae,
                                                        jboolean dit2Bit, jobject listener) {
    auto handle = reinterpret_cast<Handle*>(ptr);
    if (!handle) return QwenImage21Diffusion::kRuntimeError;
    std::lock_guard<std::mutex> lock(handle->mutex);
    jmethodID onProgress = nullptr;
    if (listener) {
        onProgress = env->GetMethodID(env->GetObjectClass(listener), "onProgress", "(I)V");
    }
    auto cb = [env, listener, onProgress](int p) {
        if (onProgress) env->CallVoidMethod(listener, onProgress, (jint)p);
    };
    bool ok = false;
    try {
        if (handle->qwen) handle->qwen->setTinyVae(tinyVae);
        std::string img1 = toString(env, inputImage);
        std::string img2 = toString(env, inputImage2);

        std::string uc4sAsft = handle->modelDir + "/qwen-image-2.1-uc-lightning-4step-q4.asft";
        std::string q4s4Asft = handle->modelDir + "/qwen-image-2.1-lightning-4step-q4.asft";
        std::string q8Asft = handle->modelDir + "/qwen-image-2.1-dmd2-2step-q8.asft";
        std::string q4Asft = handle->modelDir + "/qwen-image-2.1-dmd2-2step-q4.asft";
        std::string q8Leg  = handle->modelDir + "/dit_dmd2_2step_q8.qi21";
        std::string q4Leg  = handle->modelDir + "/dit_dmd2_2step.qi21";
        std::string q4s4Path = fileExists(uc4sAsft) ? uc4sAsft : (fileExists(q4s4Asft) ? q4s4Asft : "");
        std::string q8Path = fileExists(q8Asft) ? q8Asft : (fileExists(q8Leg) ? q8Leg : "");
        std::string q4Path = fileExists(q4Asft) ? q4Asft : (fileExists(q4Leg) ? q4Leg : "");
        std::string qi21Path;
        if (handle->useDit4Step && !q4s4Path.empty()) qi21Path = q4s4Path;
        else if (handle->useDitQ8 && !q8Path.empty()) qi21Path = q8Path;
        else if (!q4Path.empty()) qi21Path = q4Path;
        else if (!q4s4Path.empty()) qi21Path = q4s4Path;
        else qi21Path = q8Path;

        if (!qi21Path.empty() && img2.empty()) {
            int mode = handle->backendMode;
            if (mode == 0) {
                auto envInfo = qi21::detectDeviceEnvironment(handle->modelDir + "/qnn");
                mode = (int)envInfo.recommended;
                LOGI("AUTO backend resolved to %d (%s)", mode, envInfo.summary.c_str());
            }
            std::string pStr = toString(env, prompt);
            std::string outStr = toString(env, outputPng);
            if (img1.empty()) {
                if (mode == 1) ok = runStreamingDmd2T2IImpl<qi21::CpuQi21Engine>(handle, qi21Path, pStr, outStr, seed, width, height, cb);
                else if (mode == 3) ok = runStreamingDmd2T2IImpl<qi21::VkQi21Engine>(handle, qi21Path, pStr, outStr, seed, width, height, cb);
                else if (mode == 4) ok = runStreamingDmd2T2IImpl<qi21::QnnQi21Engine>(handle, qi21Path, pStr, outStr, seed, width, height, cb);
                else ok = runStreamingDmd2T2IImpl<qi21::Qi21Engine>(handle, qi21Path, pStr, outStr, seed, width, height, cb);
            } else {
                if (mode == 1) ok = runStreamingDmd2EditImpl<qi21::CpuQi21Engine>(handle, qi21Path, pStr, img1, outStr, seed, width, height, cb);
                else if (mode == 3) ok = runStreamingDmd2EditImpl<qi21::VkQi21Engine>(handle, qi21Path, pStr, img1, outStr, seed, width, height, cb);
                else if (mode == 4) ok = runStreamingDmd2EditImpl<qi21::QnnQi21Engine>(handle, qi21Path, pStr, img1, outStr, seed, width, height, cb);
                else ok = runStreamingDmd2EditImpl<qi21::Qi21Engine>(handle, qi21Path, pStr, img1, outStr, seed, width, height, cb);
            }
        } else if (handle->qwen) {
            handle->model->setTurbo(turbo);
            handle->qwen->setDit2Bit(dit2Bit);
            if (width > 0 && height > 0) handle->qwen->setImageSize(width, height);
            handle->qwen->setRefAreaScale(refAreaScale > 0 ? refAreaScale : 1.0);
            if (!img2.empty()) {
                ok = handle->qwen->runEdit(toString(env, prompt), std::vector<std::string>{img1, img2},
                                           toString(env, outputPng), steps, seed, cb);
            } else {
                ok = handle->model->run(toString(env, prompt), toString(env, outputPng), steps, seed, 1.0f, cb, img1);
            }
            handle->errorCode = ok ? 0 : handle->qwen->lastErrorCode();
            handle->error = ok ? "" : handle->qwen->lastError();
        } else {
            handle->errorCode = QwenImage21Diffusion::kModelError;
            handle->error = "No compatible DiT model found";
        }
        if (!ok && handle->errorCode == 0) {
            handle->errorCode = QwenImage21Diffusion::kRuntimeError;
            handle->error = "generation failed";
        }
    } catch (const std::bad_alloc&) {
        handle->errorCode = QwenImage21Diffusion::kOutOfMemory;
        handle->error = "Out of memory (allocation failed)";
    }
    LOGI("generate %s %s", ok ? "ok" : "failed", handle->error.c_str());
    return handle->errorCode;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeLastError(JNIEnv* env, jclass, jlong ptr) {
    auto handle = reinterpret_cast<Handle*>(ptr);
    return env->NewStringUTF(handle ? handle->error.c_str() : "");
}

extern "C" JNIEXPORT jint JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeAvailableMemoryMB(JNIEnv*, jclass) {
    return QwenImage21Diffusion::availableMemoryMB();
}

extern "C" JNIEXPORT void JNICALL
Java_com_scsonic_qwenimage21_QwenImage21_nativeRelease(JNIEnv*, jclass, jlong ptr) {
    auto handle = reinterpret_cast<Handle*>(ptr);
    if (!handle) return;
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        handle->model.reset();
    }
    delete handle;
}
