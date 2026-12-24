// JNI bridge for com.scsonic.qwenimage21.QwenImage21 -> MNN QwenImage21Diffusion + native OpenCL Streaming DiT.
#include <jni.h>
#include <android/log.h>
#include <sys/stat.h>
#include <cmath>
#include <cstring>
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

using namespace MNN::DIFFUSION;

#define LOG_TAG "QwenImage21"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {
struct Handle {
    std::string modelDir;
    bool useGpu = true;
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

bool runStreamingDmd2T2I(Handle* handle, const std::string& qi21Path, const std::string& prompt,
                         const std::string& outputPng, int seed, int width, int height,
                         std::function<void(int)> cb) {
    int w = std::max(32, ((width > 0 ? width : 512) / 32) * 32);
    int h = std::max(32, ((height > 0 ? height : 512) / 32) * 32);
    int latW = w / 16, latH = h / 16, N = latW * latH;
    handle->qwen->setImageSize(w, h);

    // 1. Encode prompt with MNN Qwen3-VL-8B (unloads automatically after forward)
    if (cb) cb(2);
    auto textHidden = handle->qwen->encodePrompt(prompt);
    if (textHidden.get() == nullptr) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Text encoder failed";
        return false;
    }
    auto info = textHidden->getInfo();
    int L = info->dim[1];
    std::vector<float> textHost((size_t)L * 4096);
    memcpy(textHost.data(), textHidden->readMap<float>(), textHost.size() * sizeof(float));
    textHidden = nullptr;
    if (cb) cb(15);

    // 2. Run native OpenCL Layer-by-Layer Streaming DiT (DMD2 2-step, ~746 MiB peak RSS)
    qi21::Qi21Engine dit;
    if (!dit.load(qi21Path, false)) {
        handle->errorCode = QwenImage21Diffusion::kModelError;
        handle->error = "Failed to load OpenCL streaming DiT: " + qi21Path;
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
    LOGI("Streaming DMD2 prefix P=%d: %.1f ms (peak RSS %.0f MiB)", L, tmPre.total_ms, tmPre.peak_rss_mb);
    if (cb) cb(25);

    std::vector<float> noise((size_t)N * 64);
    generateGaussianNoise(noise, seed);

    std::vector<float> latents;
    bool ok = dit.denoise2Step(
        noise.data(), N,
        cosTab.data() + (size_t)L * 64, sinTab.data() + (size_t)L * 64,
        pk, pv, L, latents,
        [&](int stepIdx, double ms) {
            LOGI("Streaming DMD2 step %d/2: %.1f ms", stepIdx + 1, ms);
            if (cb) cb(stepIdx == 0 ? 60 : 90);
        });
    dit.unload();
    if (!ok) {
        handle->errorCode = QwenImage21Diffusion::kRuntimeError;
        handle->error = "Streaming DiT 2-step denoise failed";
        return false;
    }

    // 3. Decode latents [N, 64] -> [1, 64, latH, latW] with Tiny VAE directly (supports ANY resolution!)
    std::vector<float> nchw((size_t)64 * N);
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < 64; ++c) nchw[(size_t)c * N + n] = latents[(size_t)n * 64 + c];
    }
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

bool runStreamingDmd2Edit(Handle* handle, const std::string& qi21Path, const std::string& prompt,
                          const std::string& inputImage, const std::string& outputPng,
                          int seed, int side, std::function<void(int)> cb) {
    using namespace CV;
    constexpr int kDim = 4096;
    constexpr int kDropIdx = 14;
    constexpr int kImagePadId = 151655;
    const char* kSysPrompt = "Comprehend and analyze the provided prompt.";
    const char* kTeOut = "/Add_182_output_0";

    auto src = imread(inputImage);
    if (!src.get() || !src->getInfo()) {
        handle->errorCode = QwenImage21Diffusion::kModelError;
        handle->error = "Cannot read input image: " + inputImage;
        return false;
    }
    int srcH = src->getInfo()->dim[0], srcW = src->getInfo()->dim[1];
    int s = side > 0 ? side : 384;
    double ar = (double)srcW / srcH;
    double fw = std::sqrt((double)s * s * ar);
    int w = std::max(32, (int)std::lround(fw / 32.0) * 32);
    int h = std::max(32, (int)std::lround(fw / ar / 32.0) * 32);
    int latW = w / 16, latH = h / 16, N = latW * latH;

    auto bgr = resize(src, {w, h}, 0, 0, INTER_CUBIC);
    bgr.fix(MNN::Express::VARP::CONSTANT);
    auto rgb = cvtColor(bgr, COLOR_BGR2RGB);
    rgb.fix(MNN::Express::VARP::CONSTANT);

    if (cb) cb(2);
    std::string cfg = handle->modelDir + "/text_encoder/te_vl_config.json";
    std::shared_ptr<MNN::Transformer::Llm> te(MNN::Transformer::Llm::createLLM(cfg), MNN::Transformer::Llm::destroy);
    if (!te) { handle->error = "Cannot create VL encoder"; return false; }
    te->set_config("{\"backend_type\":\"cpu\",\"thread_num\":4}");
    if (!te->load()) { handle->error = "VL encoder load failed"; return false; }

    MNN::Transformer::MultimodalPrompt mp;
    mp.images["cond1"] = MNN::Transformer::PromptImagePart{bgr, w, h};
    mp.prompt_template = std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n<|im_start|>user\n" +
                         "<image1><img>cond1</img>" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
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
        int idx = te->getOutputIndex(kTeOut);
        auto hidden = MNN::Express::_Convert(outs[idx], MNN::Express::NCHW);
        int T = hidden->getInfo()->dim[1];
        L = T - kDropIdx;
        textFull.resize((size_t)L * kDim);
        memcpy(textFull.data(), hidden->readMap<float>() + (size_t)kDropIdx * kDim, textFull.size() * 4);
        isPad.resize(L);
        for (int i = 0; i < L; ++i) isPad[i] = (ids[kDropIdx + i] == kImagePadId);
        outs.clear();
        te->reset();
    }
    te.reset();
    if (cb) cb(12);

    // Tiny VAE encode reference image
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

    std::vector<float> condLat((size_t)N * 64);
    {
        std::string encPath = handle->modelDir + "/vae_encoder_tiny.mnn";
        std::unique_ptr<MNN::Express::Module> enc(
            MNN::Express::Module::load({"image"}, {"latent"}, encPath.c_str(), vaeRt, &mcfg));
        if (!enc) { handle->error = "Failed to load vae_encoder_tiny.mnn"; return false; }
        const uint8_t* sp = rgb->readMap<uint8_t>();
        std::vector<float> rgba((size_t)4 * h * w);
        for (int i = 0; i < h * w; ++i) {
            for (int c = 0; c < 3; ++c) rgba[(size_t)c * h * w + i] = sp[i * 3 + c] / 127.5f - 1.0f;
            rgba[(size_t)3 * h * w + i] = 1.0f;
        }
        auto inVar = MNN::Express::_Input({1, 4, h, w}, MNN::Express::NCHW, halide_type_of<float>());
        memcpy(inVar->writeMap<float>(), rgba.data(), rgba.size() * 4);
        auto out = enc->onForward({inVar});
        if (out.empty()) { handle->error = "Tiny VAE encode failed"; return false; }
        auto lat = MNN::Express::_Convert(out[0], MNN::Express::NCHW);
        const float* lp = lat->readMap<float>();
        for (int c = 0; c < 64; ++c)
            for (int n = 0; n < N; ++n) condLat[(size_t)n * 64 + c] = lp[(size_t)c * N + n];
    }
    if (cb) cb(15);

    int firstPad = -1, nSlots = 0;
    for (int i = 0; i < L; ++i) if (isPad[i]) { if (firstPad < 0) firstPad = i; ++nSlots; }
    if (nSlots * 4 != N) { handle->error = "Vision slots mismatch"; return false; }
    int t1 = firstPad, t2 = L - firstPad - nSlots, textLen = t1 + t2, P = t1 + N + t2;
    std::vector<float> textRows((size_t)textLen * kDim);
    for (int i = 0, dst = 0; i < L; ++i) {
        if (!isPad[i]) {
            memcpy(textRows.data() + (size_t)dst * kDim, textFull.data() + (size_t)i * kDim, kDim * 4);
            ++dst;
        }
    }
    textFull.clear(); textFull.shrink_to_fit();

    qi21::Qi21Engine dit;
    if (!dit.load(qi21Path, false)) { handle->error = "Failed to load streaming DiT"; return false; }
    std::vector<uint16_t> txtH, condH;
    dit.embedText(textRows.data(), textLen, txtH);
    dit.embedImage(condLat.data(), N, condH);
    textRows.clear(); textRows.shrink_to_fit();

    std::vector<uint16_t> prefixH((size_t)P * kDim);
    memcpy(prefixH.data(), txtH.data(), (size_t)t1 * kDim * 2);
    memcpy(prefixH.data() + (size_t)t1 * kDim, condH.data(), (size_t)N * kDim * 2);
    memcpy(prefixH.data() + (size_t)(t1 + N) * kDim, txtH.data() + (size_t)t1 * kDim, (size_t)t2 * kDim * 2);

    std::vector<int> f, hp, wp;
    auto addTxt = [&](int start, int cnt) {
        for (int i = 0; i < cnt; ++i) { f.push_back(start + i); hp.push_back(start + i); wp.push_back(start + i); }
    };
    auto addGrid = [&](int fv, int gh, int gw) {
        for (int y = -(gh - gh / 2); y < gh / 2; ++y)
            for (int x = -(gw - gw / 2); x < gw / 2; ++x) { f.push_back(fv); hp.push_back(y); wp.push_back(x); }
    };
    int pos = 0;
    addTxt(pos, t1); pos += t1;
    addGrid(pos, latH, latW); pos += std::max(latH, latW);
    addTxt(pos, t2); pos += t2;
    addGrid(pos, latH, latW);
    std::vector<float> cosTab, sinTab;
    QwenImage21Diffusion::ropeFromPositions(f, hp, wp, cosTab, sinTab);

    std::vector<std::vector<uint16_t>> pk, pv;
    qi21::StepTimings tmPre;
    if (!dit.runPrefix(prefixH.data(), P, cosTab.data(), sinTab.data(), pk, pv, &tmPre, 0, t1, t1 + N, 0, 0)) {
        handle->error = "Streaming Edit prefix failed";
        return false;
    }
    LOGI("Streaming DMD2 Edit prefix P=%d: %.1f ms", P, tmPre.total_ms);
    if (cb) cb(30);

    std::vector<float> noise((size_t)N * 64);
    generateGaussianNoise(noise, seed);
    std::vector<float> latents;
    bool ok = dit.denoise2Step(
        noise.data(), N,
        cosTab.data() + (size_t)P * 64, sinTab.data() + (size_t)P * 64,
        pk, pv, P, latents,
        [&](int stepIdx, double ms) {
            LOGI("Streaming DMD2 Edit step %d/2: %.1f ms", stepIdx + 1, ms);
            if (cb) cb(stepIdx == 0 ? 62 : 92);
        });
    dit.unload();
    if (!ok) { handle->error = "Streaming Edit denoise failed"; return false; }

    std::vector<float> nchw((size_t)64 * N);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < 64; ++c) nchw[(size_t)c * N + n] = latents[(size_t)n * 64 + c];
    std::string decPath = handle->modelDir + "/vae_decoder_tiny.mnn";
    std::unique_ptr<MNN::Express::Module> vae(
        MNN::Express::Module::load({"latent"}, {"image"}, decPath.c_str(), vaeRt, &mcfg));
    if (!vae) { handle->error = "Failed to load vae_decoder_tiny.mnn"; return false; }
    auto latVar = MNN::Express::_Input({1, 64, latH, latW}, MNN::Express::NCHW, halide_type_of<float>());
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
        handle->model.reset(Diffusion::createDiffusion(dir, QWEN_IMAGE_21,
                                                       useGpu ? MNN_FORWARD_OPENCL : MNN_FORWARD_CPU, memoryMode, 512,
                                                       512, textEncoderOnCpu, vaeOnCpu, GPU_MEMORY_BUFFER,
                                                       PRECISION_LOW, CFG_MODE_AUTO, threads));
        handle->qwen = static_cast<QwenImage21Diffusion*>(handle->model.get());
        if (!handle->model || !handle->model->load()) {
            LOGE("failed to load Qwen-Image-2.1 from %s", dir.c_str());
            delete handle;
            return 0;
        }
    } catch (const std::bad_alloc&) {
        LOGE("out of memory while loading");
        delete handle;
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

// Returns QwenImage21Diffusion::ErrorCode (0 = ok); the message is available from nativeLastError.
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
        handle->qwen->setTinyVae(tinyVae);
        std::string img1 = toString(env, inputImage);
        std::string img2 = toString(env, inputImage2);
        std::string qi21Path = handle->modelDir + "/dit_dmd2_2step.qi21";

        if (handle->useGpu && img1.empty() && img2.empty() && fileExists(qi21Path)) {
            LOGI("Using native OpenCL Layer-by-Layer Streaming DMD2 2-step engine (T2I: %s)", qi21Path.c_str());
            ok = runStreamingDmd2T2I(handle, qi21Path, toString(env, prompt), toString(env, outputPng),
                                     seed, width, height, cb);
        } else if (handle->useGpu && !img1.empty() && img2.empty() && fileExists(qi21Path)) {
            LOGI("Using native OpenCL Layer-by-Layer Streaming DMD2 2-step engine (Edit: %s)", qi21Path.c_str());
            ok = runStreamingDmd2Edit(handle, qi21Path, toString(env, prompt), img1, toString(env, outputPng),
                                      seed, width, cb);
        } else {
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
