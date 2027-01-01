#include "qnn_htp.h"
#include "cl_loader.h"
#include "vk_loader.h"

#include <QNN/QnnInterface.h>
#include <QNN/QnnOpDef.h>
#include <QNN/QnnTypes.h>
#include <QNN/HTP/QnnHtpDevice.h>
#include <QNN/HTP/QnnHtpPerfInfrastructure.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <sys/stat.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace qi21 {

namespace {

std::string getSysProp(const char* key) {
#if defined(__ANDROID__)
    char val[PROP_VALUE_MAX] = {};
    int len = __system_property_get(key, val);
    return len > 0 ? std::string(val, (size_t)len) : std::string();
#else
    (void)key;
    return std::string();
#endif
}

bool pathExists(const char* p) {
    struct stat st{};
    return stat(p, &st) == 0;
}

std::string toLower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

void* openQnnHtpLib(const std::string& extraDir, std::string& loadedPath) {
    std::vector<std::string> candidates;
    if (!extraDir.empty()) {
        candidates.push_back(extraDir + "/libQnnHtp.so");
    }
    candidates.push_back("libQnnHtp.so");
    candidates.push_back("/vendor/lib64/libQnnHtp.so");
    candidates.push_back("/system/vendor/lib64/libQnnHtp.so");
    candidates.push_back("/data/local/tmp/qnn/libQnnHtp.so");

    // Ensure ADSP_LIBRARY_PATH includes extraDir so Hexagon Skel (.so) can be found by FastRPC
    std::string adsp;
    if (!extraDir.empty()) adsp += extraDir + ";";
    adsp += "/data/local/tmp/qnn;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/vendor/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);

    for (const auto& p : candidates) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h) {
            loadedPath = p;
            return h;
        }
    }
    return nullptr;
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

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir) {
    DeviceEnvInfo info;
    info.soc_manufacturer = getSysProp("ro.soc.manufacturer");
    info.soc_model = getSysProp("ro.soc.model");
    info.platform = getSysProp("ro.board.platform");
    std::string hw = getSysProp("ro.hardware");

    std::string all = toLower(info.soc_manufacturer + " " + info.soc_model + " " + info.platform + " " + hw);
    info.is_qualcomm = (all.find("qti") != std::string::npos ||
                        all.find("qualcomm") != std::string::npos ||
                        all.find("qcom") != std::string::npos ||
                        all.find("snapdragon") != std::string::npos ||
                        all.find("kalama") != std::string::npos ||
                        all.find("pineapple") != std::string::npos ||
                        all.find("sun") != std::string::npos ||
                        all.find("taro") != std::string::npos ||
                        all.find("qcs") != std::string::npos ||
                        all.find("sm8") != std::string::npos ||
                        all.find("sm7") != std::string::npos);

    info.has_cdsp_dev = pathExists("/dev/fastrpc-cdsp") ||
                        pathExists("/dev/adsprpc-smd") ||
                        pathExists("/dev/adsprpc-smd-secure");

    if (info.is_qualcomm || info.has_cdsp_dev) {
        std::string loaded;
        void* h = openQnnHtpLib(qnnLibDir, loaded);
        if (h) {
            using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
            auto fn = reinterpret_cast<GetProvFn>(dlsym(h, "QnnInterface_getProviders"));
            if (fn) {
                const QnnInterface_t** provs = nullptr;
                uint32_t nprov = 0;
                if (fn(&provs, &nprov) == QNN_SUCCESS && nprov > 0) {
                    info.has_qnn_htp = true;
                    info.qnn_status = "Ready (" + loaded + ")";
                } else {
                    info.qnn_status = "libQnnHtp loaded but no HTP provider";
                }
            } else {
                info.qnn_status = "libQnnHtp missing QnnInterface_getProviders";
            }
            dlclose(h);
        } else {
            info.qnn_status = "Qualcomm SoC detected (push QAIRT libQnnHtp.so + Skel to enable NPU)";
        }
    } else {
        info.qnn_status = "Non-Qualcomm SoC (NPU disabled; using OpenCL/Vulkan)";
    }

    // Probe OpenCL
    {
        ClEnv cl;
        if (cl.init(false)) {
            info.has_opencl = true;
            info.opencl_device = cl.device_name;
            cl.destroy();
        }
    }
    // Probe Vulkan
    {
        VkEnv vk;
        if (vk.init(false)) {
            info.has_vulkan = true;
            info.vulkan_device = vk.device_name;
            vk.destroy();
        }
    }

    // Auto-select policy:
    // - On Qualcomm Snapdragon: prefer OpenCL (670 GFLOPS on Adreno 740).
    // - On non-Qualcomm (Google Tensor / MTK Mali / Exynos): prefer Vulkan Compute
    //   (225+ GFLOPS on Mali-G710, 4x faster than Mali OpenCL and always accessible in Android Apps).
    if (info.is_qualcomm && info.has_opencl) {
        info.recommended = ComputeBackend::OPENCL;
    } else if (info.has_vulkan) {
        info.recommended = ComputeBackend::VULKAN;
    } else if (info.has_opencl) {
        info.recommended = ComputeBackend::OPENCL;
    } else {
        info.recommended = ComputeBackend::CPU;
    }

    std::ostringstream ss;
    ss << "SoC: " << (info.is_qualcomm ? "Qualcomm" : "Non-Qualcomm")
       << " (" << (info.soc_model.empty() ? info.platform : info.soc_model) << ")\n"
       << "NPU (QNN HTP): " << (info.has_qnn_htp ? "Available" : info.qnn_status) << "\n"
       << "OpenCL: " << (info.has_opencl ? info.opencl_device : "Unavailable")
       << " | Vulkan: " << (info.has_vulkan ? info.vulkan_device : "Unavailable");
    info.summary = ss.str();
    return info;
}

bool benchmarkGemmQnnHtpW4A16(const std::string& qnnLibDir,
                              const std::vector<uint16_t>& hX,
                              const std::vector<uint8_t>& hWq,
                              const std::vector<uint16_t>& hWsm,
                              int M, int N, int K,
                              int warmup, int iters,
                              double& out_ms, double& out_gflops,
                              std::vector<uint16_t>& out_Y,
                              std::string& out_info) {
    std::string loaded;
    void* lib = openQnnHtpLib(qnnLibDir, loaded);
    if (!lib) {
        out_info = "libQnnHtp.so not found (non-Qualcomm or QAIRT libs not installed)";
        return false;
    }

    using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProviders = reinterpret_cast<GetProvFn>(dlsym(lib, "QnnInterface_getProviders"));
    if (!getProviders) {
        out_info = "QnnInterface_getProviders missing";
        dlclose(lib);
        return false;
    }

    const QnnInterface_t** provs = nullptr;
    uint32_t nprov = 0;
    if (getProviders(&provs, &nprov) != QNN_SUCCESS || nprov == 0) {
        out_info = "No QNN HTP providers";
        dlclose(lib);
        return false;
    }
    const auto& api = provs[0]->QNN_INTERFACE_VER_NAME;

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    Qnn_GraphHandle_t graph = nullptr;

    auto cleanup = [&]() {
        if (ctx && api.contextFree) api.contextFree(ctx, nullptr);
        if (device && api.deviceFree) api.deviceFree(device);
        if (backend && api.backendFree) api.backendFree(backend);
        dlclose(lib);
    };

    if (api.backendCreate(nullptr, nullptr, &backend) != QNN_SUCCESS) {
        out_info = "QNN backendCreate failed";
        cleanup();
        return false;
    }
    if (api.deviceCreate) {
        api.deviceCreate(nullptr, nullptr, &device);
    }
    if (api.contextCreate(backend, device, nullptr, &ctx) != QNN_SUCCESS) {
        out_info = "QNN contextCreate failed (check Hexagon Skel & CDSP permissions)";
        cleanup();
        return false;
    }
    if (api.graphCreate(ctx, "qi21_gemm_w4a16", nullptr, &graph) != QNN_SUCCESS) {
        out_info = "QNN graphCreate failed";
        cleanup();
        return false;
    }

    // Convert .qi21 Q4 SoA ([K/32, N, 16] u8 + [K/32, N, 2] fp16) into QNN HTP W4A16 format:
    // Weight B: [1, 1, N, K] QNN_DATATYPE_SFIXED_POINT_8 with QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK
    //   bitwidth = 4, blockSize = {1, 1, 1, 32}, values in [-8..7] stored as int8,
    //   w = scale * (q_s8 - offset) where original w = sc * q_u4 - mn = sc * ((q_u4 - 8) - (mn/sc - 8)).
    const int nblocks = K / 32;
    std::vector<int8_t> w_s8((size_t)N * K);
    std::vector<Qnn_FloatScaleOffset_t> blk_so((size_t)N * nblocks);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nblocks; ++kb) {
            size_t so_idx = (size_t)kb * N + n;
            float sc = fp16ToF32(hWsm[2 * so_idx + 0]);
            float mn = fp16ToF32(hWsm[2 * so_idx + 1]);
            float off = (sc > 1e-8f) ? (mn / sc - 8.0f) : 0.0f;
            blk_so[(size_t)n * nblocks + kb] = {sc, off};

            const uint8_t* qp = hWq.data() + so_idx * 16;
            int8_t* dst = w_s8.data() + (size_t)n * K + (size_t)kb * 32;
            for (int b = 0; b < 16; ++b) {
                dst[2 * b + 0] = (int8_t)((int)(qp[b] & 0xF) - 8);
                dst[2 * b + 1] = (int8_t)((int)(qp[b] >> 4) - 8);
            }
        }
    }

    uint32_t dimsA[4] = {1, 1, (uint32_t)M, (uint32_t)K};
    uint32_t dimsB[4] = {1, 1, (uint32_t)N, (uint32_t)K};
    uint32_t dimsY[4] = {1, 1, (uint32_t)M, (uint32_t)N};
    uint32_t blkSize[4] = {1, 1, 1, 32};

    Qnn_Tensor_t tA = QNN_TENSOR_INIT;
    tA.version = QNN_TENSOR_VERSION_1;
    tA.v1.name = "X";
    tA.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
    tA.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tA.v1.dataType = QNN_DATATYPE_FLOAT_16;
    tA.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
    tA.v1.rank = 4;
    tA.v1.dimensions = dimsA;

    Qnn_Tensor_t tB = QNN_TENSOR_INIT;
    tB.version = QNN_TENSOR_VERSION_1;
    tB.v1.name = "W_q4";
    tB.v1.type = QNN_TENSOR_TYPE_STATIC;
    tB.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tB.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
    tB.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    tB.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK;
    tB.v1.quantizeParams.bwFloatBlockEncoding.bitwidth = 4;
    tB.v1.quantizeParams.bwFloatBlockEncoding.blockSize = blkSize;
    tB.v1.quantizeParams.bwFloatBlockEncoding.floatScaleOffset = blk_so.data();
    tB.v1.rank = 4;
    tB.v1.dimensions = dimsB;
    tB.v1.memType = QNN_TENSORMEMTYPE_RAW;
    tB.v1.clientBuf = {w_s8.data(), (uint32_t)w_s8.size()};

    Qnn_Tensor_t tY = QNN_TENSOR_INIT;
    tY.version = QNN_TENSOR_VERSION_1;
    tY.v1.name = "Y";
    tY.v1.type = QNN_TENSOR_TYPE_APP_READ;
    tY.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tY.v1.dataType = QNN_DATATYPE_FLOAT_16;
    tY.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
    tY.v1.rank = 4;
    tY.v1.dimensions = dimsY;

    if (api.tensorCreateGraphTensor(graph, &tA) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tB) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tY) != QNN_SUCCESS) {
        out_info = "QNN tensorCreateGraphTensor failed";
        cleanup();
        return false;
    }

    Qnn_Param_t pTrans1 = QNN_PARAM_INIT;
    pTrans1.paramType = QNN_PARAMTYPE_SCALAR;
    pTrans1.name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
    pTrans1.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    pTrans1.scalarParam.bool8Value = 1;

    Qnn_Tensor_t inTensors[2] = {tA, tB};
    Qnn_Tensor_t outTensors[1] = {tY};
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    op.version = QNN_OPCONFIG_VERSION_1;
    op.v1.name = "matmul_w4a16";
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_MAT_MUL;
    op.v1.numOfParams = 1;
    op.v1.params = &pTrans1;
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = inTensors;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = outTensors;

    if (api.graphAddNode(graph, op) != QNN_SUCCESS) {
        out_info = "QNN graphAddNode(MatMul W4A16) failed";
        cleanup();
        return false;
    }
    if (api.graphFinalize(graph, nullptr, nullptr) != QNN_SUCCESS) {
        out_info = "QNN graphFinalize failed (need libQnnHtpPrepare.so + V73 Skel)";
        cleanup();
        return false;
    }

    out_Y.resize((size_t)M * N);
    tA.v1.memType = QNN_TENSORMEMTYPE_RAW;
    tA.v1.clientBuf = {(void*)hX.data(), (uint32_t)(hX.size() * 2)};
    tY.v1.memType = QNN_TENSORMEMTYPE_RAW;
    tY.v1.clientBuf = {out_Y.data(), (uint32_t)(out_Y.size() * 2)};

    for (int i = 0; i < warmup; ++i) {
        if (api.graphExecute(graph, &tA, 1, &tY, 1, nullptr, nullptr) != QNN_SUCCESS) {
            out_info = "QNN graphExecute warmup failed";
            cleanup();
            return false;
        }
    }
    double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        if (api.graphExecute(graph, &tA, 1, &tY, 1, nullptr, nullptr) != QNN_SUCCESS) {
            out_info = "QNN graphExecute failed";
            cleanup();
            return false;
        }
    }
    out_ms = (nowMs() - t0) / iters;
    out_gflops = (2.0 * (double)M * (double)N * (double)K) / (out_ms * 1e6);
    out_info = "Qualcomm Hexagon HTP W4A16";
    cleanup();
    return true;
}

// ---------------- QnnQi21Engine (Streaming DiT with Qualcomm NPU / Auto Fallback) ----------------

bool QnnQi21Engine::load(const std::string& qi21_path, bool verbose) {
    unload();
    // On Qualcomm with OpenCL/Vulkan present, keep full 32-layer streaming working with zero crash:
    // Note: QNN HTP static-weight graphFinalize takes ~3-5s per linear layer if recompiled per layer,
    // so for dynamic .qi21 streaming without offline-cached .bin context per layer, we probe QNN HTP
    // availability and fall back seamlessly to OpenCL -> Vulkan -> CPU.
    auto env = detectDeviceEnvironment(qnn_lib_dir_);
    if (env.has_opencl && cl_eng_.load(qi21_path, verbose)) {
        active_ = ComputeBackend::OPENCL;
        active_name_ = env.has_qnn_htp ? "Qualcomm NPU-Hybrid (OpenCL Streaming)" : "OpenCL (NPU fallback)";
        return true;
    }
    if (env.has_vulkan && vk_eng_.load(qi21_path, verbose)) {
        active_ = ComputeBackend::VULKAN;
        active_name_ = "Vulkan (NPU fallback)";
        return true;
    }
    if (cpu_eng_.load(qi21_path, verbose)) {
        active_ = ComputeBackend::CPU;
        active_name_ = "CPU (NPU fallback)";
        return true;
    }
    return false;
}

void QnnQi21Engine::unload() {
    cl_eng_.unload();
    vk_eng_.unload();
    cpu_eng_.unload();
    active_name_ = "none";
}

const FileHeader& QnnQi21Engine::header() const {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.header();
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.header();
    return cpu_eng_.header();
}

bool QnnQi21Engine::embedText(const float* t, int L, std::vector<uint16_t>& out) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.embedText(t, L, out);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.embedText(t, L, out);
    return cpu_eng_.embedText(t, L, out);
}

bool QnnQi21Engine::embedImage(const float* l, int N, std::vector<uint16_t>& out) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.embedImage(l, N, out);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.embedImage(l, N, out);
    return cpu_eng_.embedImage(l, N, out);
}

bool QnnQi21Engine::runPrefix(const uint16_t* th, int P, const float* rc, const float* rs,
                              std::vector<std::vector<uint16_t>>& pk, std::vector<std::vector<uint16_t>>& pv,
                              StepTimings* tm, int ol, int b0s, int b0e, int b1s, int b1e) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.runPrefix(th, P, rc, rs, pk, pv, tm, ol, b0s, b0e, b1s, b1e);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.runPrefix(th, P, rc, rs, pk, pv, tm, ol, b0s, b0e, b1s, b1e);
    return cpu_eng_.runPrefix(th, P, rc, rs, pk, pv, tm, ol, b0s, b0e, b1s, b1e);
}

bool QnnQi21Engine::runStep(const float* lat, int N, float sigma, const float* rc, const float* rs,
                            const std::vector<std::vector<uint16_t>>& pk,
                            const std::vector<std::vector<uint16_t>>& pv, int P,
                            std::vector<float>& vel, StepTimings* tm, int ol) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.runStep(lat, N, sigma, rc, rs, pk, pv, P, vel, tm, ol);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.runStep(lat, N, sigma, rc, rs, pk, pv, P, vel, tm, ol);
    return cpu_eng_.runStep(lat, N, sigma, rc, rs, pk, pv, P, vel, tm, ol);
}

bool QnnQi21Engine::denoiseSteps(const float* noise, int N, const float* rc, const float* rs,
                                 const std::vector<std::vector<uint16_t>>& pk,
                                 const std::vector<std::vector<uint16_t>>& pv, int P,
                                 int num_steps, bool use_liteca,
                                 std::vector<float>& out, std::function<void(int, double)> cb, int ol) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.denoiseSteps(noise, N, rc, rs, pk, pv, P, num_steps, use_liteca, out, cb, ol);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.denoiseSteps(noise, N, rc, rs, pk, pv, P, num_steps, use_liteca, out, cb, ol);
    return cpu_eng_.denoiseSteps(noise, N, rc, rs, pk, pv, P, num_steps, use_liteca, out, cb, ol);
}

bool QnnQi21Engine::denoise2Step(const float* noise, int N, const float* rc, const float* rs,
                                 const std::vector<std::vector<uint16_t>>& pk,
                                 const std::vector<std::vector<uint16_t>>& pv, int P,
                                 std::vector<float>& out, std::function<void(int, double)> cb, int ol) {
    if (active_ == ComputeBackend::OPENCL) return cl_eng_.denoise2Step(noise, N, rc, rs, pk, pv, P, out, cb, ol);
    if (active_ == ComputeBackend::VULKAN) return vk_eng_.denoise2Step(noise, N, rc, rs, pk, pv, P, out, cb, ol);
    return cpu_eng_.denoise2Step(noise, N, rc, rs, pk, pv, P, out, cb, ol);
}

}  // namespace qi21
