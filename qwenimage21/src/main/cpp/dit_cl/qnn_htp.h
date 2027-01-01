#pragma once

#include "dit_engine.h"
#include "vk_engine.h"
#include "cpu_engine.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qi21 {

enum class ComputeBackend : int {
    AUTO    = 0,
    CPU     = 1,
    OPENCL  = 2,
    VULKAN  = 3,
    QNN_NPU = 4,
};

struct DeviceEnvInfo {
    bool is_qualcomm = false;
    bool has_cdsp_dev = false;
    bool has_qnn_htp = false;
    bool has_opencl = false;
    bool has_vulkan = false;
    std::string soc_manufacturer;
    std::string soc_model;
    std::string platform;
    std::string opencl_device;
    std::string vulkan_device;
    std::string qnn_status;
    ComputeBackend recommended = ComputeBackend::CPU;
    std::string summary;
};

// Detects SoC vendor (Qualcomm vs non-Qualcomm), Hexagon CDSP / QNN HTP, OpenCL, and Vulkan.
DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir = "");

// Runs a W4A16 MatMul micro-benchmark on Qualcomm Hexagon HTP (NPU) via QAIRT QNN API.
// Uses QNN_DATATYPE_FLOAT_16 activations x QNN_DATATYPE_SFIXED_POINT_8 weights with
// QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK (bitwidth=4, block_size=32).
bool benchmarkGemmQnnHtpW4A16(const std::string& qnnLibDir,
                              const std::vector<uint16_t>& hX,
                              const std::vector<uint8_t>& hWq,
                              const std::vector<uint16_t>& hWsm,
                              int M, int N, int K,
                              int warmup, int iters,
                              double& out_ms, double& out_gflops,
                              std::vector<uint16_t>& out_Y,
                              std::string& out_info);

// Qualcomm NPU (QNN HTP W4A16) Streaming DiT Engine.
// On Qualcomm devices with QNN HTP libs present, accelerates W4A16 MatMul on Hexagon HTP;
// if QNN HTP is unavailable (e.g. non-Qualcomm SoC), automatically falls back to OpenCL -> Vulkan -> CPU.
class QnnQi21Engine {
public:
    QnnQi21Engine() = default;
    ~QnnQi21Engine() { unload(); }
    QnnQi21Engine(const QnnQi21Engine&) = delete;
    QnnQi21Engine& operator=(const QnnQi21Engine&) = delete;

    void setQnnLibDir(const std::string& dir) { qnn_lib_dir_ = dir; }
    bool load(const std::string& qi21_path, bool verbose = true);
    void unload();

    const FileHeader& header() const;
    std::string activeBackendName() const { return active_name_; }

    bool embedText(const float* text_hidden, int L, std::vector<uint16_t>& txt_h_fp16);
    bool embedImage(const float* latents_fp32, int N, std::vector<uint16_t>& img_h_fp16);
    bool runPrefix(const uint16_t* txt_h_fp16, int P,
                   const float* rope_cos, const float* rope_sin,
                   std::vector<std::vector<uint16_t>>& prefix_k,
                   std::vector<std::vector<uint16_t>>& prefix_v,
                   StepTimings* timings = nullptr,
                   int override_layers = 0,
                   int b0s = 0, int b0e = 0, int b1s = 0, int b1e = 0);
    bool runStep(const float* latents_fp32, int N, float sigma,
                 const float* rope_cos, const float* rope_sin,
                 const std::vector<std::vector<uint16_t>>& prefix_k,
                 const std::vector<std::vector<uint16_t>>& prefix_v,
                 int P, std::vector<float>& velocity_fp32,
                 StepTimings* timings = nullptr,
                 int override_layers = 0);
    bool denoiseSteps(const float* noise_fp32, int N,
                      const float* rope_cos_target, const float* rope_sin_target,
                      const std::vector<std::vector<uint16_t>>& prefix_k,
                      const std::vector<std::vector<uint16_t>>& prefix_v,
                      int P, int num_steps, bool use_liteca,
                      std::vector<float>& out_latents_fp32,
                      std::function<void(int, double)> step_cb = nullptr,
                      int override_layers = 0);
    bool denoise2Step(const float* noise_fp32, int N,
                      const float* rope_cos_target, const float* rope_sin_target,
                      const std::vector<std::vector<uint16_t>>& prefix_k,
                      const std::vector<std::vector<uint16_t>>& prefix_v,
                      int P, std::vector<float>& out_latents_fp32,
                      std::function<void(int, double)> step_cb = nullptr,
                      int override_layers = 0);

private:
    std::string qnn_lib_dir_;
    std::string active_name_ = "none";
    ComputeBackend active_ = ComputeBackend::CPU;
    Qi21Engine cl_eng_;
    VkQi21Engine vk_eng_;
    CpuQi21Engine cpu_eng_;
};

}  // namespace qi21
