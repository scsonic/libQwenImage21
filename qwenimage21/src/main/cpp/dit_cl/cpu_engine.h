#pragma once

#include "dit_engine.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qi21 {

// Standalone multi-threaded ARM64 CPU Layer-by-Layer Streaming DiT Engine.
// Reads the EXACT same .qi21 (v1 Q4 W4A16 and v2 Q8 W8A16) files with pread + posix_fadvise.
class CpuQi21Engine {
public:
    CpuQi21Engine() = default;
    ~CpuQi21Engine() { unload(); }
    CpuQi21Engine(const CpuQi21Engine&) = delete;
    CpuQi21Engine& operator=(const CpuQi21Engine&) = delete;

    bool load(const std::string& qi21_path, bool verbose = true);
    void unload();

    const FileHeader& header() const { return hdr_; }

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
                 int P,
                 std::vector<float>& velocity_fp32,
                 StepTimings* timings = nullptr,
                 int override_layers = 0,
                 LiteCaTailCache* tail_cache = nullptr);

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
                      int P,
                      std::vector<float>& out_latents_fp32,
                      std::function<void(int, double)> step_cb = nullptr,
                      int override_layers = 0);

    // Public W4A16 CPU GEMM helper (also used by GEMM micro-benchmark)
    static void gemmQ4W4A16Cpu(const uint16_t* X, const uint8_t* Wq, const uint16_t* Wsm,
                               uint16_t* Y, int M, int N, int K, int num_threads = 4);
    static void gemmQ8W8A16Cpu(const uint16_t* X, const uint8_t* Wq, const uint16_t* Wsm,
                               uint16_t* Y, int M, int N, int K, int num_threads = 4);

private:
    bool computeTimestepMod(float sigma,
                            std::vector<float>& scale1, std::vector<float>& gate1,
                            std::vector<float>& scale2, std::vector<float>& gate2,
                            std::vector<float>& scale_out);
    bool loadLayer(int layer_idx, std::vector<uint8_t>& blob, double& io_ms);
    void runQLinear(const uint16_t* X, const uint8_t* blob, uint64_t q_off, uint64_t sm_off,
                    uint16_t* Y, int M, int N, int K);
    void runFp16Linear(const uint16_t* X, const uint16_t* W, uint16_t* Y, int M, int N, int K, bool add);
    void runLoRABranch(const uint16_t* X, const uint8_t* blob, uint64_t la_off, uint64_t lb_off,
                       uint16_t* Y, int M, int N, int K);

    int fd_ = -1;
    int threads_ = 4;
    FileHeader hdr_{};
    std::vector<uint16_t> img_in_w_;
    std::vector<uint16_t> proj_out_w_;
    std::vector<uint8_t> layer_buf_;
    std::vector<uint16_t> lora_tmp_;
};

}  // namespace qi21
