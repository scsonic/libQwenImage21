#pragma once

#include <string>

namespace qi21 {

struct GemmBenchResult {
    bool cpu_ok = false;
    bool opencl_ok = false;
    bool vulkan_ok = false;
    bool npu_ok = false;
    std::string opencl_device;
    std::string vulkan_device;
    std::string npu_info;
    double cpu_ms = 0.0, cpu_gflops = 0.0;
    double opencl_ms = 0.0, opencl_gflops = 0.0;
    double vulkan_ms = 0.0, vulkan_gflops = 0.0;
    double npu_ms = 0.0, npu_gflops = 0.0;
    double cos_vk = 0.0;
    double cos_npu = 0.0;
    double cos_cpu = 0.0;
    std::string summary;
};

// Runs identical W4A16 GEMM (M=256, N=4096, K=4096) across CPU, OpenCL, Vulkan, and Qualcomm NPU (QNN HTP).
GemmBenchResult runGemmMicroBenchmark(const std::string& qnnLibDir = "");

}  // namespace qi21
