#include "vk_engine.h"
#include "vk_shaders_spv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace qi21 {

namespace {

inline float fp16ToFp32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while ((m & 0x400) == 0) { m <<= 1; e--; } m &= 0x3FF; f = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}

inline uint16_t fp32ToFp16(float x) {
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000;
    int32_t e = (int32_t)((f >> 23) & 0xFF) - 127 + 15;
    uint32_t m = f & 0x7FFFFF;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000) >> 13));
    } else if (e >= 31) return (uint16_t)(s | 0x7C00);
    return (uint16_t)(s | (e << 10) | ((m + 0x1000) >> 13));
}

bool preadExact(int fd, void* dst, size_t bytes, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, off + static_cast<off_t>(done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

void matvecFp16Cpu(const float* x, const uint16_t* w, float* y, int N, int K) {
    for (int n = 0; n < N; ++n) {
        const uint16_t* wp = w + (size_t)n * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += x[k] * fp16ToFp32(wp[k]);
        y[n] = acc;
    }
}

uint32_t ceilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

constexpr VkBufferUsageFlags kStorageRW =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
constexpr VkMemoryPropertyFlags kDevLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kHostCoherent =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

}  // namespace

bool VkQi21Engine::buildPipelines() {
    using namespace qi21_vk;
    bool ok = vk_.createPipe(kSpv_gemm_q4, kSpv_gemm_q4_size, 4, 20, p_gemm_q4_) &&
              vk_.createPipe(kSpv_gemm_q8, kSpv_gemm_q8_size, 4, 20, p_gemm_q8_) &&
              vk_.createPipe(kSpv_gemm_fp16, kSpv_gemm_fp16_size, 3, 20, p_gemm_fp16_) &&
              vk_.createPipe(kSpv_layernorm_mod, kSpv_layernorm_mod_size, 3, 8, p_ln_mod_) &&
              vk_.createPipe(kSpv_rmsnorm_rope, kSpv_rmsnorm_rope_size, 4, 12, p_rms_rope_) &&
              vk_.createPipe(kSpv_flash_attn, kSpv_flash_attn_size, 6, 32, p_flash_attn_) &&
              vk_.createPipe(kSpv_residual_gate, kSpv_residual_gate_size, 3, 8, p_res_gate_) &&
              vk_.createPipe(kSpv_swiglu, kSpv_swiglu_size, 2, 8, p_swiglu_) &&
              vk_.createPipe(kSpv_rmsnorm_f32_f16, kSpv_rmsnorm_f32_f16_size, 3, 12, p_rms_f32_f16_) &&
              vk_.createPipe(kSpv_gelu, kSpv_gelu_size, 1, 4, p_gelu_);
    if (ok && vk_.has_int_dot_product) {
        if (!vk_.createPipe(kSpv_quant_x_q8, kSpv_quant_x_q8_size, 3, 12, p_quant_x_q8_) ||
            !vk_.createPipe(kSpv_gemm_q4_w4a8, kSpv_gemm_q4_w4a8_size, 5, 20, p_gemm_q4_w4a8_) ||
            !vk_.createPipe(kSpv_gemm_q8_w8a8, kSpv_gemm_q8_w8a8_size, 5, 20, p_gemm_q8_w8a8_)) {
            vk_.destroyPipe(p_quant_x_q8_);
            vk_.destroyPipe(p_gemm_q4_w4a8_);
            vk_.destroyPipe(p_gemm_q8_w8a8_);
        }
    }
    return ok;
}

bool VkQi21Engine::load(const std::string& qi21_path, bool verbose) {
    unload();
    fd_ = open(qi21_path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    if (!preadExact(fd_, &hdr_, sizeof(hdr_), 0)) { unload(); return false; }
    bool magic_ok = (memcmp(hdr_.magic, "ASFTQI21", 8) == 0 || memcmp(hdr_.magic, "QI21CL01", 8) == 0);
    if (!magic_ok || (hdr_.version != kFormatVersion && hdr_.version != kFormatVersionQ8)) {
        unload();
        return false;
    }
    if (!vk_.init(verbose)) { unload(); return false; }
    if (!buildPipelines()) { unload(); return false; }

    size_t img_in_bytes = (size_t)hdr_.dim * hdr_.in_ch * 2;
    size_t proj_out_bytes = (size_t)hdr_.in_ch * hdr_.dim * 2;
    std::vector<uint8_t> tmp(std::max(img_in_bytes, proj_out_bytes));

    if (!preadExact(fd_, tmp.data(), img_in_bytes, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_IMG_IN_W])) ||
        !vk_.createBuffer(img_in_bytes, kStorageRW, kDevLocal, buf_img_in_w_) ||
        !vk_.uploadBuffer(buf_img_in_w_, tmp.data(), img_in_bytes)) {
        unload(); return false;
    }
    if (!preadExact(fd_, tmp.data(), proj_out_bytes, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_PROJ_OUT_W])) ||
        !vk_.createBuffer(proj_out_bytes, kStorageRW, kDevLocal, buf_proj_out_w_) ||
        !vk_.uploadBuffer(buf_proj_out_w_, tmp.data(), proj_out_bytes)) {
        unload(); return false;
    }

    size_t mod_bytes = (size_t)hdr_.dim * sizeof(float);
    uint64_t zero = 0;
    if (!vk_.createBuffer(mod_bytes, kStorageRW, kDevLocal, buf_scale1_) ||
        !vk_.createBuffer(mod_bytes, kStorageRW, kDevLocal, buf_gate1_) ||
        !vk_.createBuffer(mod_bytes, kStorageRW, kDevLocal, buf_scale2_) ||
        !vk_.createBuffer(mod_bytes, kStorageRW, kDevLocal, buf_gate2_) ||
        !vk_.createBuffer(mod_bytes, kStorageRW, kDevLocal, buf_scale_out_) ||
        !vk_.createBuffer(16, kStorageRW, kDevLocal, buf_dummy_kv_) ||
        !vk_.uploadBuffer(buf_dummy_kv_, &zero, 8)) {
        unload(); return false;
    }

    // 1 device-local layer buffer + 2 host-coherent staging slots for async pread
    if (!vk_.createBuffer(hdr_.layer_stride, kStorageRW, kDevLocal, buf_layer_dev_)) {
        unload(); return false;
    }
    for (int s = 0; s < kSlots; ++s) {
        if (!vk_.createBuffer(hdr_.layer_stride, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostCoherent, slot_stg_[s])) {
            unload(); return false;
        }
    }
    return true;
}

void VkQi21Engine::releaseWorkBuffers() {
    vk_.destroyBuffer(buf_h_); vk_.destroyBuffer(buf_xnorm_);
    vk_.destroyBuffer(buf_q_); vk_.destroyBuffer(buf_k_); vk_.destroyBuffer(buf_v_);
    vk_.destroyBuffer(buf_attn_); vk_.destroyBuffer(buf_proj_);
    vk_.destroyBuffer(buf_lora_tmp_); vk_.destroyBuffer(buf_mlp_gu_); vk_.destroyBuffer(buf_mlp_act_);
    vk_.destroyBuffer(buf_xq_); vk_.destroyBuffer(buf_xm_);
    max_M_ = 0;
}

bool VkQi21Engine::ensureWorkBuffers(int M) {
    if (M <= max_M_) return true;
    releaseWorkBuffers();
    size_t md = (size_t)M * hdr_.dim * 2;
    size_t maxK = std::max<size_t>(hdr_.dim, hdr_.mlp_dim);
    bool ok = vk_.createBuffer(md, kStorageRW, kDevLocal, buf_h_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_xnorm_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_q_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_k_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_v_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_attn_) &&
              vk_.createBuffer(md, kStorageRW, kDevLocal, buf_proj_) &&
              vk_.createBuffer((size_t)M * std::max<uint32_t>(1, hdr_.lora_rank) * 2, kStorageRW, kDevLocal, buf_lora_tmp_) &&
              vk_.createBuffer((size_t)M * hdr_.mlp_dim * 4, kStorageRW, kDevLocal, buf_mlp_gu_) &&
              vk_.createBuffer((size_t)M * hdr_.mlp_dim * 2, kStorageRW, kDevLocal, buf_mlp_act_);
    if (ok && p_gemm_q4_w4a8_.pipeline != VK_NULL_HANDLE) {
        ok = vk_.createBuffer((size_t)M * maxK, kStorageRW, kDevLocal, buf_xq_) &&
             vk_.createBuffer((size_t)M * (maxK / 32) * 4, kStorageRW, kDevLocal, buf_xm_);
    }
    if (!ok) { releaseWorkBuffers(); return false; }
    max_M_ = M;
    return true;
}

void VkQi21Engine::unload() {
    ringEnd();
    if (vk_.device) {
        releaseWorkBuffers();
        vk_.destroyBuffer(buf_layer_dev_);
        for (int s = 0; s < kSlots; ++s) vk_.destroyBuffer(slot_stg_[s]);
        vk_.destroyBuffer(buf_img_in_w_); vk_.destroyBuffer(buf_proj_out_w_);
        vk_.destroyBuffer(buf_scale1_); vk_.destroyBuffer(buf_gate1_);
        vk_.destroyBuffer(buf_scale2_); vk_.destroyBuffer(buf_gate2_);
        vk_.destroyBuffer(buf_scale_out_); vk_.destroyBuffer(buf_dummy_kv_);
        vk_.destroyPipe(p_gemm_q4_); vk_.destroyPipe(p_gemm_q8_); vk_.destroyPipe(p_gemm_fp16_);
        vk_.destroyPipe(p_quant_x_q8_); vk_.destroyPipe(p_gemm_q4_w4a8_); vk_.destroyPipe(p_gemm_q8_w8a8_);
        vk_.destroyPipe(p_ln_mod_); vk_.destroyPipe(p_rms_rope_); vk_.destroyPipe(p_flash_attn_);
        vk_.destroyPipe(p_res_gate_); vk_.destroyPipe(p_swiglu_);
        vk_.destroyPipe(p_rms_f32_f16_); vk_.destroyPipe(p_gelu_);
    }
    vk_.destroy();
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
}

bool VkQi21Engine::computeTimestepMod(float sigma,
                                      std::vector<float>& scale1, std::vector<float>& gate1,
                                      std::vector<float>& scale2, std::vector<float>& gate2,
                                      std::vector<float>& scale_out) {
    const int D = (int)hdr_.dim;
    float emb[256];
    for (int i = 0; i < 128; ++i) {
        double freq = std::exp(-std::log(10000.0) * i / 128.0);
        double ang = (1000.0 * sigma) * freq;
        emb[i]       = (float)std::cos(ang);
        emb[128 + i] = (float)std::sin(ang);
    }
    auto readGlobal = [&](GlobalIdx gi, size_t elems, std::vector<uint16_t>& out) -> bool {
        out.resize(elems);
        off_t off = (off_t)(hdr_.global_offset + hdr_.global_offsets[gi]);
        bool ok = preadExact(fd_, out.data(), elems * 2, off);
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, off, (off_t)(elems * 2), POSIX_FADV_DONTNEED);
#endif
        return ok;
    };
    std::vector<uint16_t> w;
    std::vector<float> h1(D), temb(D), silu_temb(D), mod(4 * D);
    if (!readGlobal(G_T_LIN1_W, (size_t)D * 256, w)) return false;
    matvecFp16Cpu(emb, w.data(), h1.data(), D, 256);
    for (int i = 0; i < D; ++i) h1[i] = h1[i] / (1.0f + std::exp(-h1[i]));
    if (!readGlobal(G_T_LIN2_W, (size_t)D * D, w)) return false;
    matvecFp16Cpu(h1.data(), w.data(), temb.data(), D, D);
    for (int i = 0; i < D; ++i) silu_temb[i] = temb[i] / (1.0f + std::exp(-temb[i]));
    if (!readGlobal(G_MOD_W, (size_t)4 * D * D, w)) return false;
    matvecFp16Cpu(silu_temb.data(), w.data(), mod.data(), 4 * D, D);
    scale1.assign(mod.begin(), mod.begin() + D);
    gate1.assign(mod.begin() + D, mod.begin() + 2 * D);
    scale2.assign(mod.begin() + 2 * D, mod.begin() + 3 * D);
    gate2.assign(mod.begin() + 3 * D, mod.begin() + 4 * D);
    scale_out.resize(D);
    if (!readGlobal(G_NORM_OUT_W, (size_t)D * D, w)) return false;
    matvecFp16Cpu(silu_temb.data(), w.data(), scale_out.data(), D, D);
    return true;
}

void VkQi21Engine::ringBegin(int total_layers) {
    ringEnd();
    r_total_ = total_layers;
    r_issued_ = 0;
    r_released_ = 0;
    r_stop_ = false;
    r_err_ = false;
    r_io_ms_ = 0.0;
    feeder_ = std::thread([this]() {
        while (true) {
            int next_idx = -1;
            {
                std::unique_lock<std::mutex> lk(r_mu_);
                r_cv_feeder_.wait(lk, [&]() {
                    return r_stop_ || (r_issued_ < r_total_ && (r_issued_ - r_released_) < kSlots);
                });
                if (r_stop_) break;
                next_idx = r_issued_;
            }
            int slot = next_idx % kSlots;
            int file_idx = next_idx % (int)hdr_.num_layers;
            off_t off = (off_t)(hdr_.layers_offset + (uint64_t)file_idx * hdr_.layer_stride);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = preadExact(fd_, slot_stg_[slot].mapped, hdr_.layer_stride, off);
#if defined(__linux__) || defined(__ANDROID__)
            posix_fadvise(fd_, off, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(r_mu_);
                r_io_ms_ += ms;
                if (!ok) r_err_ = true;
                r_issued_++;
            }
            r_cv_main_.notify_all();
            if (!ok) break;
        }
    });
}

bool VkQi21Engine::ringAcquireToDevice(int idx, VkBufferObj& dst_dev) {
    {
        std::unique_lock<std::mutex> lk(r_mu_);
        r_cv_main_.wait(lk, [&]() { return r_issued_ > idx || r_err_; });
        if (r_err_) return false;
    }
    int slot = idx % kSlots;
    if (!vk_.beginCmd()) return false;
    VkBufferCopy reg{0, 0, hdr_.layer_stride};
    vk_.api.vkCmdCopyBuffer(vk_.cmd, slot_stg_[slot].buffer, dst_dev.buffer, 1, &reg);
    bool ok = vk_.submitAndWait();
    {
        std::lock_guard<std::mutex> lk(r_mu_);
        r_released_ = idx + 1;
    }
    r_cv_feeder_.notify_all();
    return ok;
}

void VkQi21Engine::ringEnd() {
    {
        std::lock_guard<std::mutex> lk(r_mu_);
        r_stop_ = true;
    }
    r_cv_feeder_.notify_all();
    if (feeder_.joinable()) feeder_.join();
}

void VkQi21Engine::cmdQLinear(const VkBufferObj& X, const VkBufferObj& blob, uint64_t q_off, uint64_t sm_off,
                              const VkBufferObj& Y, int M, int N, int K) {
    bool is_q8 = (hdr_.version == kFormatVersionQ8);
    const VkPipe& sdot_pipe = is_q8 ? p_gemm_q8_w8a8_ : p_gemm_q4_w4a8_;
    if (sdot_pipe.pipeline != VK_NULL_HANDLE && buf_xq_.buffer != VK_NULL_HANDLE) {
        // Vulkan 1.3 hardware W4A8 / W8A8 (OpSDot dp4a): quantize X per-32-element block -> INT8, then OpSDot GEMM
        {
            VkBuffer qbufs[3] = {X.buffer, buf_xq_.buffer, buf_xm_.buffer};
            VkDeviceSize qszs[3] = {X.size, buf_xq_.size, buf_xm_.size};
            VkDescriptorSet qds = vk_.bindBuffers(p_quant_x_q8_, qbufs, qszs);
            struct QPC { int M, K, mode; } qpc{M, K, is_q8 ? 1 : 0};
            vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_x_q8_.pipeline);
            vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_x_q8_.layout, 0, 1, &qds, 0, nullptr);
            vk_.api.vkCmdPushConstants(vk_.cmd, p_quant_x_q8_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
            vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)(K >> 5), 32), (uint32_t)M, 1);
            vk_.barrierCompute();
        }
        VkBuffer bufs[5] = {buf_xq_.buffer, buf_xm_.buffer, blob.buffer, blob.buffer, Y.buffer};
        VkDeviceSize szs[5] = {buf_xq_.size, buf_xm_.size, blob.size, blob.size, Y.size};
        VkDescriptorSet ds = vk_.bindBuffers(sdot_pipe, bufs, szs);
        struct PC { int M, N, K; uint32_t q_off, sm_off; } pc{M, N, K, (uint32_t)(q_off >> 4), (uint32_t)(sm_off >> 2)};
        vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sdot_pipe.pipeline);
        vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sdot_pipe.layout, 0, 1, &ds, 0, nullptr);
        vk_.api.vkCmdPushConstants(vk_.cmd, sdot_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)N, 32), ceilDivU32((uint32_t)M, 8), 1);
        vk_.barrierCompute();
        return;
    }
    const VkPipe& p = is_q8 ? p_gemm_q8_ : p_gemm_q4_;
    VkBuffer bufs[4] = {X.buffer, blob.buffer, blob.buffer, Y.buffer};
    VkDeviceSize szs[4] = {X.size, blob.size, blob.size, Y.size};
    VkDescriptorSet ds = vk_.bindBuffers(p, bufs, szs);
    struct PC { int M, N, K; uint32_t q_off, sm_off; } pc{M, N, K, (uint32_t)(q_off >> 4), (uint32_t)(sm_off >> 2)};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (is_q8) {
        vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32(ceilDivU32((uint32_t)N, 4), 16), ceilDivU32(ceilDivU32((uint32_t)M, 4), 4), 1);
    } else {
        // Shared-memory 4x1 kernel with local_size=(32, 2): covers 32 cols x 8 rows per workgroup!
        vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)N, 32), ceilDivU32((uint32_t)M, 8), 1);
    }
    vk_.barrierCompute();
}

void VkQi21Engine::cmdFp16Linear(const VkBufferObj& X, const VkBufferObj& W, uint64_t w_off,
                                 const VkBufferObj& Y, int M, int N, int K, bool add_to_y) {
    VkBuffer bufs[3] = {X.buffer, W.buffer, Y.buffer};
    VkDeviceSize szs[3] = {X.size, W.size, Y.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_gemm_fp16_, bufs, szs);
    struct PC { int M, N, K; uint32_t w_off_h4; int add; } pc{M, N, K, (uint32_t)(w_off >> 3), add_to_y ? 1 : 0};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_fp16_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_fp16_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_gemm_fp16_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32(ceilDivU32((uint32_t)N, 4), 16), ceilDivU32(ceilDivU32((uint32_t)M, 4), 4), 1);
    vk_.barrierCompute();
}

void VkQi21Engine::cmdLoRABranch(const VkBufferObj& X, const VkBufferObj& blob, uint64_t la_off, uint64_t lb_off,
                                 const VkBufferObj& Y, int M, int N, int K) {
    if (hdr_.lora_rank == 0) return;
    cmdFp16Linear(X, blob, la_off, buf_lora_tmp_, M, (int)hdr_.lora_rank, K, false);
    cmdFp16Linear(buf_lora_tmp_, blob, lb_off, Y, M, N, (int)hdr_.lora_rank, true);
}

void VkQi21Engine::cmdLayerNormMod(const VkBufferObj& H, const VkBufferObj& scale, const VkBufferObj& Out, int M, int D) {
    VkBuffer bufs[3] = {H.buffer, scale.buffer, Out.buffer};
    VkDeviceSize szs[3] = {H.size, scale.size, Out.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_ln_mod_, bufs, szs);
    struct PC { int M, D; } pc{M, D};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_ln_mod_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_ln_mod_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_ln_mod_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, (uint32_t)M, 1, 1);
    vk_.barrierCompute();
}

void VkQi21Engine::cmdRmsNormRope(const VkBufferObj& X, const VkBufferObj& blob, uint64_t w_off,
                                  const VkBufferObj& cos_b, const VkBufferObj& sin_b, int N, int H) {
    VkBuffer bufs[4] = {X.buffer, blob.buffer, cos_b.buffer, sin_b.buffer};
    VkDeviceSize szs[4] = {X.size, blob.size, cos_b.size, sin_b.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_rms_rope_, bufs, szs);
    struct PC { int N, H; uint32_t w_off_f32; } pc{N, H, (uint32_t)(w_off >> 2)};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_rope_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_rope_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_rms_rope_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, (uint32_t)(N * H), 1, 1);
    vk_.barrierCompute();
}

void VkQi21Engine::cmdFlashAttn(const VkBufferObj& Q, const VkBufferObj& Kp, const VkBufferObj& Vp,
                                const VkBufferObj& Kc, const VkBufferObj& Vc, const VkBufferObj& Out,
                                int N, int P, int H, int causal, int b0s, int b0e, int b1s, int b1e) {
    VkBuffer bufs[6] = {Q.buffer, Kp.buffer, Vp.buffer, Kc.buffer, Vc.buffer, Out.buffer};
    VkDeviceSize szs[6] = {Q.size, Kp.size, Vp.size, Kc.size, Vc.size, Out.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_flash_attn_, bufs, szs);
    struct PC { int N, P, H, causal, b0s, b0e, b1s, b1e; } pc{N, P, H, causal, b0s, b0e, b1s, b1e};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_flash_attn_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_flash_attn_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_flash_attn_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)N, 4) * (uint32_t)H, 1, 1);
    vk_.barrierCompute();
}

void VkQi21Engine::cmdResidualGate(const VkBufferObj& H, const VkBufferObj& X, const VkBufferObj& gate, int M, int D) {
    VkBuffer bufs[3] = {H.buffer, X.buffer, gate.buffer};
    VkDeviceSize szs[3] = {H.size, X.size, gate.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_res_gate_, bufs, szs);
    struct PC { int M, D; } pc{M, D};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_res_gate_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_res_gate_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_res_gate_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)D, 16), ceilDivU32((uint32_t)M, 4), 1);
    vk_.barrierCompute();
}

void VkQi21Engine::cmdSwiGLU(const VkBufferObj& GU, const VkBufferObj& Out, int M, int MLP) {
    VkBuffer bufs[2] = {GU.buffer, Out.buffer};
    VkDeviceSize szs[2] = {GU.size, Out.size};
    VkDescriptorSet ds = vk_.bindBuffers(p_swiglu_, bufs, szs);
    struct PC { int M, MLP; } pc{M, MLP};
    vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_.pipeline);
    vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_.layout, 0, 1, &ds, 0, nullptr);
    vk_.api.vkCmdPushConstants(vk_.cmd, p_swiglu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)MLP, 16), ceilDivU32((uint32_t)M, 4), 1);
    vk_.barrierCompute();
}

bool VkQi21Engine::embedText(const float* text_hidden, int L, std::vector<uint16_t>& txt_h_fp16) {
    const int D = (int)hdr_.dim;
    size_t g_txt_bytes = (size_t)hdr_.global_offsets[G_TXT_IN_W2] + (size_t)D * D * 2;
    std::vector<uint8_t> gtmp(g_txt_bytes);
    if (!preadExact(fd_, gtmp.data(), g_txt_bytes, (off_t)hdr_.global_offset)) return false;
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd_, (off_t)hdr_.global_offset, (off_t)g_txt_bytes, POSIX_FADV_DONTNEED);
#endif

    VkBufferObj b_gw{}, b_in{}, b_t1{}, b_t2{};
    bool ok = vk_.createBuffer(g_txt_bytes, kStorageRW, kDevLocal, b_gw) &&
              vk_.createBuffer((size_t)L * D * 4, kStorageRW, kDevLocal, b_in) &&
              vk_.createBuffer((size_t)L * D * 2, kStorageRW, kDevLocal, b_t1) &&
              vk_.createBuffer((size_t)L * D * 2, kStorageRW, kDevLocal, b_t2) &&
              vk_.uploadBuffer(b_gw, gtmp.data(), g_txt_bytes) &&
              vk_.uploadBuffer(b_in, text_hidden, (size_t)L * D * 4);
    if (ok) {
        vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
        vk_.beginCmd();
        // 1. RMSNorm f32 -> f16
        {
            VkBuffer bufs[3] = {b_in.buffer, b_gw.buffer, b_t1.buffer};
            VkDeviceSize szs[3] = {b_in.size, b_gw.size, b_t1.size};
            VkDescriptorSet ds = vk_.bindBuffers(p_rms_f32_f16_, bufs, szs);
            struct PC { int M, D; uint32_t w_off_f32; } pc{L, D, (uint32_t)(hdr_.global_offsets[G_TXT_NORM_W] >> 2)};
            vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_f32_f16_.pipeline);
            vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_f32_f16_.layout, 0, 1, &ds, 0, nullptr);
            vk_.api.vkCmdPushConstants(vk_.cmd, p_rms_f32_f16_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk_.api.vkCmdDispatch(vk_.cmd, (uint32_t)L, 1, 1);
            vk_.barrierCompute();
        }
        // 2. W1 -> GELU -> W2
        cmdFp16Linear(b_t1, b_gw, hdr_.global_offsets[G_TXT_IN_W1], b_t2, L, D, D, false);
        {
            VkBuffer bufs[1] = {b_t2.buffer};
            VkDeviceSize szs[1] = {b_t2.size};
            VkDescriptorSet ds = vk_.bindBuffers(p_gelu_, bufs, szs);
            int total = L * D;
            vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gelu_.pipeline);
            vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gelu_.layout, 0, 1, &ds, 0, nullptr);
            vk_.api.vkCmdPushConstants(vk_.cmd, p_gelu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(total), &total);
            vk_.api.vkCmdDispatch(vk_.cmd, ceilDivU32((uint32_t)total, 128), 1, 1);
            vk_.barrierCompute();
        }
        cmdFp16Linear(b_t2, b_gw, hdr_.global_offsets[G_TXT_IN_W2], b_t1, L, D, D, false);
        ok = vk_.submitAndWait();
        if (ok) {
            txt_h_fp16.resize((size_t)L * D);
            ok = vk_.downloadBuffer(b_t1, txt_h_fp16.data(), (size_t)L * D * 2);
        }
    }
    vk_.destroyBuffer(b_t2); vk_.destroyBuffer(b_t1); vk_.destroyBuffer(b_in); vk_.destroyBuffer(b_gw);
    return ok;
}

bool VkQi21Engine::embedImage(const float* latents_fp32, int N, std::vector<uint16_t>& img_h_fp16) {
    const int D = (int)hdr_.dim, C = (int)hdr_.in_ch;
    std::vector<uint16_t> lat_f16((size_t)N * C);
    for (size_t i = 0; i < lat_f16.size(); ++i) lat_f16[i] = fp32ToFp16(latents_fp32[i]);
    VkBufferObj b_in{}, b_out{};
    bool ok = vk_.createBuffer(lat_f16.size() * 2, kStorageRW, kDevLocal, b_in) &&
              vk_.createBuffer((size_t)N * D * 2, kStorageRW, kDevLocal, b_out) &&
              vk_.uploadBuffer(b_in, lat_f16.data(), lat_f16.size() * 2);
    if (ok) {
        vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
        vk_.beginCmd();
        cmdFp16Linear(b_in, buf_img_in_w_, 0, b_out, N, D, C, false);
        ok = vk_.submitAndWait();
        if (ok) {
            img_h_fp16.resize((size_t)N * D);
            ok = vk_.downloadBuffer(b_out, img_h_fp16.data(), (size_t)N * D * 2);
        }
    }
    vk_.destroyBuffer(b_out); vk_.destroyBuffer(b_in);
    return ok;
}

bool VkQi21Engine::runPrefix(const uint16_t* txt_h_fp16, int P,
                             const float* rope_cos, const float* rope_sin,
                             std::vector<std::vector<uint16_t>>& prefix_k,
                             std::vector<std::vector<uint16_t>>& prefix_v,
                             StepTimings* timings, int override_layers,
                             int b0s, int b0e, int b1s, int b1e) {
    auto t0 = std::chrono::steady_clock::now();
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, MLP = (int)hdr_.mlp_dim;
    const int nlayers = override_layers > 0 ? override_layers : (int)hdr_.num_layers;
    if (!ensureWorkBuffers(P)) return false;

    std::vector<float> s1, g1, s2, g2, sout;
    if (!computeTimestepMod(0.0f, s1, g1, s2, g2, sout)) return false;

    VkBufferObj b_cos{}, b_sin{};
    bool ok = vk_.uploadBuffer(buf_h_, txt_h_fp16, (size_t)P * D * 2) &&
              vk_.uploadBuffer(buf_scale1_, s1.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_gate1_, g1.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_scale2_, s2.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_gate2_, g2.data(), (size_t)D * 4) &&
              vk_.createBuffer((size_t)P * 64 * 4, kStorageRW, kDevLocal, b_cos) &&
              vk_.createBuffer((size_t)P * 64 * 4, kStorageRW, kDevLocal, b_sin) &&
              vk_.uploadBuffer(b_cos, rope_cos, (size_t)P * 64 * 4) &&
              vk_.uploadBuffer(b_sin, rope_sin, (size_t)P * 64 * 4);
    if (!ok) { vk_.destroyBuffer(b_cos); vk_.destroyBuffer(b_sin); return false; }

    prefix_k.resize(nlayers);
    prefix_v.resize(nlayers);

    ringBegin(nlayers);
    for (int i = 0; i < nlayers; ++i) {
        if (!ringAcquireToDevice(i, buf_layer_dev_)) { ok = false; break; }
        vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
        vk_.beginCmd();

        cmdLayerNormMod(buf_h_, buf_scale1_, buf_xnorm_, P, D);
        cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_Q_Q], hdr_.layer_offsets[L_TO_Q_SM], buf_q_, P, D, D);
        cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_Q_LA], hdr_.layer_offsets[L_TO_Q_LB], buf_q_, P, D, D);
        cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_K_Q], hdr_.layer_offsets[L_TO_K_SM], buf_k_, P, D, D);
        cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_K_LA], hdr_.layer_offsets[L_TO_K_LB], buf_k_, P, D, D);
        cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_V_Q], hdr_.layer_offsets[L_TO_V_SM], buf_v_, P, D, D);
        cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_V_LA], hdr_.layer_offsets[L_TO_V_LB], buf_v_, P, D, D);
        cmdRmsNormRope(buf_q_, buf_layer_dev_, hdr_.layer_offsets[L_NORM_Q], b_cos, b_sin, P, H);
        cmdRmsNormRope(buf_k_, buf_layer_dev_, hdr_.layer_offsets[L_NORM_K], b_cos, b_sin, P, H);

        if (i + 1 < nlayers) {
            cmdFlashAttn(buf_q_, buf_dummy_kv_, buf_dummy_kv_, buf_k_, buf_v_, buf_attn_, P, 0, H, 1, b0s, b0e, b1s, b1e);
            cmdQLinear(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_TO_OUT_Q], hdr_.layer_offsets[L_TO_OUT_SM], buf_proj_, P, D, D);
            cmdLoRABranch(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_TO_OUT_LA], hdr_.layer_offsets[L_TO_OUT_LB], buf_proj_, P, D, D);
            cmdResidualGate(buf_h_, buf_proj_, buf_gate1_, P, D);
            cmdLayerNormMod(buf_h_, buf_scale2_, buf_xnorm_, P, D);
            cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_GATE_UP_Q], hdr_.layer_offsets[L_GATE_UP_SM], buf_mlp_gu_, P, MLP * 2, D);
            cmdSwiGLU(buf_mlp_gu_, buf_mlp_act_, P, MLP);
            cmdQLinear(buf_mlp_act_, buf_layer_dev_, hdr_.layer_offsets[L_MLP_OUT_Q], hdr_.layer_offsets[L_MLP_OUT_SM], buf_proj_, P, D, MLP);
            cmdResidualGate(buf_h_, buf_proj_, buf_gate2_, P, D);
        }
        if (!vk_.submitAndWait()) { ok = false; break; }

        prefix_k[i].resize((size_t)P * D);
        prefix_v[i].resize((size_t)P * D);
        if (!vk_.downloadBuffer(buf_k_, prefix_k[i].data(), (size_t)P * D * 2) ||
            !vk_.downloadBuffer(buf_v_, prefix_v[i].data(), (size_t)P * D * 2)) {
            ok = false; break;
        }
    }
    ringEnd();
    vk_.destroyBuffer(b_cos); vk_.destroyBuffer(b_sin);
    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        timings->io_ms = r_io_ms_;
        timings->gpu_ms = timings->total_ms;
        Qi21Engine::readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return ok;
}

bool VkQi21Engine::runStep(const float* latents_fp32, int N, float sigma,
                           const float* rope_cos, const float* rope_sin,
                           const std::vector<std::vector<uint16_t>>& prefix_k,
                           const std::vector<std::vector<uint16_t>>& prefix_v,
                           int P, std::vector<float>& velocity_fp32,
                           StepTimings* timings, int override_layers,
                           LiteCaTailCache* tail_cache) {
    auto t0 = std::chrono::steady_clock::now();
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, MLP = (int)hdr_.mlp_dim, C = (int)hdr_.in_ch;
    const int nlayers = override_layers > 0 ? override_layers : (int)hdr_.num_layers;
    if (!ensureWorkBuffers(N)) return false;

    std::vector<float> s1, g1, s2, g2, sout;
    if (!computeTimestepMod(sigma, s1, g1, s2, g2, sout)) return false;

    std::vector<uint16_t> lat_f16((size_t)N * C);
    for (size_t i = 0; i < lat_f16.size(); ++i) lat_f16[i] = fp32ToFp16(latents_fp32[i]);

    VkBufferObj b_lat{}, b_cos{}, b_sin{}, b_pk{}, b_pv{};
    bool ok = vk_.createBuffer(lat_f16.size() * 2, kStorageRW, kDevLocal, b_lat) &&
              vk_.createBuffer((size_t)N * 64 * 4, kStorageRW, kDevLocal, b_cos) &&
              vk_.createBuffer((size_t)N * 64 * 4, kStorageRW, kDevLocal, b_sin) &&
              vk_.createBuffer(std::max<size_t>(16, (size_t)P * D * 2), kStorageRW, kDevLocal, b_pk) &&
              vk_.createBuffer(std::max<size_t>(16, (size_t)P * D * 2), kStorageRW, kDevLocal, b_pv) &&
              vk_.uploadBuffer(b_lat, lat_f16.data(), lat_f16.size() * 2) &&
              vk_.uploadBuffer(b_cos, rope_cos, (size_t)N * 64 * 4) &&
              vk_.uploadBuffer(b_sin, rope_sin, (size_t)N * 64 * 4) &&
              vk_.uploadBuffer(buf_scale1_, s1.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_gate1_, g1.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_scale2_, s2.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_gate2_, g2.data(), (size_t)D * 4) &&
              vk_.uploadBuffer(buf_scale_out_, sout.data(), (size_t)D * 4);

    if (ok) {
        vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
        vk_.beginCmd();
        cmdFp16Linear(b_lat, buf_img_in_w_, 0, buf_h_, N, D, C, false);
        ok = vk_.submitAndWait();
    }

    const int run_layers = (tail_cache && tail_cache->apply && tail_cache->split_layer < nlayers)
                           ? tail_cache->split_layer : nlayers;
    std::vector<uint16_t> h_split;

    if (ok) {
        ringBegin(run_layers);
        for (int i = 0; i < run_layers; ++i) {
            if (tail_cache && tail_cache->record && i == tail_cache->split_layer) {
                h_split.resize((size_t)N * D);
                vk_.downloadBuffer(buf_h_, h_split.data(), h_split.size() * 2);
            }
            if (!ringAcquireToDevice(i, buf_layer_dev_)) { ok = false; break; }
            if (P > 0) {
                int kv_idx = i % (int)prefix_k.size();
                if (!vk_.uploadBuffer(b_pk, prefix_k[kv_idx].data(), (size_t)P * D * 2) ||
                    !vk_.uploadBuffer(b_pv, prefix_v[kv_idx].data(), (size_t)P * D * 2)) {
                    ok = false; break;
                }
            }
            vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
            vk_.beginCmd();
            cmdLayerNormMod(buf_h_, buf_scale1_, buf_xnorm_, N, D);
            cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_Q_Q], hdr_.layer_offsets[L_TO_Q_SM], buf_q_, N, D, D);
            cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_K_Q], hdr_.layer_offsets[L_TO_K_SM], buf_k_, N, D, D);
            cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_V_Q], hdr_.layer_offsets[L_TO_V_SM], buf_v_, N, D, D);
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_Q_LA], hdr_.layer_offsets[L_TO_Q_LB], buf_q_, N, D, D);
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_K_LA], hdr_.layer_offsets[L_TO_K_LB], buf_k_, N, D, D);
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_TO_V_LA], hdr_.layer_offsets[L_TO_V_LB], buf_v_, N, D, D);
            cmdRmsNormRope(buf_q_, buf_layer_dev_, hdr_.layer_offsets[L_NORM_Q], b_cos, b_sin, N, H);
            cmdRmsNormRope(buf_k_, buf_layer_dev_, hdr_.layer_offsets[L_NORM_K], b_cos, b_sin, N, H);
            cmdFlashAttn(buf_q_, b_pk, b_pv, buf_k_, buf_v_, buf_attn_, N, P, H, 0, 0, 0, 0, 0);
            cmdQLinear(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_TO_OUT_Q], hdr_.layer_offsets[L_TO_OUT_SM], buf_proj_, N, D, D);
            cmdLoRABranch(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_TO_OUT_LA], hdr_.layer_offsets[L_TO_OUT_LB], buf_proj_, N, D, D);
            cmdResidualGate(buf_h_, buf_proj_, buf_gate1_, N, D);
            cmdLayerNormMod(buf_h_, buf_scale2_, buf_xnorm_, N, D);
            cmdQLinear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_GATE_UP_Q], hdr_.layer_offsets[L_GATE_UP_SM], buf_mlp_gu_, N, MLP * 2, D);
            cmdSwiGLU(buf_mlp_gu_, buf_mlp_act_, N, MLP);
            cmdQLinear(buf_mlp_act_, buf_layer_dev_, hdr_.layer_offsets[L_MLP_OUT_Q], hdr_.layer_offsets[L_MLP_OUT_SM], buf_proj_, N, D, MLP);
            cmdResidualGate(buf_h_, buf_proj_, buf_gate2_, N, D);
            if (!vk_.submitAndWait()) { ok = false; break; }
        }
        ringEnd();
    }

    if (ok && tail_cache && tail_cache->record && !h_split.empty()) {
        std::vector<uint16_t> h_end((size_t)N * D);
        if (vk_.downloadBuffer(buf_h_, h_end.data(), h_end.size() * 2)) {
            tail_cache->tail_residual_fp32.resize((size_t)N * D);
            for (size_t k = 0; k < h_end.size(); ++k) {
                tail_cache->tail_residual_fp32[k] = fp16ToFp32(h_end[k]) - fp16ToFp32(h_split[k]);
            }
            tail_cache->anchor_gate_norm = computeGateEnergy(g1, g2);
        }
    } else if (ok && tail_cache && tail_cache->apply && tail_cache->tail_residual_fp32.size() == (size_t)N * D) {
        std::vector<uint16_t> h_cur((size_t)N * D);
        if (vk_.downloadBuffer(buf_h_, h_cur.data(), h_cur.size() * 2)) {
            float g_ratio = std::clamp(computeGateEnergy(g1, g2) / std::max(1e-6f, tail_cache->anchor_gate_norm), 0.5f, 1.5f);
            for (size_t k = 0; k < h_cur.size(); ++k) {
                h_cur[k] = fp32ToFp16(fp16ToFp32(h_cur[k]) + g_ratio * tail_cache->tail_residual_fp32[k]);
            }
            vk_.uploadBuffer(buf_h_, h_cur.data(), h_cur.size() * 2);
        }
    }

    if (ok) {
        vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
        vk_.beginCmd();
        cmdLayerNormMod(buf_h_, buf_scale_out_, buf_xnorm_, N, D);
        cmdFp16Linear(buf_xnorm_, buf_proj_out_w_, 0, b_lat, N, C, D, false);
        ok = vk_.submitAndWait();
        if (ok) {
            ok = vk_.downloadBuffer(b_lat, lat_f16.data(), lat_f16.size() * 2);
            if (ok) {
                velocity_fp32.resize(lat_f16.size());
                for (size_t i = 0; i < lat_f16.size(); ++i) velocity_fp32[i] = fp16ToFp32(lat_f16[i]);
            }
        }
    }

    vk_.destroyBuffer(b_pv); vk_.destroyBuffer(b_pk);
    vk_.destroyBuffer(b_sin); vk_.destroyBuffer(b_cos); vk_.destroyBuffer(b_lat);
    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        timings->io_ms = r_io_ms_;
        timings->gpu_ms = timings->total_ms;
        Qi21Engine::readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return ok;
}

bool VkQi21Engine::denoiseSteps(const float* noise_fp32, int N,
                                const float* rope_cos_target, const float* rope_sin_target,
                                const std::vector<std::vector<uint16_t>>& prefix_k,
                                const std::vector<std::vector<uint16_t>>& prefix_v,
                                int P, int num_steps, bool use_liteca,
                                std::vector<float>& out_latents_fp32,
                                std::function<void(int, double)> step_cb,
                                int override_layers) {
    auto sigmas = buildFlowSigmas(num_steps, N);
    const int nsteps = (int)sigmas.size() - 1;
    const int C = (int)hdr_.in_ch;
    out_latents_fp32.assign(noise_fp32, noise_fp32 + (size_t)N * C);
    std::vector<float> vel, vel_prev, vel_anchor;
    float g_prev = 1.0f, g_anchor = 1.0f, alpha_ttc = 1.0f;
    LiteCaTailCache tail_cache;
    tail_cache.split_layer = std::max(1, (int)hdr_.num_layers - 6);

    for (int s = 0; s < nsteps; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<float> s1, g1, s2, g2, sout;
        computeTimestepMod(sigmas[s], s1, g1, s2, g2, sout);
        float g_cur = computeGateEnergy(g1, g2);

        if (use_liteca && nsteps >= 4 && s == 2 && !vel_anchor.empty()) {
            float g_ratio = std::clamp(g_cur / std::max(1e-6f, g_anchor), 0.5f, 1.5f);
            forecastLiteCaVelocity(vel_prev, vel_anchor, g_ratio, alpha_ttc, vel);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            float dt = sigmas[s + 1] - sigmas[s];
            for (size_t i = 0; i < out_latents_fp32.size(); ++i) out_latents_fp32[i] += dt * vel[i];
            if (step_cb) step_cb(s, ms);
            continue;
        }

        LiteCaTailCache* tc = nullptr;
        if (use_liteca && nsteps == 2) {
            tail_cache.record = (s == 0);
            tail_cache.apply = (s == 1);
            tc = &tail_cache;
        }
        StepTimings tm;
        if (!runStep(out_latents_fp32.data(), N, sigmas[s], rope_cos_target, rope_sin_target,
                     prefix_k, prefix_v, P, vel, &tm, override_layers, tc)) {
            return false;
        }
        if (use_liteca && nsteps >= 4) {
            if (s == 0) {
                vel_prev = vel; g_prev = g_cur;
            } else if (s == 1) {
                vel_anchor = vel; g_anchor = g_cur;
                alpha_ttc = fitLiteCaTTC(vel_prev, vel_anchor, g_cur / std::max(1e-6f, g_prev));
            }
        }
        float dt = sigmas[s + 1] - sigmas[s];
        for (size_t i = 0; i < out_latents_fp32.size(); ++i) out_latents_fp32[i] += dt * vel[i];
        if (step_cb) step_cb(s, tm.total_ms);
    }
    return true;
}

bool VkQi21Engine::denoise2Step(const float* noise_fp32, int N,
                                const float* rope_cos_target, const float* rope_sin_target,
                                const std::vector<std::vector<uint16_t>>& prefix_k,
                                const std::vector<std::vector<uint16_t>>& prefix_v,
                                int P, std::vector<float>& out_latents_fp32,
                                std::function<void(int, double)> step_cb,
                                int override_layers) {
    return denoiseSteps(noise_fp32, N, rope_cos_target, rope_sin_target,
                        prefix_k, prefix_v, P, 2, false, out_latents_fp32, step_cb, override_layers);
}

}  // namespace qi21
