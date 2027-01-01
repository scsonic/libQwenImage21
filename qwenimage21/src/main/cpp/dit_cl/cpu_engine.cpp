#include "cpu_engine.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

namespace qi21 {

namespace {

inline float fp16ToF32(uint16_t h) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
#else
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
#endif
}

inline uint16_t f32ToFp16(float x) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v = (__fp16)x;
    uint16_t out;
    memcpy(&out, &v, 2);
    return out;
#else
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
#endif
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

template <typename Fn>
void parallelFor(int total, int nthreads, Fn&& fn) {
    if (nthreads <= 1 || total <= 1) {
        fn(0, total);
        return;
    }
    int nt = std::min(nthreads, total);
    std::vector<std::thread> pool;
    pool.reserve(nt - 1);
    int chunk = (total + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int s = t * chunk;
        int e = std::min(total, s + chunk);
        if (s < e) pool.emplace_back([s, e, &fn]() { fn(s, e); });
    }
    fn(0, std::min(total, chunk));
    for (auto& th : pool) th.join();
}

void layerNormModCpu(const uint16_t* H, const float* scale, uint16_t* Out, int M, int D, int nt) {
    parallelFor(M, nt, [&](int s, int e) {
        for (int m = s; m < e; ++m) {
            const uint16_t* hp = H + (size_t)m * D;
            float sum = 0.0f, sq = 0.0f;
            for (int d = 0; d < D; ++d) { float v = fp16ToF32(hp[d]); sum += v; sq += v * v; }
            float mean = sum / D;
            float var = std::max(sq / D - mean * mean, 0.0f);
            float inv = 1.0f / std::sqrt(var + 1e-6f);
            uint16_t* op = Out + (size_t)m * D;
            for (int d = 0; d < D; ++d) {
                op[d] = f32ToFp16((fp16ToF32(hp[d]) - mean) * inv * (1.0f + scale[d]));
            }
        }
    });
}

void rmsNormRopeCpu(uint16_t* X, const float* W, const float* cos_t, const float* sin_t, int N, int H, int nt) {
    parallelFor(N, nt, [&](int s, int e) {
        for (int n = s; n < e; ++n) {
            const float* cp = cos_t + (size_t)n * 64;
            const float* sp = sin_t + (size_t)n * 64;
            for (int h = 0; h < H; ++h) {
                uint16_t* xp = X + ((size_t)n * H + h) * 128;
                float sq = 0.0f;
                for (int d = 0; d < 128; ++d) { float v = fp16ToF32(xp[d]); sq += v * v; }
                float inv = 1.0f / std::sqrt(sq / 128.0f + 1e-6f);
                for (int i = 0; i < 64; ++i) {
                    float r0 = fp16ToF32(xp[2 * i]) * inv * W[2 * i];
                    float r1 = fp16ToF32(xp[2 * i + 1]) * inv * W[2 * i + 1];
                    xp[2 * i]     = f32ToFp16(r0 * cp[i] - r1 * sp[i]);
                    xp[2 * i + 1] = f32ToFp16(r0 * sp[i] + r1 * cp[i]);
                }
            }
        }
    });
}

void flashAttnCpu(const uint16_t* Q, const uint16_t* Kp, const uint16_t* Vp,
                  const uint16_t* Kc, const uint16_t* Vc, uint16_t* Out,
                  int N, int P, int H, bool causal, int b0s, int b0e, int b1s, int b1e, int nt) {
    const float inv_s = 0.08838834764831845f;
    const size_t stride = (size_t)H * 128;
    parallelFor(N * H, nt, [&](int s, int e) {
        float qv[128], ov[128];
        for (int idx = s; idx < e; ++idx) {
            int n = idx / H;
            int h = idx % H;
            const uint16_t* qp = Q + (size_t)n * stride + (size_t)h * 128;
            for (int d = 0; d < 128; ++d) { qv[d] = fp16ToF32(qp[d]) * inv_s; ov[d] = 0.0f; }
            int kv_len = P + N;
            if (causal) {
                int max_k = n + 1;
                if (n >= b0s && n < b0e) max_k = std::max(max_k, b0e);
                if (n >= b1s && n < b1e) max_k = std::max(max_k, b1e);
                kv_len = std::min(P + N, P + max_k);
            }
            float m = -1e30f, l = 0.0f;
            for (int k = 0; k < kv_len; ++k) {
                const uint16_t* kp = (k < P) ? (Kp + (size_t)k * stride + (size_t)h * 128)
                                             : (Kc + (size_t)(k - P) * stride + (size_t)h * 128);
                const uint16_t* vp = (k < P) ? (Vp + (size_t)k * stride + (size_t)h * 128)
                                             : (Vc + (size_t)(k - P) * stride + (size_t)h * 128);
                float score = 0.0f;
                for (int d = 0; d < 128; ++d) score += qv[d] * fp16ToF32(kp[d]);
                float nm = std::max(m, score);
                float eo = std::exp(m - nm);
                float en = std::exp(score - nm);
                l = l * eo + en;
                m = nm;
                for (int d = 0; d < 128; ++d) ov[d] = ov[d] * eo + fp16ToF32(vp[d]) * en;
            }
            uint16_t* op = Out + (size_t)n * stride + (size_t)h * 128;
            float inv_l = 1.0f / l;
            for (int d = 0; d < 128; ++d) op[d] = f32ToFp16(ov[d] * inv_l);
        }
    });
}

void residualGateCpu(uint16_t* H, const uint16_t* X, const float* gate, int M, int D, int nt) {
    std::vector<float> tg(D);
    for (int d = 0; d < D; ++d) tg[d] = std::tanh(gate[d]);
    parallelFor(M, nt, [&](int s, int e) {
        for (int m = s; m < e; ++m) {
            uint16_t* hp = H + (size_t)m * D;
            const uint16_t* xp = X + (size_t)m * D;
            for (int d = 0; d < D; ++d) hp[d] = f32ToFp16(fp16ToF32(hp[d]) + tg[d] * fp16ToF32(xp[d]));
        }
    });
}

void swigluCpu(const uint16_t* GU, uint16_t* Out, int M, int MLP, int nt) {
    parallelFor(M, nt, [&](int s, int e) {
        for (int m = s; m < e; ++m) {
            const uint16_t* gp = GU + (size_t)m * (MLP * 2);
            const uint16_t* up = gp + MLP;
            uint16_t* op = Out + (size_t)m * MLP;
            for (int j = 0; j < MLP; ++j) {
                float g = fp16ToF32(gp[j]);
                float u = fp16ToF32(up[j]);
                op[j] = f32ToFp16((g / (1.0f + std::exp(-g))) * u);
            }
        }
    });
}

}  // namespace

void CpuQi21Engine::gemmQ4W4A16Cpu(const uint16_t* X, const uint8_t* Wq, const uint16_t* Wsm,
                                   uint16_t* Y, int M, int N, int K, int num_threads) {
    const int nblocks = K >> 5;
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    const __fp16* Xh = reinterpret_cast<const __fp16*>(X);
    const __fp16* Wsmh = reinterpret_cast<const __fp16*>(Wsm);
    __fp16* Yh = reinterpret_cast<__fp16*>(Y);
    const int mGroups = (M + 3) >> 2;
    parallelFor(mGroups, num_threads, [&](int gs, int ge) {
        std::vector<float> acc0(N), acc1(N), acc2(N), acc3(N);
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        for (int g = gs; g < ge; ++g) {
            int m0 = g * 4;
            int r0 = m0, r1 = std::min(m0 + 1, M - 1), r2 = std::min(m0 + 2, M - 1), r3 = std::min(m0 + 3, M - 1);
            std::fill(acc0.begin(), acc0.end(), 0.0f);
            std::fill(acc1.begin(), acc1.end(), 0.0f);
            std::fill(acc2.begin(), acc2.end(), 0.0f);
            std::fill(acc3.begin(), acc3.end(), 0.0f);
            for (int kb = 0; kb < nblocks; ++kb) {
                const __fp16* x0 = Xh + (size_t)r0 * K + kb * 32;
                const __fp16* x1 = Xh + (size_t)r1 * K + kb * 32;
                const __fp16* x2 = Xh + (size_t)r2 * K + kb * 32;
                const __fp16* x3 = Xh + (size_t)r3 * K + kb * 32;
                float16x8x2_t x0a = vld2q_f16(x0), x0b = vld2q_f16(x0 + 16);
                float16x8x2_t x1a = vld2q_f16(x1), x1b = vld2q_f16(x1 + 16);
                float16x8x2_t x2a = vld2q_f16(x2), x2b = vld2q_f16(x2 + 16);
                float16x8x2_t x3a = vld2q_f16(x3), x3b = vld2q_f16(x3 + 16);
                auto sum4 = [](float16x8x2_t a, float16x8x2_t b) {
                    float16x8_t s = vaddq_f16(vaddq_f16(a.val[0], a.val[1]), vaddq_f16(b.val[0], b.val[1]));
                    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(s)), vcvt_f32_f16(vget_high_f16(s))));
                };
                float s0 = sum4(x0a, x0b), s1 = sum4(x1a, x1b), s2 = sum4(x2a, x2b), s3 = sum4(x3a, x3b);
                const uint8_t* qb = Wq + (size_t)kb * N * 16;
                const __fp16* smb = Wsmh + (size_t)kb * N * 2;
                for (int n = 0; n < N; ++n) {
                    uint8x16_t raw = vld1q_u8(qb + (size_t)n * 16);
                    uint8x16_t lo8 = vandq_u8(raw, mask0f);
                    uint8x16_t hi8 = vshrq_n_u8(raw, 4);
                    float16x8_t w_lo0 = vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo8)));
                    float16x8_t w_lo1 = vcvtq_f16_u16(vmovl_u8(vget_high_u8(lo8)));
                    float16x8_t w_hi0 = vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi8)));
                    float16x8_t w_hi1 = vcvtq_f16_u16(vmovl_u8(vget_high_u8(hi8)));
                    auto dot32 = [&](float16x8x2_t a, float16x8x2_t b) {
                        float16x8_t d = vmulq_f16(a.val[0], w_lo0);
                        d = vfmaq_f16(d, a.val[1], w_hi0);
                        d = vfmaq_f16(d, b.val[0], w_lo1);
                        d = vfmaq_f16(d, b.val[1], w_hi1);
                        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(d)), vcvt_f32_f16(vget_high_f16(d))));
                    };
                    float sc = (float)smb[2 * n], mn = (float)smb[2 * n + 1];
                    acc0[n] += sc * dot32(x0a, x0b) - mn * s0;
                    acc1[n] += sc * dot32(x1a, x1b) - mn * s1;
                    acc2[n] += sc * dot32(x2a, x2b) - mn * s2;
                    acc3[n] += sc * dot32(x3a, x3b) - mn * s3;
                }
            }
            for (int n = 0; n < N; ++n) {
                if (m0 + 0 < M) Yh[(size_t)(m0 + 0) * N + n] = (__fp16)acc0[n];
                if (m0 + 1 < M) Yh[(size_t)(m0 + 1) * N + n] = (__fp16)acc1[n];
                if (m0 + 2 < M) Yh[(size_t)(m0 + 2) * N + n] = (__fp16)acc2[n];
                if (m0 + 3 < M) Yh[(size_t)(m0 + 3) * N + n] = (__fp16)acc3[n];
            }
        }
    });
#else
    std::vector<float> Xf((size_t)M * K);
    for (size_t i = 0; i < Xf.size(); ++i) Xf[i] = fp16ToF32(X[i]);
    parallelFor(M, num_threads, [&](int ms, int me) {
        std::vector<float> acc(N);
        for (int m = ms; m < me; ++m) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            const float* xm = Xf.data() + (size_t)m * K;
            for (int kb = 0; kb < nblocks; ++kb) {
                const float* xb = xm + kb * 32;
                float xsum = 0.0f;
                for (int k = 0; k < 32; ++k) xsum += xb[k];
                const uint8_t* qb_row = Wq + (size_t)kb * N * 16;
                const uint16_t* smb_row = Wsm + (size_t)kb * N * 2;
                for (int n = 0; n < N; ++n) {
                    const uint8_t* q = qb_row + (size_t)n * 16;
                    float dot = 0.0f;
                    for (int b = 0; b < 16; ++b) {
                        uint8_t byte = q[b];
                        dot += xb[2 * b] * (float)(byte & 0xF) + xb[2 * b + 1] * (float)(byte >> 4);
                    }
                    acc[n] += fp16ToF32(smb_row[2 * n]) * dot - fp16ToF32(smb_row[2 * n + 1]) * xsum;
                }
            }
            uint16_t* ym = Y + (size_t)m * N;
            for (int n = 0; n < N; ++n) ym[n] = f32ToFp16(acc[n]);
        }
    });
#endif
}

void CpuQi21Engine::gemmQ8W8A16Cpu(const uint16_t* X, const uint8_t* Wq, const uint16_t* Wsm,
                                   uint16_t* Y, int M, int N, int K, int num_threads) {
    const int nblocks = K >> 5;
    std::vector<float> Xf((size_t)M * K);
    for (size_t i = 0; i < Xf.size(); ++i) Xf[i] = fp16ToF32(X[i]);

    parallelFor(M, num_threads, [&](int ms, int me) {
        std::vector<float> acc(N);
        for (int m = ms; m < me; ++m) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            const float* xm = Xf.data() + (size_t)m * K;
            for (int kb = 0; kb < nblocks; ++kb) {
                const float* xb = xm + kb * 32;
                const int8_t* qb_row = reinterpret_cast<const int8_t*>(Wq + (size_t)kb * N * 32);
                const uint16_t* smb_row = Wsm + (size_t)kb * N * 2;
                for (int n = 0; n < N; ++n) {
                    const int8_t* q = qb_row + (size_t)n * 32;
                    float dot = 0.0f;
                    for (int k = 0; k < 32; ++k) dot += xb[k] * (float)q[k];
                    acc[n] += fp16ToF32(smb_row[2 * n]) * dot;
                }
            }
            uint16_t* ym = Y + (size_t)m * N;
            for (int n = 0; n < N; ++n) ym[n] = f32ToFp16(acc[n]);
        }
    });
}

bool CpuQi21Engine::load(const std::string& qi21_path, bool verbose) {
    unload();
    fd_ = open(qi21_path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    if (!preadExact(fd_, &hdr_, sizeof(hdr_), 0)) { unload(); return false; }
    bool magic_ok = (memcmp(hdr_.magic, "ASFTQI21", 8) == 0 || memcmp(hdr_.magic, "QI21CL01", 8) == 0);
    if (!magic_ok || (hdr_.version != kFormatVersion && hdr_.version != kFormatVersionQ8)) {
        unload();
        return false;
    }
    threads_ = std::max(2, std::min(8, (int)std::thread::hardware_concurrency()));
    img_in_w_.resize((size_t)hdr_.dim * hdr_.in_ch);
    proj_out_w_.resize((size_t)hdr_.in_ch * hdr_.dim);
    if (!preadExact(fd_, img_in_w_.data(), img_in_w_.size() * 2, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_IMG_IN_W])) ||
        !preadExact(fd_, proj_out_w_.data(), proj_out_w_.size() * 2, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_PROJ_OUT_W]))) {
        unload();
        return false;
    }
    layer_buf_.resize(hdr_.layer_stride);
    if (verbose) printf("[CpuQi21Engine] Loaded %s (v%u, threads=%d)\n", qi21_path.c_str(), hdr_.version, threads_);
    return true;
}

void CpuQi21Engine::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    img_in_w_.clear(); img_in_w_.shrink_to_fit();
    proj_out_w_.clear(); proj_out_w_.shrink_to_fit();
    layer_buf_.clear(); layer_buf_.shrink_to_fit();
    lora_tmp_.clear(); lora_tmp_.shrink_to_fit();
}

bool CpuQi21Engine::loadLayer(int layer_idx, std::vector<uint8_t>& blob, double& io_ms) {
    auto t0 = std::chrono::steady_clock::now();
    off_t off = (off_t)(hdr_.layers_offset + (uint64_t)(layer_idx % hdr_.num_layers) * hdr_.layer_stride);
    bool ok = preadExact(fd_, blob.data(), hdr_.layer_stride, off);
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd_, off, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
    io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

bool CpuQi21Engine::computeTimestepMod(float sigma,
                                       std::vector<float>& scale1, std::vector<float>& gate1,
                                       std::vector<float>& scale2, std::vector<float>& gate2,
                                       std::vector<float>& scale_out) {
    const int D = (int)hdr_.dim;
    float emb[256];
    for (int i = 0; i < 128; ++i) {
        double freq = std::exp(-std::log(10000.0) * i / 128.0);
        double ang = (1000.0 * sigma) * freq;
        emb[i] = (float)std::cos(ang); emb[128 + i] = (float)std::sin(ang);
    }
    auto readG = [&](GlobalIdx gi, size_t elems, std::vector<uint16_t>& out) {
        out.resize(elems);
        off_t off = (off_t)(hdr_.global_offset + hdr_.global_offsets[gi]);
        bool ok = preadExact(fd_, out.data(), elems * 2, off);
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, off, (off_t)(elems * 2), POSIX_FADV_DONTNEED);
#endif
        return ok;
    };
    auto mv = [](const float* x, const uint16_t* w, float* y, int N, int K) {
        for (int n = 0; n < N; ++n) {
            float a = 0.0f;
            const uint16_t* wp = w + (size_t)n * K;
            for (int k = 0; k < K; ++k) a += x[k] * fp16ToF32(wp[k]);
            y[n] = a;
        }
    };
    std::vector<uint16_t> w;
    std::vector<float> h1(D), temb(D), st(D), mod(4 * D);
    if (!readG(G_T_LIN1_W, (size_t)D * 256, w)) return false;
    mv(emb, w.data(), h1.data(), D, 256);
    for (int i = 0; i < D; ++i) h1[i] = h1[i] / (1.0f + std::exp(-h1[i]));
    if (!readG(G_T_LIN2_W, (size_t)D * D, w)) return false;
    mv(h1.data(), w.data(), temb.data(), D, D);
    for (int i = 0; i < D; ++i) st[i] = temb[i] / (1.0f + std::exp(-temb[i]));
    if (!readG(G_MOD_W, (size_t)4 * D * D, w)) return false;
    mv(st.data(), w.data(), mod.data(), 4 * D, D);
    scale1.assign(mod.begin(), mod.begin() + D);
    gate1.assign(mod.begin() + D, mod.begin() + 2 * D);
    scale2.assign(mod.begin() + 2 * D, mod.begin() + 3 * D);
    gate2.assign(mod.begin() + 3 * D, mod.begin() + 4 * D);
    scale_out.resize(D);
    if (!readG(G_NORM_OUT_W, (size_t)D * D, w)) return false;
    mv(st.data(), w.data(), scale_out.data(), D, D);
    return true;
}

void CpuQi21Engine::runQLinear(const uint16_t* X, const uint8_t* blob, uint64_t q_off, uint64_t sm_off,
                               uint16_t* Y, int M, int N, int K) {
    const uint8_t* wq = blob + q_off;
    const uint16_t* wsm = reinterpret_cast<const uint16_t*>(blob + sm_off);
    if (hdr_.version == kFormatVersionQ8) gemmQ8W8A16Cpu(X, wq, wsm, Y, M, N, K, threads_);
    else gemmQ4W4A16Cpu(X, wq, wsm, Y, M, N, K, threads_);
}

void CpuQi21Engine::runFp16Linear(const uint16_t* X, const uint16_t* W, uint16_t* Y, int M, int N, int K, bool add) {
    parallelFor(M, threads_, [&](int ms, int me) {
        for (int m = ms; m < me; ++m) {
            const uint16_t* xm = X + (size_t)m * K;
            uint16_t* ym = Y + (size_t)m * N;
            for (int n = 0; n < N; ++n) {
                const uint16_t* wn = W + (size_t)n * K;
                float a = add ? fp16ToF32(ym[n]) : 0.0f;
                for (int k = 0; k < K; ++k) a += fp16ToF32(xm[k]) * fp16ToF32(wn[k]);
                ym[n] = f32ToFp16(a);
            }
        }
    });
}

void CpuQi21Engine::runLoRABranch(const uint16_t* X, const uint8_t* blob, uint64_t la_off, uint64_t lb_off,
                                  uint16_t* Y, int M, int N, int K) {
    if (hdr_.lora_rank == 0) return;
    int R = (int)hdr_.lora_rank;
    lora_tmp_.resize((size_t)M * R);
    runFp16Linear(X, reinterpret_cast<const uint16_t*>(blob + la_off), lora_tmp_.data(), M, R, K, false);
    runFp16Linear(lora_tmp_.data(), reinterpret_cast<const uint16_t*>(blob + lb_off), Y, M, N, R, true);
}

bool CpuQi21Engine::embedText(const float* text_hidden, int L, std::vector<uint16_t>& txt_h_fp16) {
    const int D = (int)hdr_.dim;
    size_t g_bytes = (size_t)hdr_.global_offsets[G_TXT_IN_W2] + (size_t)D * D * 2;
    std::vector<uint8_t> gtmp(g_bytes);
    if (!preadExact(fd_, gtmp.data(), g_bytes, (off_t)hdr_.global_offset)) return false;
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd_, (off_t)hdr_.global_offset, (off_t)g_bytes, POSIX_FADV_DONTNEED);
#endif
    const float* nw = reinterpret_cast<const float*>(gtmp.data() + hdr_.global_offsets[G_TXT_NORM_W]);
    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(gtmp.data() + hdr_.global_offsets[G_TXT_IN_W1]);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(gtmp.data() + hdr_.global_offsets[G_TXT_IN_W2]);
    std::vector<uint16_t> t1((size_t)L * D), t2((size_t)L * D);
    for (int m = 0; m < L; ++m) {
        const float* xp = text_hidden + (size_t)m * D;
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) sq += xp[d] * xp[d];
        float inv = 1.0f / std::sqrt(sq / D + 1e-6f);
        for (int d = 0; d < D; ++d) t1[(size_t)m * D + d] = f32ToFp16(xp[d] * inv * nw[d]);
    }
    runFp16Linear(t1.data(), w1, t2.data(), L, D, D, false);
    for (size_t i = 0; i < t2.size(); ++i) {
        float x = fp16ToF32(t2[i]);
        t2[i] = f32ToFp16(0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))));
    }
    txt_h_fp16.resize((size_t)L * D);
    runFp16Linear(t2.data(), w2, txt_h_fp16.data(), L, D, D, false);
    return true;
}

bool CpuQi21Engine::embedImage(const float* latents_fp32, int N, std::vector<uint16_t>& img_h_fp16) {
    const int D = (int)hdr_.dim, C = (int)hdr_.in_ch;
    std::vector<uint16_t> lat((size_t)N * C);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = f32ToFp16(latents_fp32[i]);
    img_h_fp16.resize((size_t)N * D);
    runFp16Linear(lat.data(), img_in_w_.data(), img_h_fp16.data(), N, D, C, false);
    return true;
}

bool CpuQi21Engine::runPrefix(const uint16_t* txt_h_fp16, int P,
                              const float* rope_cos, const float* rope_sin,
                              std::vector<std::vector<uint16_t>>& prefix_k,
                              std::vector<std::vector<uint16_t>>& prefix_v,
                              StepTimings* timings, int override_layers,
                              int b0s, int b0e, int b1s, int b1e) {
    auto t0 = std::chrono::steady_clock::now();
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, MLP = (int)hdr_.mlp_dim;
    const int nlayers = override_layers > 0 ? override_layers : (int)hdr_.num_layers;
    std::vector<float> s1, g1, s2, g2, sout;
    if (!computeTimestepMod(0.0f, s1, g1, s2, g2, sout)) return false;

    std::vector<uint16_t> h(txt_h_fp16, txt_h_fp16 + (size_t)P * D);
    std::vector<uint16_t> xn((size_t)P * D), q((size_t)P * D), k((size_t)P * D), v((size_t)P * D);
    std::vector<uint16_t> attn((size_t)P * D), proj((size_t)P * D), gu((size_t)P * MLP * 2), act((size_t)P * MLP);
    prefix_k.resize(nlayers); prefix_v.resize(nlayers);
    double io_ms = 0.0;

    for (int i = 0; i < nlayers; ++i) {
        if (!loadLayer(i, layer_buf_, io_ms)) return false;
        const uint8_t* b = layer_buf_.data();
        layerNormModCpu(h.data(), s1.data(), xn.data(), P, D, threads_);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_Q_Q], hdr_.layer_offsets[L_TO_Q_SM], q.data(), P, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_Q_LA], hdr_.layer_offsets[L_TO_Q_LB], q.data(), P, D, D);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_K_Q], hdr_.layer_offsets[L_TO_K_SM], k.data(), P, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_K_LA], hdr_.layer_offsets[L_TO_K_LB], k.data(), P, D, D);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_V_Q], hdr_.layer_offsets[L_TO_V_SM], v.data(), P, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_V_LA], hdr_.layer_offsets[L_TO_V_LB], v.data(), P, D, D);
        rmsNormRopeCpu(q.data(), reinterpret_cast<const float*>(b + hdr_.layer_offsets[L_NORM_Q]), rope_cos, rope_sin, P, H, threads_);
        rmsNormRopeCpu(k.data(), reinterpret_cast<const float*>(b + hdr_.layer_offsets[L_NORM_K]), rope_cos, rope_sin, P, H, threads_);
        prefix_k[i] = k;
        prefix_v[i] = v;
        if (i + 1 < nlayers) {
            flashAttnCpu(q.data(), nullptr, nullptr, k.data(), v.data(), attn.data(), P, 0, H, true, b0s, b0e, b1s, b1e, threads_);
            runQLinear(attn.data(), b, hdr_.layer_offsets[L_TO_OUT_Q], hdr_.layer_offsets[L_TO_OUT_SM], proj.data(), P, D, D);
            runLoRABranch(attn.data(), b, hdr_.layer_offsets[L_TO_OUT_LA], hdr_.layer_offsets[L_TO_OUT_LB], proj.data(), P, D, D);
            residualGateCpu(h.data(), proj.data(), g1.data(), P, D, threads_);
            layerNormModCpu(h.data(), s2.data(), xn.data(), P, D, threads_);
            runQLinear(xn.data(), b, hdr_.layer_offsets[L_GATE_UP_Q], hdr_.layer_offsets[L_GATE_UP_SM], gu.data(), P, MLP * 2, D);
            swigluCpu(gu.data(), act.data(), P, MLP, threads_);
            runQLinear(act.data(), b, hdr_.layer_offsets[L_MLP_OUT_Q], hdr_.layer_offsets[L_MLP_OUT_SM], proj.data(), P, D, MLP);
            residualGateCpu(h.data(), proj.data(), g2.data(), P, D, threads_);
        }
    }
    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        timings->io_ms = io_ms;
        Qi21Engine::readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

bool CpuQi21Engine::runStep(const float* latents_fp32, int N, float sigma,
                            const float* rope_cos, const float* rope_sin,
                            const std::vector<std::vector<uint16_t>>& prefix_k,
                            const std::vector<std::vector<uint16_t>>& prefix_v,
                            int P, std::vector<float>& velocity_fp32,
                            StepTimings* timings, int override_layers,
                            LiteCaTailCache* tail_cache) {
    auto t0 = std::chrono::steady_clock::now();
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, MLP = (int)hdr_.mlp_dim, C = (int)hdr_.in_ch;
    const int nlayers = override_layers > 0 ? override_layers : (int)hdr_.num_layers;
    std::vector<float> s1, g1, s2, g2, sout;
    if (!computeTimestepMod(sigma, s1, g1, s2, g2, sout)) return false;

    std::vector<uint16_t> h;
    embedImage(latents_fp32, N, h);
    std::vector<uint16_t> xn((size_t)N * D), q((size_t)N * D), k((size_t)N * D), v((size_t)N * D);
    std::vector<uint16_t> attn((size_t)N * D), proj((size_t)N * D), gu((size_t)N * MLP * 2), act((size_t)N * MLP);
    double io_ms = 0.0;

    const int run_layers = (tail_cache && tail_cache->apply && tail_cache->split_layer < nlayers)
                           ? tail_cache->split_layer : nlayers;
    std::vector<uint16_t> h_split;

    for (int i = 0; i < run_layers; ++i) {
        if (tail_cache && tail_cache->record && i == tail_cache->split_layer) h_split = h;
        if (!loadLayer(i, layer_buf_, io_ms)) return false;
        const uint8_t* b = layer_buf_.data();
        layerNormModCpu(h.data(), s1.data(), xn.data(), N, D, threads_);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_Q_Q], hdr_.layer_offsets[L_TO_Q_SM], q.data(), N, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_Q_LA], hdr_.layer_offsets[L_TO_Q_LB], q.data(), N, D, D);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_K_Q], hdr_.layer_offsets[L_TO_K_SM], k.data(), N, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_K_LA], hdr_.layer_offsets[L_TO_K_LB], k.data(), N, D, D);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_TO_V_Q], hdr_.layer_offsets[L_TO_V_SM], v.data(), N, D, D);
        runLoRABranch(xn.data(), b, hdr_.layer_offsets[L_TO_V_LA], hdr_.layer_offsets[L_TO_V_LB], v.data(), N, D, D);
        rmsNormRopeCpu(q.data(), reinterpret_cast<const float*>(b + hdr_.layer_offsets[L_NORM_Q]), rope_cos, rope_sin, N, H, threads_);
        rmsNormRopeCpu(k.data(), reinterpret_cast<const float*>(b + hdr_.layer_offsets[L_NORM_K]), rope_cos, rope_sin, N, H, threads_);
        int kv_idx = i % std::max<int>(1, (int)prefix_k.size());
        const uint16_t* kp = P > 0 ? prefix_k[kv_idx].data() : nullptr;
        const uint16_t* vp = P > 0 ? prefix_v[kv_idx].data() : nullptr;
        flashAttnCpu(q.data(), kp, vp, k.data(), v.data(), attn.data(), N, P, H, false, 0, 0, 0, 0, threads_);
        runQLinear(attn.data(), b, hdr_.layer_offsets[L_TO_OUT_Q], hdr_.layer_offsets[L_TO_OUT_SM], proj.data(), N, D, D);
        runLoRABranch(attn.data(), b, hdr_.layer_offsets[L_TO_OUT_LA], hdr_.layer_offsets[L_TO_OUT_LB], proj.data(), N, D, D);
        residualGateCpu(h.data(), proj.data(), g1.data(), N, D, threads_);
        layerNormModCpu(h.data(), s2.data(), xn.data(), N, D, threads_);
        runQLinear(xn.data(), b, hdr_.layer_offsets[L_GATE_UP_Q], hdr_.layer_offsets[L_GATE_UP_SM], gu.data(), N, MLP * 2, D);
        swigluCpu(gu.data(), act.data(), N, MLP, threads_);
        runQLinear(act.data(), b, hdr_.layer_offsets[L_MLP_OUT_Q], hdr_.layer_offsets[L_MLP_OUT_SM], proj.data(), N, D, MLP);
        residualGateCpu(h.data(), proj.data(), g2.data(), N, D, threads_);
    }

    if (tail_cache && tail_cache->record && !h_split.empty()) {
        tail_cache->tail_residual_fp32.resize(h.size());
        for (size_t k = 0; k < h.size(); ++k) tail_cache->tail_residual_fp32[k] = fp16ToF32(h[k]) - fp16ToF32(h_split[k]);
        tail_cache->anchor_gate_norm = computeGateEnergy(g1, g2);
    } else if (tail_cache && tail_cache->apply && tail_cache->tail_residual_fp32.size() == h.size()) {
        float g_ratio = std::clamp(computeGateEnergy(g1, g2) / std::max(1e-6f, tail_cache->anchor_gate_norm), 0.5f, 1.5f);
        for (size_t k = 0; k < h.size(); ++k) h[k] = f32ToFp16(fp16ToF32(h[k]) + g_ratio * tail_cache->tail_residual_fp32[k]);
    }

    layerNormModCpu(h.data(), sout.data(), xn.data(), N, D, threads_);
    std::vector<uint16_t> out16((size_t)N * C);
    runFp16Linear(xn.data(), proj_out_w_.data(), out16.data(), N, C, D, false);
    velocity_fp32.resize(out16.size());
    for (size_t i = 0; i < out16.size(); ++i) velocity_fp32[i] = fp16ToF32(out16[i]);

    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        timings->io_ms = io_ms;
        Qi21Engine::readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

bool CpuQi21Engine::denoiseSteps(const float* noise_fp32, int N,
                                 const float* rope_cos_target, const float* rope_sin_target,
                                 const std::vector<std::vector<uint16_t>>& prefix_k,
                                 const std::vector<std::vector<uint16_t>>& prefix_v,
                                 int P, int num_steps, bool use_liteca,
                                 std::vector<float>& out_latents_fp32,
                                 std::function<void(int, double)> step_cb,
                                 int override_layers) {
    auto sigmas = buildFlowSigmas(num_steps, N);
    const int nsteps = (int)sigmas.size() - 1;
    out_latents_fp32.assign(noise_fp32, noise_fp32 + (size_t)N * hdr_.in_ch);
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
                     prefix_k, prefix_v, P, vel, &tm, override_layers, tc)) return false;
        if (use_liteca && nsteps >= 4) {
            if (s == 0) { vel_prev = vel; g_prev = g_cur; }
            else if (s == 1) {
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

bool CpuQi21Engine::denoise2Step(const float* noise_fp32, int N,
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
