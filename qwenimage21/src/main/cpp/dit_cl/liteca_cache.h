#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace qi21 {

// LiteCa (Memory-Efficient Feature Caching for Diffusion Acceleration, NYCU / ICLR 2027)
// Lightweight mobile C++ implementation:
// - 4-step Lightning: Full-step LiteCa skip on Step 2/4 using AdaLN gate-norm transport
//   + Taylor-1 extrapolation + Test-Time Correction (TTC) fitted between Anchor Steps 0 & 1.
// - 2-step DMD2: Tail-block LiteCa residual cache (layers [split..31]) recorded on Step 0
//   and transported with exact AdaLN gate ratio onto Step 1.
struct LiteCaTailCache {
    int split_layer = 26;       // record H_end - H_split on Step 0, reuse on Step 1
    bool record = false;
    bool apply = false;
    float anchor_gate_norm = 1.0f;
    std::vector<float> tail_residual_fp32;  // [N * D]
};

inline float computeGateEnergy(const std::vector<float>& g1, const std::vector<float>& g2) {
    double sum = 0.0;
    size_t n = std::min(g1.size(), g2.size());
    for (size_t i = 0; i < n; ++i) {
        sum += std::fabs((double)g1[i]) + std::fabs((double)g2[i]);
    }
    return n > 0 ? (float)(sum / (2.0 * n)) : 1.0f;
}

inline std::vector<float> buildFlowSigmas(int num_steps, int seq_len) {
    if (num_steps <= 2) {
        return {1.0f, 0.5f, 0.0f};
    }
    // LightX2V Qwen-Image-2.1-Lightning 4-step dynamic exponential shifting
    // (base_shift=0.5, max_shift=0.9, base_image_seq_len=256, max_image_seq_len=8192)
    float frac = std::clamp(((float)seq_len - 256.0f) / (8192.0f - 256.0f), 0.0f, 1.0f);
    float mu = 0.5f + 0.4f * frac;
    float exp_mu = std::exp(mu);
    std::vector<float> sigmas;
    sigmas.reserve((size_t)num_steps + 1);
    for (int i = 0; i < num_steps; ++i) {
        float t = 1.0f - (float)i / (float)num_steps;
        float s = (t >= 1.0f) ? 1.0f : (exp_mu / (exp_mu + (1.0f / t - 1.0f)));
        sigmas.push_back(s);
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

// Compute LiteCa Test-Time Correction (TTC) least-squares scalar alpha fitting
// transported v_prev to v_cur: alpha = <v_cur, g_ratio * v_prev> / ||g_ratio * v_prev||^2
inline float fitLiteCaTTC(const std::vector<float>& v_prev,
                          const std::vector<float>& v_cur,
                          float g_ratio) {
    double num = 0.0, den = 0.0;
    size_t n = std::min(v_prev.size(), v_cur.size());
    for (size_t i = 0; i < n; ++i) {
        double p = (double)v_prev[i] * (double)g_ratio;
        double c = (double)v_cur[i];
        num += c * p;
        den += p * p;
    }
    if (den < 1e-12) return 1.0f;
    float alpha = (float)(num / den);
    return std::clamp(alpha, 0.75f, 1.25f);
}

// Reconstruct skipped step velocity using LiteCa AdaLN gate transport + TTC + Taylor-1
inline void forecastLiteCaVelocity(const std::vector<float>& v_prev,
                                   const std::vector<float>& v_cur,
                                   float g_ratio,
                                   float alpha_ttc,
                                   std::vector<float>& v_out) {
    size_t n = v_cur.size();
    v_out.resize(n);
    float scale = alpha_ttc * g_ratio;
    for (size_t i = 0; i < n; ++i) {
        float dv = (i < v_prev.size()) ? (v_cur[i] - v_prev[i]) : 0.0f;
        v_out[i] = scale * v_cur[i] + 0.30f * dv;
    }
}

}  // namespace qi21
