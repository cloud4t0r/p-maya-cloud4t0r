// src/ergo/ergo_gpu.hpp - Ergo's routed experts on the GPU (CUDA or HIP), with a VRAM blob cache.
// Only the generation path (one token) uses it; prompts stay on the CPU batch path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ergo {

class GpuExperts {
public:
    /// type: the routed experts' ggml type (16 IQ2_XXS, 19 IQ1_S, ... - the ds4_iq kernels').
    bool init(int n_embd, int n_ff_exp, double cache_gb, int type, std::string& err);
    bool on() const;
    /// up / down are host pointers (the mapped GGUF); out gets n_embd floats.
    bool run(int il, int e, const uint8_t* up, const uint8_t* down, size_t up_bytes, size_t down_bytes,
             const float* x, float* out);
    /// A layer's routed experts in one go: one mv over the batched up rows, one over the down rows, the activations
    /// between them on the device (no per-expert launch).  out gets ng * n_embd floats, group i's at i * n_embd.
    struct Expert {
        int e = 0;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        size_t up_bytes = 0, down_bytes = 0;
    };
    bool run_group(int il, const Expert* g, int ng, const float* x, float* out);
    /// --expert-profile: copy one expert into its device's VRAM cache (its share of --vram-cache-gb); false: no room.
    bool pin(int il, int e, const uint8_t* up, const uint8_t* down, size_t up_bytes, size_t down_bytes);
    void close();

private:
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace ergo
