// src/ergo/ergo_gpu.hpp - Ergo's routed experts on the GPU (CUDA or HIP), with a VRAM blob cache.
// Only the generation path (one token) uses it; prompts stay on the CPU batch path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ergo {

class GpuExperts {
public:
    bool init(int n_embd, int n_ff_exp, double cache_gb, std::string& err);
    bool on() const;
    /// up / down are host pointers (the mapped GGUF); out gets n_embd floats.
    bool run(int il, int e, const uint8_t* up, const uint8_t* down, size_t up_bytes, size_t down_bytes,
             const float* x, float* out);
    void close();

private:
    struct Impl;
    Impl* p = nullptr;
};

}  // namespace ergo
