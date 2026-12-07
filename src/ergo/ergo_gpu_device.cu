// src/ergo/ergo_gpu_device.cu - Ergo's routed experts on the GPU (CUDA or HIP), with a
// VRAM blob cache.  The cache is split across every visible device; an expert is
// assigned to one of them, so both cards hold a share and both compute their half.
#include "ergo_gpu.hpp"

#if defined(MAYA_ERGO_GPU)
#include "ds4/ds4_iq.cuh"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

__global__ void quant_q8_kernel(const float* __restrict__ x, int k, int8_t* __restrict__ q,
                                float* __restrict__ d) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = k / 32;
    if (b >= nb) return;
    const float* xb = x + b * 32;
    float mx = 0.f;
    for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf(xb[j]));
    const float sc = mx / 127.f;
    d[b] = sc;
    const float inv = sc != 0.f ? 1.f / sc : 0.f;
    for (int j = 0; j < 32; ++j) {
        const float v = xb[j] * inv;
        q[b * 32 + j] = (int8_t) (v >= 0.f ? (int) (v + 0.5f) : (int) (v - 0.5f));
    }
}

__global__ void relu2_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}

}  // namespace

namespace ergo {

struct GpuExperts::Impl {
    int n_embd = 0, n_ff_exp = 0;
    int type = 16;                      // the experts' ggml type (16 IQ2_XXS, 19 IQ1_S)
    size_t up_rb = 0, dn_rb = 0;
    size_t blob = 0;                    // one expert's up + down bytes
    std::mutex mu;
    bool ok = false;
    static constexpr int kGrp = 8;      // a token's routed experts, one mv each

    struct Dev {
        int id = 0;
        size_t cache_max = 0, cache_used = 0;
        uint8_t* cache = nullptr;
        uint8_t* stage = nullptr;
        size_t stage_bytes = 0;
        uint8_t* stage8 = nullptr;      // kGrp experts' weights when they are not cached
        void* hpin = nullptr;           // their pinned host staging (the DMA reads it)
        float* hout = nullptr;          // kGrp * n_embd: the batched down results, on the host
        std::unordered_map<int64_t, size_t> slots;
        float *dx = nullptr, *dup = nullptr, *ddn = nullptr;
        int8_t *dxq = nullptr, *dhq = nullptr;
        float *dxd = nullptr, *dhd = nullptr;
    };
    std::vector<Dev> devs;
};

bool GpuExperts::init(int n_embd, int n_ff_exp, double cache_gb, int type, std::string& err) {
    if (p) return p->ok;
    p = new Impl;
    p->n_embd = n_embd;
    p->n_ff_exp = n_ff_exp;
    p->type = type;
    p->up_rb = maya::ds4::gguf::iq::row_bytes(type, n_embd);
    p->dn_rb = maya::ds4::gguf::iq::row_bytes(type, n_ff_exp);
    if (p->up_rb == 0 || p->dn_rb == 0) {
        err = "type " + std::to_string(type) + " has no GPU rows";
        return false;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        err = "no CUDA/HIP device";
        return false;
    }
    count = std::min(count, 8);
    const size_t blob = (size_t) n_ff_exp * p->up_rb + (size_t) n_embd * p->dn_rb;
    p->blob = blob;
    const size_t per_cache = cache_gb > 0 ? (size_t) (cache_gb * 1e9) / (size_t) count : 0;
    p->devs.resize((size_t) count);
    for (int i = 0; i < count; ++i) {
        Impl::Dev& d = p->devs[(size_t) i];
        d.id = i;
        if (cudaSetDevice(i) != cudaSuccess) {
            err = "cudaSetDevice failed";
            return false;
        }
        if (per_cache >= blob && cudaMalloc(&d.cache, per_cache) == cudaSuccess) d.cache_max = per_cache;
        if (cudaMalloc(&d.stage, blob) != cudaSuccess) {
            err = "cudaMalloc(stage) failed";
            return false;
        }
        d.stage_bytes = blob;
        if (cudaMalloc(&d.stage8, (size_t) Impl::kGrp * blob) != cudaSuccess) {
            err = "cudaMalloc(stage8) failed";
            return false;
        }
        if (cudaHostAlloc(&d.hpin, (size_t) Impl::kGrp * blob, cudaHostAllocDefault) != cudaSuccess) d.hpin = nullptr;
        if (cudaMalloc(&d.dx, (size_t) n_embd * 4) != cudaSuccess ||
            cudaMalloc(&d.dxq, (size_t) n_embd) != cudaSuccess ||
            cudaMalloc(&d.dxd, (size_t) (n_embd / 32) * 4) != cudaSuccess ||
            cudaMalloc(&d.dup, (size_t) Impl::kGrp * n_ff_exp * 4) != cudaSuccess ||
            cudaMalloc(&d.dhq, (size_t) Impl::kGrp * n_ff_exp) != cudaSuccess ||
            cudaMalloc(&d.dhd, (size_t) Impl::kGrp * (n_ff_exp / 32) * 4) != cudaSuccess ||
            cudaMalloc(&d.ddn, (size_t) Impl::kGrp * n_embd * 4) != cudaSuccess) {
            err = "cudaMalloc(scratch) failed";
            return false;
        }
        d.hout = (float*) malloc((size_t) Impl::kGrp * n_embd * sizeof(float));
        if (d.hout == nullptr) {
            err = "malloc(hout) failed";
            return false;
        }
    }
    p->ok = true;
    return true;
}

bool GpuExperts::on() const { return p && p->ok; }

bool GpuExperts::run(int il, int e, const uint8_t* up, const uint8_t* down, size_t up_bytes, size_t down_bytes,
                     const float* x, float* out) {
    if (!p || !p->ok || p->devs.empty()) return false;
    std::lock_guard<std::mutex> lock(p->mu);
    const size_t di = (size_t) (((int64_t) il * 1315423911 + e) % (int64_t) p->devs.size());
    Impl::Dev& d = p->devs[di];
    if (cudaSetDevice(d.id) != cudaSuccess) return false;
    const int64_t key = ((int64_t) il << 32) | (uint32_t) e;
    const size_t need = up_bytes + down_bytes;
    uint8_t* dev = d.stage;
    auto it = d.slots.find(key);
    if (it != d.slots.end()) {
        dev = d.cache + it->second;
    } else if (d.cache && d.cache_used + need <= d.cache_max) {
        const size_t off = d.cache_used;
        d.cache_used += need;
        d.slots.emplace(key, off);
        dev = d.cache + off;
        if (cudaMemcpy(dev, up, up_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dev + up_bytes, down, down_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    } else {
        if (need > d.stage_bytes) return false;
        if (cudaMemcpy(dev, up, up_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dev + up_bytes, down, down_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    }
    if (cudaMemcpy(d.dx, x, (size_t) p->n_embd * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int nb = p->n_embd / 32;
    quant_q8_kernel<<<(nb + 255) / 256, 256>>>(d.dx, p->n_embd, d.dxq, d.dxd);
    maya::ds4::gguf::iq::MvJob ju;
    ju.w = dev;
    ju.ld = p->up_rb;
    ju.type = p->type;
    ju.k = p->n_embd;
    ju.n = p->n_ff_exp;
    ju.ncol = 1;
    ju.xq = d.dxq;
    ju.xd = d.dxd;
    ju.y = d.dup;
    if (!maya::ds4::gguf::iq::mv(&ju, 1, 0)) return false;
    const int nf = p->n_ff_exp;
    relu2_kernel<<<(nf + 255) / 256, 256>>>(d.dup, nf);
    quant_q8_kernel<<<((nf / 32) + 255) / 256, 256>>>(d.dup, nf, d.dhq, d.dhd);
    maya::ds4::gguf::iq::MvJob jd;
    jd.w = dev + up_bytes;
    jd.ld = p->dn_rb;
    jd.type = p->type;
    jd.k = nf;
    jd.n = p->n_embd;
    jd.ncol = 1;
    jd.xq = d.dhq;
    jd.xd = d.dhd;
    jd.y = d.ddn;
    if (!maya::ds4::gguf::iq::mv(&jd, 1, 0)) return false;
    if (cudaMemcpy(out, d.ddn, (size_t) p->n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    return true;
}

bool GpuExperts::run_group(int il, const Expert* g, int ng, const float* x, float* out) {
    if (!p || !p->ok || p->devs.empty() || ng <= 0 || ng > Impl::kGrp) return false;
    std::lock_guard<std::mutex> lock(p->mu);
    for (size_t di = 0; di < p->devs.size(); ++di) {
        int idx[Impl::kGrp];
        int m = 0;
        for (int i = 0; i < ng; ++i) {
            const size_t dn = (size_t) (((int64_t) il * 1315423911 + g[i].e) % (int64_t) p->devs.size());
            if (dn == di) idx[m++] = i;
        }
        if (m == 0) continue;
        Impl::Dev& d = p->devs[di];
        if (cudaSetDevice(d.id) != cudaSuccess) return false;
        const uint8_t* wup[Impl::kGrp];
        const uint8_t* wdn[Impl::kGrp];
        for (int j = 0; j < m; ++j) {
            const Expert& e = g[idx[j]];
            const int64_t key = ((int64_t) il << 32) | (uint32_t) e.e;
            const size_t need = e.up_bytes + e.down_bytes;
            auto it = d.slots.find(key);
            uint8_t* dev = nullptr;
            if (it != d.slots.end()) {
                dev = d.cache + it->second;
            } else if (d.cache && d.cache_used + need <= d.cache_max) {
                const size_t off = d.cache_used;
                d.cache_used += need;
                d.slots.emplace(key, off);
                dev = d.cache + off;
                if (cudaMemcpy(dev, e.up, e.up_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(dev + e.up_bytes, e.down, e.down_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
            } else {
                dev = d.stage8 + (size_t) j * p->blob;
                if (d.hpin) {
                    uint8_t* pin = (uint8_t*) d.hpin + (size_t) j * p->blob;
                    std::memcpy(pin, e.up, e.up_bytes);
                    std::memcpy(pin + e.up_bytes, e.down, e.down_bytes);
                    if (cudaMemcpyAsync(dev, pin, need, cudaMemcpyHostToDevice, 0) != cudaSuccess) return false;
                } else if (cudaMemcpy(dev, e.up, e.up_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                           cudaMemcpy(dev + e.up_bytes, e.down, e.down_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
            }
            wup[j] = dev;
            wdn[j] = dev + e.up_bytes;
        }
        if (cudaMemcpy(d.dx, x, (size_t) p->n_embd * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        const int nb = p->n_embd / 32;
        quant_q8_kernel<<<(nb + 255) / 256, 256>>>(d.dx, p->n_embd, d.dxq, d.dxd);
        const int nf = p->n_ff_exp;
        maya::ds4::gguf::iq::MvJob ju[Impl::kGrp];
        for (int j = 0; j < m; ++j) {
            ju[j].w = wup[j];
            ju[j].ld = p->up_rb;
            ju[j].type = p->type;
            ju[j].k = p->n_embd;
            ju[j].n = nf;
            ju[j].ncol = 1;
            ju[j].xq = d.dxq;
            ju[j].xd = d.dxd;
            ju[j].y = d.dup + (size_t) j * nf;
        }
        if (!maya::ds4::gguf::iq::mv(ju, m, 0)) return false;
        relu2_kernel<<<(m * nf + 255) / 256, 256>>>(d.dup, m * nf);
        quant_q8_kernel<<<((m * nf / 32) + 255) / 256, 256>>>(d.dup, m * nf, d.dhq, d.dhd);
        maya::ds4::gguf::iq::MvJob jd[Impl::kGrp];
        for (int j = 0; j < m; ++j) {
            jd[j].w = wdn[j];
            jd[j].ld = p->dn_rb;
            jd[j].type = p->type;
            jd[j].k = nf;
            jd[j].n = p->n_embd;
            jd[j].ncol = 1;
            jd[j].xq = d.dhq + (size_t) j * nf;
            jd[j].xd = d.dhd + (size_t) j * (nf / 32);
            jd[j].y = d.ddn + (size_t) j * p->n_embd;
        }
        if (!maya::ds4::gguf::iq::mv(jd, m, 0)) return false;
        if (cudaMemcpy(d.hout, d.ddn, (size_t) m * p->n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (int j = 0; j < m; ++j)
            std::memcpy(out + (size_t) idx[j] * p->n_embd, d.hout + (size_t) j * p->n_embd,
                        (size_t) p->n_embd * sizeof(float));
    }
    return true;
}

bool GpuExperts::pin(int il, int e, const uint8_t* up, const uint8_t* down, size_t up_bytes, size_t down_bytes) {
    if (!p || !p->ok || p->devs.empty()) return false;
    std::lock_guard<std::mutex> lock(p->mu);
    const size_t di = (size_t) (((int64_t) il * 1315423911 + e) % (int64_t) p->devs.size());
    Impl::Dev& d = p->devs[di];
    const size_t need = up_bytes + down_bytes;
    if (!d.cache || d.cache_used + need > d.cache_max) return false;
    if (cudaSetDevice(d.id) != cudaSuccess) return false;
    const size_t off = d.cache_used;
    d.cache_used += need;
    d.slots.emplace(((int64_t) il << 32) | (uint32_t) e, off);
    if (d.hpin) {
        std::memcpy(d.hpin, up, up_bytes);
        std::memcpy((uint8_t*) d.hpin + up_bytes, down, down_bytes);
        if (cudaMemcpy(d.cache + off, d.hpin, need, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    } else if (cudaMemcpy(d.cache + off, up, up_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
               cudaMemcpy(d.cache + off + up_bytes, down, down_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    return true;
}

void GpuExperts::close() {
    if (!p) return;
    for (auto& d : p->devs) {
        if (cudaSetDevice(d.id) != cudaSuccess) continue;
        if (d.cache) cudaFree(d.cache);
        if (d.stage) cudaFree(d.stage);
        if (d.stage8) cudaFree(d.stage8);
        if (d.hpin) cudaFreeHost(d.hpin);
        if (d.hout) free(d.hout);
        if (d.dx) cudaFree(d.dx);
        if (d.dxq) cudaFree(d.dxq);
        if (d.dxd) cudaFree(d.dxd);
        if (d.dup) cudaFree(d.dup);
        if (d.dhq) cudaFree(d.dhq);
        if (d.dhd) cudaFree(d.dhd);
        if (d.ddn) cudaFree(d.ddn);
    }
    delete p;
    p = nullptr;
}

}  // namespace ergo
#endif
