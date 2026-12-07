// src/ergo/ergo_cpu.cpp - POC: Amazon Ergo (ergo) on the CPU, experts read where they
// lie in the mapped GGUF (no 285 GB copy).  One token at a time, greedy.
//
//   maya-ergo-cpu --model <first shard> --ids 1,2,3 --n 8 [--ctx 2048]
//
// The forward follows llama.cpp's src/models/ergo.cpp:
//   attn -> post-norm + residual scale; ffn -> post-norm + residual scale;
//   routed experts: sigmoid top-k, squared ReLU, per-expert output RMSNorm, scaled sum;
//   shared expert: squared ReLU + output RMSNorm.
#include "maya/artifact/gguf_reader.hpp"
#include "ergo_gpu.hpp"
#include "ds4/ds4_gguf_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

using maya::GgufFile;
using maya::TensorInfo;

constexpr float kSqrt2 = 1.4142135623730951f;

#if defined(MAYA_ERGO_GPU)
constexpr const char* kEngineName = "maya-ergo";
#else
constexpr const char* kEngineName = "maya-ergo-cpu";
#endif

// f16 for the KV cache: it halves the bytes (1M tokens is 137 GB in f32, 69 GB
// here), and only the 16 global layers keep the whole context (the 48 sliding
// ones keep a window of n_swa tokens, in a ring).
inline uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) return (uint16_t) (sign | 0x7C00u | (abs > 0x7F800000u ? 0x200u : 0u));
    const int32_t exp = (int32_t) (abs >> 23) - 127;
    uint32_t man = abs & 0x7FFFFFu;
    if (exp > 15) return (uint16_t) (sign | 0x7C00u);
    if (exp >= -14) {
        uint32_t m = man >> 13;
        const uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++m;      // round to nearest even
        uint32_t e = (uint32_t) (exp + 15);
        if (m & 0x400u) { m = 0; ++e; }
        if (e >= 31) return (uint16_t) (sign | 0x7C00u);
        return (uint16_t) (sign | (e << 10) | m);
    }
    if (exp < -24) return (uint16_t) sign;
    man |= 0x800000u;
    const int shift = -14 - exp + 13;
    uint32_t m = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (m & 1u))) ++m;
    return (uint16_t) (sign | m);
}

inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// Q1_0 (ggml type 41): 128 values a block, an f16 scale d then 16 bytes of sign bits - bit j of a byte: 1 -> +d,
// 0 -> -d (ggml's dequantize_row_q1_0: bit_offset = j % 8, little end first).  A row's dot is d * sum(+-x), so the
// signs are one xor with a mask of x's sign bits and the block's scale multiplies the sum once.
#if defined(__x86_64__) || defined(__i386__)
#define MAYA_ERGO_X86 1
#endif

#if defined(MAYA_ERGO_X86)
struct Q1SignTable {
    uint32_t w[256][8];
    Q1SignTable() {
        for (int b = 0; b < 256; ++b)
            for (int j = 0; j < 8; ++j) w[b][j] = ((b >> j) & 1u) ? 0u : 0x80000000u;
    }
};
inline const Q1SignTable& q1_sign_table() { static const Q1SignTable t; return t; }

__attribute__((target("avx2"))) inline float dot_q1_0_avx2(const uint8_t* p, const float* x, int64_t k) {
    const uint32_t (*tab)[8] = q1_sign_table().w;
    float s = 0.f;
    for (int64_t b = 0; b < k; b += 128, p += 18, x += 128) {
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const uint8_t* qs = p + 2;
        __m256 acc = _mm256_setzero_ps();
        for (int t = 0; t < 16; ++t) {
            const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tab[qs[t]]));
            const __m256 xv = _mm256_loadu_ps(x + t * 8);
            acc = _mm256_add_ps(acc, _mm256_xor_ps(xv, _mm256_castsi256_ps(m)));
        }
        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        s += _mm_cvtss_f32(lo) * h2f(dh);
    }
    return s;
}
#endif

inline float dot_q1_0_scalar(const uint8_t* p, const float* x, int64_t k) {
    float s = 0.f;
    for (int64_t b = 0; b < k; b += 128, p += 18, x += 128) {
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const uint8_t* qs = p + 2;
        float acc = 0.f;
        for (int t = 0; t < 16; ++t) {
            const uint8_t byte = qs[t];
            for (int j = 0; j < 8; ++j) acc += ((byte >> j) & 1u) ? x[t * 8 + j] : -x[t * 8 + j];
        }
        s += h2f(dh) * acc;
    }
    return s;
}

inline float dot_q1_0(const uint8_t* p, const float* x, int64_t k) {
#if defined(MAYA_ERGO_X86)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2) return dot_q1_0_avx2(p, x, k);
#endif
    return dot_q1_0_scalar(p, x, k);
}

struct TensorRef {
    const GgufFile* file = nullptr;
    const TensorInfo* info = nullptr;
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0;
    uint64_t off = 0;   // absolute file offset of the tensor's first byte (the direct reads')
    int fi = 0;         // its file's index in Ergo::files
};

struct Ergo {
    std::vector<std::unique_ptr<GgufFile>> files;
    std::map<std::string, TensorRef> t;
    int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_ff = 0, n_ff_exp = 0, n_ff_shexp = 0, n_expert = 0, n_used = 0;
    int n_vocab = 0, n_dense = 1, ctx = 2048, n_swa = 0;
    float eps = 1e-6f, rope_base = 1e6f, w_scale = 1.0f;
    bool w_norm = true;
    std::vector<bool> swa;
    int eos = -1;

    // scratch
    std::vector<float> x, xn, q, k, v, attn, tmp, ffn, moe, sh, h, logits, sc;
    bool kv_f32 = false;                   // (--kv-f32: the baseline; f16 is the default)
    std::unique_ptr<uint16_t[]> kv;        // f16: [layer][K,V][kv_head][cap][head_dim] (not zeroed)
    std::unique_ptr<float[]> kvf;          // f32, --kv-f32
    std::vector<int64_t> kv_cap, kv_off;   // per layer: tokens kept, base index in kv
    int64_t pos = 0;
    int threads = 8;
    // A persistent pool for the dense, attention and shared-expert matvecs: their rows are split
    // across it, so a many-core PC is used.  (The routed experts still run one thread each.)
    std::vector<std::thread> pool_workers;
    std::mutex pool_mu;
    std::condition_variable pool_cv, pool_done;
    const std::function<void(int)>* pool_job = nullptr;
    int pool_total = 0, pool_next = 0, pool_active = 0, pool_n = 0;
    uint64_t pool_gen = 0;
    bool pool_stop = false;
    double vram_gb = 0.0;
    ergo::GpuExperts gpu;
    // The RAM expert cache (--ssd-cache, DS4's name; --expert-cache-gb, the old one).  A slot holds one expert's up
    // and down rows; LRU (or LFU by heat) picks the one that gives way, so a hot expert can take a cold one's place -
    // the page cache knows none of that, and the model does not fit beside it.
    size_t cache_max = 0;   // bytes at most (0: off)
    size_t cache_bytes = 0;
    bool cache_auto = false;   // --ssd-cache auto: RAM free less a margin
    bool cache_direct = true;  // O_DIRECT reads into the slots (MAYA_ERGO_DIRECT=0: through the page cache)
    int cache_policy = 0;   // 0 lru, 1 lfu
    size_t expert_bytes = 0;   // one pass over every routed expert (auto's cap)
    std::mutex cache_mu;
    struct Cached {
        std::vector<uint8_t> up, down;   // room for a 4096-byte alignment
        size_t up_lead = 0, dn_lead = 0; // where the matrix starts in the aligned read
        uint8_t* up_ptr = nullptr;       // the aligned start (up.data() when the read is not direct)
        uint8_t* dn_ptr = nullptr;
        int64_t key = -1;
        int prev = -1, next = -1;   // the LRU list (head: the most recently used)
        uint32_t heat = 0;
        bool loading = false;       // a reader is filling it: this token reads the mapping instead of waiting
        uint64_t epoch = 0;         // the layer fetch that last used it (never a victim in the same layer)
    };
    std::vector<Cached> cache_slots;
    std::unordered_map<int64_t, int> cache_index;
    int lru_head = -1, lru_tail = -1;
    uint64_t cache_hits = 0, cache_misses = 0, cache_evicted = 0;
    uint64_t cache_epoch = 0;   // bumped for every layer's fetch: its slots are in use, not victims
    std::vector<int> direct_fd;   // per file: O_RDONLY|O_DIRECT (-1: none)
    // The router's picks, [n_layer * n_expert] uint32 (--profile-out writes them, --expert-profile reads them back to
    // pin the hottest experts in VRAM).
    std::vector<uint32_t> prof;
    std::vector<uint32_t> profile_in;
    std::string prof_out;       // --profile-out (empty: not written)
    std::string profile_path;   // --expert-profile (empty: none)

    static uint64_t ram_avail_bytes() {
#if defined(__linux__)
        std::ifstream f("/proc/meminfo");
        std::string k, u;
        uint64_t v = 0;
        while (f >> k >> v >> u)
            if (k == "MemAvailable:") return v * 1024ull;
        return 0;
#else
        return 0;
#endif
    }

    void profile_write() const {
        if (prof_out.empty() || prof.empty()) return;
        std::ofstream f(prof_out, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "%s: cannot write %s\n", kEngineName, prof_out.c_str());
            return;
        }
        f.write(reinterpret_cast<const char*>(prof.data()), (std::streamsize) prof.size() * 4);
        std::fprintf(stderr, "%s: profile written to %s\n", kEngineName, prof_out.c_str());
    }

    // --expert-profile: the router's counts, and the hottest experts pinned in the VRAM cache (--vram-cache-gb).
    void profile_load_and_pin() {
        if (profile_path.empty() || !gpu.on()) return;
        std::ifstream f(profile_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "%s: cannot read %s\n", kEngineName, profile_path.c_str());
            return;
        }
        std::vector<uint32_t> counts((size_t) n_layer * (size_t) n_expert, 0);
        f.read(reinterpret_cast<char*>(counts.data()), (std::streamsize) counts.size() * 4);
        if (!f) {
            std::fprintf(stderr, "%s: %s is shorter than %zu entries\n", kEngineName, profile_path.c_str(),
                         counts.size());
            return;
        }
        uint64_t total = 0;
        for (uint32_t c : counts) total += c;
        if (total == 0) {
            std::fprintf(stderr, "%s: the profile is empty\n", kEngineName);
            return;
        }
        std::vector<uint32_t> order(counts.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (uint32_t) i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
        int ue = 1, ub = 1, de = 1, db = 1;
        maya::block_geometry(at("blk." + std::to_string(n_dense) + ".ffn_up_exps.weight").type, ue, ub);
        maya::block_geometry(at("blk." + std::to_string(n_dense) + ".ffn_down_exps.weight").type, de, db);
        const size_t upb = (size_t) (n_embd / ue) * (size_t) ub * (size_t) n_ff_exp;
        const size_t dnb = (size_t) (n_ff_exp / de) * (size_t) db * (size_t) n_embd;
        const size_t blob = upb + dnb;
        const size_t budget = (size_t) (vram_gb * 1e9);
        uint64_t pinned = 0, top = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            if (!counts[order[i]]) break;
            if (pinned + blob > budget) break;
            const int il = (int) (order[i] / (uint32_t) n_expert);
            const int e = (int) (order[i] % (uint32_t) n_expert);
            const std::string b = "blk." + std::to_string(il) + ".";
            const TensorRef& up = at(b + "ffn_up_exps.weight");
            const TensorRef& down = at(b + "ffn_down_exps.weight");
            if (gpu.pin(il, e, up.data + (size_t) e * upb, down.data + (size_t) e * dnb, upb, dnb)) {
                pinned += blob;
                top += counts[order[i]];
            }
        }
        std::fprintf(stderr, "%s: profile: %llu experts pinned (%.1f GB), %.1f%% of %llu picks\n", kEngineName,
                     (unsigned long long) (pinned / blob), (double) pinned / 1e9,
                     100.0 * (double) top / (double) total, (unsigned long long) total);
    }

    void load(const std::string& first) {
        // open the first shard and every shard it names (split.count)
        files.emplace_back(std::make_unique<GgufFile>(first));
        const auto* split = files[0]->get("split.count");
        int n_split = split ? (int) split->u : 1;
        std::string first_path = first;
        const size_t dash = first_path.rfind("-00001-of-");
        const size_t of = first_path.find("-of-", dash);
        if (dash != std::string::npos && of != std::string::npos) {
            const std::string prefix = first_path.substr(0, dash);
            const std::string tail = first_path.substr(of + 4);   // "00007.gguf"
            for (int i = 2; i <= n_split; ++i) {
                char num[16];
                std::snprintf(num, sizeof(num), "%05d", i);
                files.emplace_back(std::make_unique<GgufFile>(prefix + "-" + num + "-of-" + tail));
            }
        }
        for (size_t fi = 0; fi < files.size(); ++fi) {
            const GgufFile& f = *files[fi];
            for (const auto& ti : f.tensors()) {
                TensorRef r;
                r.file = &f;
                r.info = &ti;
                r.data = f.tensor_data(ti);
                r.type = ti.type;
                r.ne0 = ti.shape.size() > 0 ? (int64_t) ti.shape[0] : 1;
                r.ne1 = ti.shape.size() > 1 ? (int64_t) ti.shape[1] : 1;
                r.ne2 = ti.shape.size() > 2 ? (int64_t) ti.shape[2] : 1;
                r.off = f.data_start() + ti.offset;
                r.fi = (int) fi;
                t.emplace(ti.name, r);
            }
        }
        // the unbuffered handles the expert slots read through (--ssd-cache; a file system that refuses O_DIRECT
        // keeps -1 and the slots copy from the mapping instead)
        {
            const char* e = std::getenv("MAYA_ERGO_DIRECT");
            cache_direct = !(e && e[0] == '0');
            for (auto& f : files) {
                int fd = -1;
#if defined(__linux__)
                if (cache_direct) fd = ::open(f->path().c_str(), O_RDONLY | O_DIRECT);
#else
                (void) f;
#endif
                direct_fd.push_back(fd);
            }
        }
        const GgufFile& g = *files[0];
        auto num = [&](const char* k, double d = -1) -> double {
            const auto* v = g.get(k);
            if (!v) {
                if (d < 0) throw std::runtime_error(std::string("missing ") + k);
                return d;
            }
            return v->num();
        };
        n_layer = (int) num("ergo.block_count");
        n_embd = (int) num("ergo.embedding_length");
        n_head = (int) num("ergo.attention.head_count");
        n_head_kv = (int) num("ergo.attention.head_count_kv");
        head_dim = (int) num("ergo.attention.key_length");
        n_ff = (int) num("ergo.feed_forward_length");
        n_ff_exp = (int) num("ergo.expert_feed_forward_length");
        n_ff_shexp = (int) num("ergo.expert_shared_feed_forward_length", n_ff_exp);
        n_expert = (int) num("ergo.expert_count");
        n_used = (int) num("ergo.expert_used_count");
        n_dense = (int) num("ergo.leading_dense_block_count", 1);
        n_swa = (int) num("ergo.attention.sliding_window", 0);
        eps = (float) num("ergo.attention.layer_norm_rms_epsilon", 1e-6);
        rope_base = (float) num("ergo.rope.freq_base", 1e4);
        w_scale = (float) num("ergo.expert_weights_scale", 1.0);
        const auto* wn = g.get("ergo.expert_weights_norm");
        w_norm = wn ? (wn->u != 0) : true;
        const auto* eosv = g.get("tokenizer.ggml.eos_token_id");
        eos = eosv ? (int) eosv->u : -1;
        n_vocab = (int) t.at("token_embd.weight").ne1;
        prof.assign((size_t) n_layer * (size_t) n_expert, 0);
        // one pass over the routed experts, what --ssd-cache auto's cap is
        {
            const std::string b = "blk." + std::to_string(n_dense) + ".";
            int e1 = 1, b1 = 1, e2 = 1, b2 = 1;
            maya::block_geometry(at(b + "ffn_up_exps.weight").type, e1, b1);
            maya::block_geometry(at(b + "ffn_down_exps.weight").type, e2, b2);
            const size_t upb = (size_t) (n_embd / e1) * (size_t) b1 * (size_t) n_ff_exp;
            const size_t dnb = (size_t) (n_ff_exp / e2) * (size_t) b2 * (size_t) n_embd;
            expert_bytes = (size_t) (n_layer - n_dense) * (size_t) n_expert * (upb + dnb);
        }
        if (vram_gb > 0.0) {
            std::string gerr;
            const int etype = (int) at("blk." + std::to_string(n_dense) + ".ffn_up_exps.weight").type;
            if (!gpu.init(n_embd, n_ff_exp, vram_gb, etype, gerr))
                std::fprintf(stderr, "%s: GPU experts off (%s)\n", kEngineName, gerr.c_str());
        }
        if (cache_auto) {
            const uint64_t avail = ram_avail_bytes();
            const uint64_t room = 12ull << 30;
            uint64_t b = avail > room ? avail - room : 0;
            if (b > expert_bytes) b = expert_bytes;
            cache_max = b >= (4ull << 30) ? (size_t) b : 0;
        }
        if (cache_max > 0)
            std::fprintf(stderr, "%s: expert cache %.1f GB (%s%s), %zu experts a pass\n", kEngineName,
                         (double) cache_max / 1e9, cache_policy == 1 ? "lfu" : "lru",
                         cache_auto ? ", auto" : "", expert_bytes ? cache_max / (expert_bytes / (size_t) ((n_layer - n_dense) * n_expert)) : 0);
        profile_load_and_pin();
        const auto* sw = g.get("ergo.attention.sliding_window_pattern");
        if (sw) {
            for (const auto& it : sw->items) swa.push_back(it.u != 0);
        }
        if ((int) swa.size() < n_layer) swa.resize((size_t) n_layer, true);

        x.assign((size_t) n_embd, 0.f);
        xn.assign((size_t) n_embd, 0.f);
        q.assign((size_t) n_head * head_dim + 2 * n_head_kv * head_dim, 0.f);
        k.assign((size_t) n_head_kv * head_dim, 0.f);
        v.assign((size_t) n_head_kv * head_dim, 0.f);
        attn.assign((size_t) n_head * head_dim, 0.f);
        tmp.assign((size_t) std::max(n_embd * 2, std::max(n_ff, n_ff_shexp)), 0.f);
        ffn.assign((size_t) std::max(n_embd, n_ff), 0.f);
        moe.assign((size_t) n_embd, 0.f);
        sh.assign((size_t) n_embd, 0.f);
        h.assign((size_t) std::max({n_ff, n_ff_exp, n_ff_shexp}), 0.f);
        logits.assign((size_t) n_vocab, 0.f);
        // The 48 sliding-window layers keep n_swa tokens (a ring); the 16 global
        // ones keep the whole context.  f16 halves the bytes either way.
        kv_cap.assign((size_t) n_layer, 0);
        kv_off.assign((size_t) n_layer, 0);
        int64_t kv_total = 0;
        for (int il = 0; il < n_layer; ++il) {
            const int64_t cap = (swa[(size_t) il] && n_swa > 0) ? std::min<int64_t>(ctx, n_swa) : ctx;
            kv_cap[(size_t) il] = cap;
            kv_off[(size_t) il] = kv_total;
            kv_total += 2 * (int64_t) n_head_kv * cap * head_dim;
        }
        // (never memset: only written slots are read)
        if (kv_f32) kvf.reset(new float[(size_t) kv_total]);
        else kv.reset(new uint16_t[(size_t) kv_total]);
        std::fprintf(stderr, "maya-ergo: KV cache %.2f GB for %d tokens (%s; %d layers keep %d)\n",
                     (double) kv_total * (kv_f32 ? 4.0 : 2.0) / 1e9, ctx, kv_f32 ? "f32" : "f16",
                     (int) std::count(swa.begin(), swa.end(), true), n_swa);
    }

    const TensorRef& at(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }

    // Where (layer, K or V, head, position) sits in the f16 cache: sliding
    // layers wrap on n_swa, global ones keep every position below ctx.
    size_t kv_at(int il, int which, int h, int64_t p) const {
        const int64_t cap = kv_cap[(size_t) il];
        return (size_t) (kv_off[(size_t) il] + ((int64_t) which * n_head_kv + h) * cap * head_dim +
                         (p % cap) * head_dim);
    }

    inline float kv_get(size_t i) const { return kv_f32 ? kvf[i] : h2f(kv[i]); }
    inline void kv_set(size_t i, float v) { if (kv_f32) kvf[i] = v; else kv[i] = f2h(v); }

    static void dequant_row(const TensorRef& w, int64_t row, int64_t k, float* out) {
        const int el = 1, by = 1;
        int elems = 1, bytes = 1;
        if (!maya::block_geometry(w.type, elems, bytes)) throw std::runtime_error("type not supported");
        (void) el; (void) by;
        const uint8_t* p = w.data + row * ((k / elems) * bytes);
        if (w.type == 0) {
            std::memcpy(out, p, (size_t) k * 4);
        } else if (w.type == 1) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            for (int64_t i = 0; i < k; ++i) {
                const uint32_t b = (uint32_t) h[i];
                const uint32_t sign = (b & 0x8000u) << 16, exp = (b >> 10) & 0x1f, man = b & 0x3ffu;
                uint32_t bits;
                if (exp == 0) bits = sign;
                else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
                else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
                std::memcpy(out + i, &bits, 4);
            }
        } else if (w.type == 8) {   // Q8_0
            for (int64_t i = 0; i < k; i += 32) {
                const uint8_t* q = p + (i / 32) * 34;
                uint16_t d16;
                std::memcpy(&d16, q, 2);
                const uint32_t b = (uint32_t) d16;
                const uint32_t sign = (b & 0x8000u) << 16, exp = (b >> 10) & 0x1f, man = b & 0x3ffu;
                uint32_t bits = exp == 0 ? sign : exp == 31 ? (sign | 0x7f800000u | (man << 13))
                                                           : (sign | ((exp + 112) << 23) | (man << 13));
                float d;
                std::memcpy(&d, &bits, 4);
                for (int j = 0; j < 32; ++j) out[i + j] = (float) (int8_t) q[2 + j] * d;
            }
        } else if (w.type == 41) {   // Q1_0
            for (int64_t i = 0; i < k; i += 128) {
                const uint8_t* q = p + (i / 128) * 18;
                uint16_t d16;
                std::memcpy(&d16, q, 2);
                const float d = h2f(d16);
                for (int j = 0; j < 128; ++j)
                    out[i + j] = ((q[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : -d;
            }
        } else {
            throw std::runtime_error("dequant_row: type " + std::string(maya::ggml_type_name(w.type)));
        }
    }

    void pool_start(int n) {
        pool_n = std::max(0, n - 1);                    // (the calling thread works too)
        for (int i = 0; i < pool_n; ++i) pool_workers.emplace_back([this] { pool_loop(); });
    }

    void pool_loop() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(pool_mu);
            pool_cv.wait(lk, [&] { return pool_stop || pool_gen != seen; });
            if (pool_stop) return;
            seen = pool_gen;
            const std::function<void(int)>* job = pool_job;
            lk.unlock();
            for (int i; (i = pool_take()) >= 0;) (*job)(i);
            lk.lock();
            if (--pool_active == 0) pool_done.notify_one();
        }
    }

    int pool_take() {
        std::lock_guard<std::mutex> lk(pool_mu);
        return pool_next < pool_total ? pool_next++ : -1;
    }

    void parallel_for(int total, const std::function<void(int)>& job) {
        if (total <= 0) return;
        if (pool_n <= 0 || total == 1) {
            for (int i = 0; i < total; ++i) job(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pool_mu);
            pool_job = &job;
            pool_total = total;
            pool_next = 0;
            pool_active = pool_n;
            ++pool_gen;
        }
        pool_cv.notify_all();
        for (int i; (i = pool_take()) >= 0;) job(i);
        std::unique_lock<std::mutex> lk(pool_mu);
        pool_done.wait(lk, [&] { return pool_active == 0; });
        pool_job = nullptr;
    }

    ~Ergo() {
        {
            std::lock_guard<std::mutex> lk(pool_mu);
            pool_stop = true;
        }
        pool_cv.notify_all();
        for (auto& t : pool_workers) t.join();
#if defined(__linux__)
        for (int fd : direct_fd)
            if (fd >= 0) ::close(fd);
#endif
        if (cache_max > 0 && cache_hits + cache_misses > 0)
            std::fprintf(stderr, "%s: cache hits %llu misses %llu evicted %llu, %.1f of %.1f GB used\n",
                         kEngineName, (unsigned long long) cache_hits, (unsigned long long) cache_misses,
                         (unsigned long long) cache_evicted, (double) cache_bytes / 1e9, (double) cache_max / 1e9);
    }

    // One thread's rows [r0, r1) of a matvec; `act` is the quantized x for the
    // packed types, left null for f32/f16.
    void matvec_rows(const TensorRef& w, int64_t k, const float* x, float* out,
                     int64_t r0, int64_t r1, size_t rb, const void* act) {
        if (w.type == 0) {
            for (int64_t r = r0; r < r1; ++r) {
                const float* row = reinterpret_cast<const float*>(w.data + (size_t) r * rb);
                float s = 0;
                for (int64_t i = 0; i < k; ++i) s += row[i] * x[i];
                out[r] = s;
            }
        } else if (w.type == 1) {
            std::vector<float> row((size_t) k);
            for (int64_t r = r0; r < r1; ++r) {
                dequant_row(w, r, k, row.data());
                float s = 0;
                for (int64_t i = 0; i < k; ++i) s += row[(size_t) i] * x[i];
                out[r] = s;
            }
        } else if (w.type == 41) {   // Q1_0
            for (int64_t r = r0; r < r1; ++r)
                out[r] = dot_q1_0(w.data + (size_t) r * rb, x, k);
        } else {
            const void* ap[1] = {act};
            float* op[1] = {out};
            maya::ds4::gguf::iq_cpu_rows((int) w.type, w.data, rb, (int) k, ap, 1, op, (int) r0, (int) r1);
        }
    }

    void matvec(const TensorRef& w, int64_t k, int64_t rows, const float* x, float* out) {
        int elems = 1, bytes = 1;
        if (!maya::block_geometry(w.type, elems, bytes)) throw std::runtime_error("type not supported");
        const size_t rb = (size_t) ((k / elems) * bytes);
        std::vector<uint8_t> act;
        const void* ap = nullptr;
        if (w.type != 0 && w.type != 1 && w.type != 41) {
            const int act_t = maya::ds4::gguf::iq_cpu_act_type((int) w.type);
            if (act_t < 0) throw std::runtime_error("no CPU rows for type " + std::string(maya::ggml_type_name(w.type)));
            act.resize((size_t) k * 4 + 256);
            maya::ds4::gguf::iq_cpu_quant(act_t, x, (int) k, act.data());
            ap = act.data();
        }
        const int nchunks = (int) std::min<int64_t>(rows, (int64_t) std::max(1, pool_n + 1));
        parallel_for(nchunks, [&](int c) {
            const int64_t r0 = rows * c / nchunks, r1 = rows * (c + 1) / nchunks;
            matvec_rows(w, k, x, out, r0, r1, rb, ap);
        });
    }

    void lru_unlink(int i) {
        Cached& c = cache_slots[(size_t) i];
        if (c.prev >= 0) cache_slots[(size_t) c.prev].next = c.next;
        else lru_head = c.next;
        if (c.next >= 0) cache_slots[(size_t) c.next].prev = c.prev;
        else lru_tail = c.prev;
        c.prev = c.next = -1;
    }

    void lru_push_front(int i) {
        Cached& c = cache_slots[(size_t) i];
        c.prev = -1;
        c.next = lru_head;
        if (lru_head >= 0) cache_slots[(size_t) lru_head].prev = i;
        lru_head = i;
        if (lru_tail < 0) lru_tail = i;
    }

    // The slot that gives way: LRU's tail, or (--ssd-policy lfu) the lowest heat among the tail's first 64.  A slot a
    // reader is filling never gives way.
    int lru_victim() {
        if (lru_tail < 0) return -1;
        if (cache_policy != 1) {
            int i = lru_tail;
            while (i >= 0 && (cache_slots[(size_t) i].loading || cache_slots[(size_t) i].epoch == cache_epoch))
                i = cache_slots[(size_t) i].prev;
            return i;
        }
        int best = -1;
        int i = lru_tail;
        for (int n = 0; i >= 0 && n < 64; ++n, i = cache_slots[(size_t) i].prev) {
            const Cached& c = cache_slots[(size_t) i];
            if (c.loading || c.epoch == cache_epoch) continue;
            if (best < 0 || c.heat < cache_slots[(size_t) best].heat) best = i;
        }
        return best;
    }

    static uint8_t* align4096(uint8_t* p) {
        return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 4095u) & ~(uintptr_t) 4095u);
    }

    static bool pread_direct(int fd, uint64_t off, uint8_t* dst, size_t len) {
#if defined(__linux__)
        if (fd < 0) return false;
        const size_t n = (len + 4095) & ~(size_t) 4095;
        const ssize_t got = ::pread(fd, dst, n, (off_t) off);
        return got >= (ssize_t) len;
#else
        (void) fd; (void) off; (void) dst; (void) len;
        return false;
#endif
    }

    void cached_expert(int il, int e, const TensorRef& up, const TensorRef& down, size_t upb, size_t dnb,
                       const uint8_t*& up_p, const uint8_t*& dn_p) {
        const uint8_t* up0 = up.data + (size_t) e * upb;
        const uint8_t* dn0 = down.data + (size_t) e * dnb;
        up_p = up0;
        dn_p = dn0;
        if (cache_max == 0) return;
        const int64_t key = ((int64_t) il << 32) | (uint32_t) e;
        std::unique_lock<std::mutex> lock(cache_mu);
        auto it = cache_index.find(key);
        if (it != cache_index.end()) {
            const int i = it->second;
            Cached& c = cache_slots[(size_t) i];
            if (c.loading) { lock.unlock(); return; }   // being filled: this token reads the mapping
            lru_unlink(i);
            lru_push_front(i);
            if (cache_policy == 1 && c.heat != UINT32_MAX) ++c.heat;
            c.epoch = cache_epoch;
            ++cache_hits;
            up_p = c.up_ptr + c.up_lead;
            dn_p = c.dn_ptr + c.dn_lead;
            return;
        }
        ++cache_misses;
        const size_t need = upb + dnb;
        if (need > cache_max) return;
        int slot;
        if (cache_bytes + need <= cache_max) {
            slot = (int) cache_slots.size();
            cache_slots.emplace_back();
            cache_bytes += need;
        } else {
            slot = lru_victim();
            if (slot < 0) return;
            ++cache_evicted;
            lru_unlink(slot);
            cache_index.erase(cache_slots[(size_t) slot].key);
        }
        Cached& c = cache_slots[(size_t) slot];
        if (c.up.size() != upb + 8192) c.up.resize(upb + 8192);
        if (c.down.size() != dnb + 8192) c.down.resize(dnb + 8192);
        // O_DIRECT: the read lands in the slot itself - no page cache copy, nothing dropped - starting at the page
        // the matrix begins on, so the matrix sits at that page's offset in the slot.
        const uint64_t off_up = up.off + (uint64_t) e * upb;
        const uint64_t off_dn = down.off + (uint64_t) e * dnb;
        const size_t lu = (size_t) (off_up & 4095ull), ld = (size_t) (off_dn & 4095ull);
        c.up_ptr = align4096(c.up.data());
        c.dn_ptr = align4096(c.down.data());
        c.up_lead = lu;
        c.dn_lead = ld;
        c.key = key;
        c.heat = 1;
        c.epoch = cache_epoch;
        c.loading = true;
        cache_index[key] = slot;
        lru_push_front(slot);
        const int fu = up.fi < (int) direct_fd.size() ? direct_fd[(size_t) up.fi] : -1;
        const int fd = down.fi < (int) direct_fd.size() ? direct_fd[(size_t) down.fi] : -1;
        uint8_t* dst_up = c.up_ptr;
        uint8_t* dst_dn = c.dn_ptr;
        lock.unlock();   // the 8 experts' reads overlap; the slot's buffers do not move (the index got it first)
        if (!(pread_direct(fu, off_up - lu, dst_up, lu + upb) &&
              pread_direct(fd, off_dn - ld, dst_dn, ld + dnb))) {
            std::memcpy(dst_up, up0, upb);
            std::memcpy(dst_dn, dn0, dnb);
            drop_range(up0, upb);
            drop_range(dn0, dnb);
            lock.lock();
            Cached& d = cache_slots[(size_t) slot];
            d.up_lead = d.dn_lead = 0;
            d.loading = false;
            up_p = d.up_ptr;
            dn_p = d.dn_ptr;
            return;
        }
        lock.lock();
        Cached& d = cache_slots[(size_t) slot];
        d.loading = false;
        up_p = dst_up + lu;
        dn_p = dst_dn + ld;
    }

    void prefetch_range(const uint8_t* p, size_t n) const {
        if (cache_max > 0 && cache_direct) return;   // the slots read O_DIRECT: warming the mapping would pollute
#if defined(__linux__)
        static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
        const uintptr_t b = ((uintptr_t) p + n + page - 1) & ~(uintptr_t) (page - 1);
        if (b > a) (void) madvise((void*) a, b - a, MADV_WILLNEED);
#else
        (void) p; (void) n;
#endif
    }

    static void drop_range(const uint8_t* p, size_t n) {
#if defined(__linux__)
        static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
        const uintptr_t b = ((uintptr_t) p + n + page - 1) & ~(uintptr_t) (page - 1);
        if (b > a) (void) madvise((void*) a, b - a, MADV_DONTNEED);
#else
        (void) p; (void) n;
#endif
    }

    static void rmsnorm(const float* w, float* x, int64_t n, float eps) {
        double ss = 0;
        for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * x[i];
        const float r = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) x[i] = x[i] * r * w[i];
    }

    void rope(float* x, int n_head_, int pos_, int layer) {
        if (!swa[(size_t) layer]) return;   // Ergo's global layers are NoPE
        for (int h = 0; h < n_head_; ++h) {
            float* p = x + (size_t) h * head_dim;
            for (int i = 0; i < head_dim; i += 2) {
                const float inv = std::pow(rope_base, -(float) i / (float) head_dim);
                const float a = (float) pos_ * inv;
                const float c = std::cos(a), s = std::sin(a);
                const float x0 = p[i], x1 = p[i + 1];
                p[i] = x0 * c - x1 * s;
                p[i + 1] = x0 * s + x1 * c;
            }
        }
    }

    void forward_token(int tok, int pos_) {
        pos = pos_;
        const TensorRef& emb = at("token_embd.weight");
        dequant_row(emb, tok, n_embd, x.data());

        for (int il = 0; il < n_layer; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            std::vector<float> inpSA = x;

            std::memcpy(xn.data(), x.data(), sizeof(float) * n_embd);
            rmsnorm(reinterpret_cast<const float*>(at(b + "attn_norm.weight").data), xn.data(), n_embd, eps);

            const TensorRef& qkv = at(b + "attn_qkv.weight");
            matvec(qkv, n_embd, (int64_t) n_head * head_dim + 2 * n_head_kv * head_dim, xn.data(), q.data());
            std::memcpy(k.data(), q.data() + (size_t) n_head * head_dim, sizeof(float) * n_head_kv * head_dim);
            std::memcpy(v.data(), q.data() + (size_t) n_head * head_dim + (size_t) n_head_kv * head_dim,
                        sizeof(float) * n_head_kv * head_dim);

            const float* qn = reinterpret_cast<const float*>(at(b + "attn_q_norm.weight").data);
            const float* kn = reinterpret_cast<const float*>(at(b + "attn_k_norm.weight").data);
            for (int h = 0; h < n_head; ++h) rmsnorm(qn, q.data() + (size_t) h * head_dim, head_dim, eps);
            for (int h = 0; h < n_head_kv; ++h) rmsnorm(kn, k.data() + (size_t) h * head_dim, head_dim, eps);
            rope(q.data(), n_head, pos_, il);
            rope(k.data(), n_head_kv, pos_, il);

            // KV cache
            for (int h = 0; h < n_head_kv; ++h) {
                const size_t ik = kv_at(il, 0, h, pos_);
                const size_t iv = kv_at(il, 1, h, pos_);
                for (int d = 0; d < head_dim; ++d) {
                    kv_set(ik + (size_t) d, k.data()[(size_t) h * head_dim + (size_t) d]);
                    kv_set(iv + (size_t) d, v.data()[(size_t) h * head_dim + (size_t) d]);
                }
            }

            const int first = swa[(size_t) il] && n_swa > 0 ? std::max(0, pos_ - n_swa + 1) : 0;
            sc.resize((size_t) (pos_ - first + 1));
            for (int h = 0; h < n_head; ++h) {
                const int kh = h / (n_head / n_head_kv);
                const float* qh = q.data() + (size_t) h * head_dim;
                float* oh = attn.data() + (size_t) h * head_dim;
                float mx = -1e30f;
                for (int p = first; p <= pos_; ++p) {
                    const size_t khp = kv_at(il, 0, kh, p);
                    float s = 0;
                    for (int d = 0; d < head_dim; ++d) s += qh[d] * kv_get(khp + (size_t) d);
                    s *= 1.0f / std::sqrt((float) head_dim);
                    sc[(size_t) (p - first)] = s;
                    mx = std::max(mx, s);
                }
                float sum = 0;
                for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
                std::fill(oh, oh + head_dim, 0.f);
                for (int p = first; p <= pos_; ++p) {
                    const float w = sc[(size_t) (p - first)] / sum;
                    const size_t vhp = kv_at(il, 1, kh, p);
                    for (int d = 0; d < head_dim; ++d) oh[d] += w * kv_get(vhp + (size_t) d);
                }
            }
            matvec(at(b + "attn_output.weight"), (int64_t) n_head * head_dim, n_embd, attn.data(), ffn.data());
            rmsnorm(reinterpret_cast<const float*>(at(b + "post_attention_norm.weight").data), ffn.data(), n_embd, eps);
            const float* ars = reinterpret_cast<const float*>(at(b + "attn_resid_scale.weight").data);
            for (int i = 0; i < n_embd; ++i) x[i] = ffn[i] + inpSA[i] * ars[i];

            std::memcpy(xn.data(), x.data(), sizeof(float) * n_embd);
            rmsnorm(reinterpret_cast<const float*>(at(b + "ffn_norm.weight").data), xn.data(), n_embd, eps);

            if (il < n_dense) {
                matvec(at(b + "ffn_up.weight"), n_embd, n_ff, xn.data(), h.data());
                for (int i = 0; i < n_ff; ++i) h[i] = std::max(0.f, h[i]) * std::max(0.f, h[i]);
                matvec(at(b + "ffn_down.weight"), n_ff, n_embd, h.data(), ffn.data());
            } else {
                // router
                const TensorRef& gate = at(b + "ffn_gate_inp.weight");
                std::vector<float> rw((size_t) n_expert);
                const float* gb = reinterpret_cast<const float*>(at(b + "exp_probs_b.bias").data);
                for (int e = 0; e < n_expert; ++e) {
                    const float* row = reinterpret_cast<const float*>(gate.data + (size_t) e * n_embd * 4);
                    float s = gb[e];
                    for (int i = 0; i < n_embd; ++i) s += row[i] * xn[i];
                    rw[(size_t) e] = 1.0f / (1.0f + std::exp(-s));
                }
                std::vector<int> idx((size_t) n_expert);
                for (int e = 0; e < n_expert; ++e) idx[(size_t) e] = e;
                std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(),
                                  [&](int a, int c) { return rw[(size_t) a] > rw[(size_t) c]; });
                if (!prof.empty())
                    for (int j = 0; j < n_used; ++j) ++prof[(size_t) il * n_expert + idx[(size_t) j]];
                float wsum = 0;
                for (int j = 0; j < n_used; ++j) wsum += rw[(size_t) idx[(size_t) j]];
                if (w_norm && wsum > 0) for (int j = 0; j < n_used; ++j) rw[(size_t) idx[(size_t) j]] /= wsum;
                for (int j = 0; j < n_used; ++j) rw[(size_t) idx[(size_t) j]] *= w_scale;

                std::fill(moe.begin(), moe.end(), 0.f);
                const TensorRef& up = at(b + "ffn_up_exps.weight");
                const TensorRef& down = at(b + "ffn_down_exps.weight");
                const TensorRef& pn = at(b + "ffn_post_exp_norm.weight");
                const size_t up_stride = (size_t) n_ff_exp * ((n_embd / 256) * 66);   // IQ2_XXS row bytes
                const size_t dn_stride = (size_t) n_embd * ((n_ff_exp / 256) * 66);
                (void) up_stride; (void) dn_stride;
                for (int j = 0; j < n_used; ++j) {
                    const int e = idx[(size_t) j];
                    // expert e's up rows: [n_ff_exp][n_embd]
                    TensorRef ue = up;
                    int elems = 1, bytes = 1;
                    maya::block_geometry(up.type, elems, bytes);
                    const size_t up_rb = (size_t) ((n_embd / elems) * bytes);
                    ue.data = up.data + (size_t) e * n_ff_exp * up_rb;
                    matvec(ue, n_embd, n_ff_exp, xn.data(), h.data());
                    for (int i = 0; i < n_ff_exp; ++i) h[i] = std::max(0.f, h[i]) * std::max(0.f, h[i]);
                    TensorRef de = down;
                    maya::block_geometry(down.type, elems, bytes);
                    const size_t dn_rb = (size_t) ((n_ff_exp / elems) * bytes);
                    de.data = down.data + (size_t) e * n_embd * dn_rb;
                    matvec(de, n_ff_exp, n_embd, h.data(), ffn.data());
                    rmsnorm(reinterpret_cast<const float*>(pn.data) + (size_t) e * n_embd, ffn.data(), n_embd, eps);
                    const float w = rw[(size_t) e];
                    for (int i = 0; i < n_embd; ++i) moe[i] += w * ffn[i];
                }
                // shared expert
                matvec(at(b + "ffn_up_shexp.weight"), n_embd, n_ff_shexp, xn.data(), h.data());
                for (int i = 0; i < n_ff_shexp; ++i) h[i] = std::max(0.f, h[i]) * std::max(0.f, h[i]);
                matvec(at(b + "ffn_down_shexp.weight"), n_ff_shexp, n_embd, h.data(), sh.data());
                rmsnorm(reinterpret_cast<const float*>(at(b + "ffn_post_shexp_norm.weight").data), sh.data(), n_embd, eps);
                for (int i = 0; i < n_embd; ++i) ffn[i] = moe[i] + sh[i];
            }

            rmsnorm(reinterpret_cast<const float*>(at(b + "post_ffw_norm.weight").data), ffn.data(), n_embd, eps);
            const float* frs = reinterpret_cast<const float*>(at(b + "ffn_resid_scale.weight").data);
            for (int i = 0; i < n_embd; ++i) x[i] = ffn[i] + x[i] * frs[i];
        }

        rmsnorm(reinterpret_cast<const float*>(at("output_norm.weight").data), x.data(), n_embd, eps);
        matvec(at("output.weight"), n_embd, n_vocab, x.data(), logits.data());
    }


    void matvec_batch(const TensorRef& w, int64_t k, int64_t rows, const float* x, int nt, float* out) {
        int elems = 1, bytes = 1;
        if (!maya::block_geometry(w.type, elems, bytes)) throw std::runtime_error("type not supported");
        const size_t rb = (size_t) ((k / elems) * bytes);
        if (w.type == 0 || w.type == 1 || w.type == 41) {
            if (nt == 1) { matvec(w, k, rows, x, out); return; }
            parallel_for(nt, [&](int t) {
                matvec_rows(w, k, x + (size_t) t * k, out + (size_t) t * rows, 0, rows, rb, nullptr);
            });
            return;
        }
        const int act_t = maya::ds4::gguf::iq_cpu_act_type((int) w.type);
        if (act_t < 0) throw std::runtime_error("no CPU rows for type " + std::string(maya::ggml_type_name(w.type)));
        std::vector<std::vector<uint8_t>> acts((size_t) nt);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            acts[(size_t) t].resize((size_t) k * 4 + 256);
            maya::ds4::gguf::iq_cpu_quant(act_t, x + (size_t) t * k, (int) k, acts[(size_t) t].data());
            ap[(size_t) t] = acts[(size_t) t].data();
            op[(size_t) t] = out + (size_t) t * rows;
        }
        const int nchunks = (int) std::min<int64_t>(rows, (int64_t) std::max(1, pool_n + 1));
        parallel_for(nchunks, [&](int c) {
            const int64_t r0 = rows * c / nchunks, r1 = rows * (c + 1) / nchunks;
            maya::ds4::gguf::iq_cpu_rows((int) w.type, w.data, rb, (int) k, ap.data(), nt, op.data(),
                                         (int) r0, (int) r1);
        });
    }

    void forward_batch(const std::vector<int>& ids, int pos0) {
        // A long prompt is fed in chunks: the per-layer scratch is T * (n_ff or
        // n_embd), which at 1M tokens in one go would be hundreds of GB.  Every
        // token is independent given the KV cache, so the chunks see the same
        // numbers as one call.
        constexpr int kChunk = 2048;
        if ((int) ids.size() > kChunk) {
            for (size_t i = 0; i < ids.size(); i += (size_t) kChunk) {
                const size_t end = std::min(ids.size(), i + (size_t) kChunk);
                std::vector<int> part(ids.begin() + (std::ptrdiff_t) i, ids.begin() + (std::ptrdiff_t) end);
                forward_batch(part, pos0 + (int) i);
            }
            return;
        }
        const int T = (int) ids.size();
        const int E = n_embd, H = n_head, HK = n_head_kv, D = head_dim;
        const int Q = H * D, KV = HK * D, QKV = Q + 2 * KV;
        const int FB = std::max(n_embd, n_ff);
        std::vector<float> xb((size_t) T * E), xnb((size_t) T * E), qb((size_t) T * QKV);
        std::vector<float> ab((size_t) T * Q), fb((size_t) T * FB), moe((size_t) T * E), shb((size_t) T * E);
        std::vector<float> hb((size_t) T * std::max({n_ff, n_ff_exp, n_ff_shexp}));
        const TensorRef& emb = at("token_embd.weight");
        for (int t = 0; t < T; ++t) dequant_row(emb, ids[(size_t) t], E, xb.data() + (size_t) t * E);

        for (int il = 0; il < n_layer; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            const std::vector<float> inpSA = xb;
            for (int t = 0; t < T; ++t) {
                std::memcpy(xnb.data() + (size_t) t * E, xb.data() + (size_t) t * E, sizeof(float) * E);
                rmsnorm(reinterpret_cast<const float*>(at(b + "attn_norm.weight").data),
                        xnb.data() + (size_t) t * E, E, eps);
            }
            matvec_batch(at(b + "attn_qkv.weight"), E, QKV, xnb.data(), T, qb.data());
            const float* qn = reinterpret_cast<const float*>(at(b + "attn_q_norm.weight").data);
            const float* kn = reinterpret_cast<const float*>(at(b + "attn_k_norm.weight").data);
            for (int t = 0; t < T; ++t) {
                float* q = qb.data() + (size_t) t * QKV;
                float* k = q + Q;
                float* v = k + KV;
                for (int h = 0; h < H; ++h) rmsnorm(qn, q + (size_t) h * D, D, eps);
                for (int h = 0; h < HK; ++h) rmsnorm(kn, k + (size_t) h * D, D, eps);
                rope(q, H, pos0 + t, il);
                rope(k, HK, pos0 + t, il);
            }
            // causal attention, one token after another.  A token's KV is written
            // just before its attention: on a sliding layer the cache is a ring
            // of n_swa, and writing the whole prompt first would overwrite the
            // tokens the first ones need.
            for (int t = 0; t < T; ++t) {
                float* qt = qb.data() + (size_t) t * QKV;
                const float* kt = qt + Q;
                const float* vt = kt + KV;
                for (int h = 0; h < HK; ++h) {
                    const size_t ik = kv_at(il, 0, h, pos0 + t);
                    const size_t iv = kv_at(il, 1, h, pos0 + t);
                    for (int d = 0; d < D; ++d) {
                        kv_set(ik + (size_t) d, kt[(size_t) h * D + (size_t) d]);
                        kv_set(iv + (size_t) d, vt[(size_t) h * D + (size_t) d]);
                    }
                }
                const float* q = qt;
                const int first = swa[(size_t) il] && n_swa > 0 ? std::max(0, pos0 + t - n_swa + 1) : 0;
                sc.resize((size_t) (pos0 + t - first + 1));
                for (int h = 0; h < H; ++h) {
                    const int kh = h / (H / HK);
                    const float* qh = q + (size_t) h * D;
                    float* oh = ab.data() + (size_t) t * Q + (size_t) h * D;
                    float mx = -1e30f;
                    for (int p = first; p <= pos0 + t; ++p) {
                        const size_t khp = kv_at(il, 0, kh, p);
                        float s = 0;
                        for (int d = 0; d < D; ++d) s += qh[d] * kv_get(khp + (size_t) d);
                        s *= 1.0f / std::sqrt((float) D);
                        sc[(size_t) (p - first)] = s;
                        mx = std::max(mx, s);
                    }
                    float sum = 0;
                    for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
                    std::fill(oh, oh + D, 0.f);
                    for (int p = first; p <= pos0 + t; ++p) {
                        const float w = sc[(size_t) (p - first)] / sum;
                        const size_t vhp = kv_at(il, 1, kh, p);
                        for (int d = 0; d < D; ++d) oh[d] += w * kv_get(vhp + (size_t) d);
                    }
                }
            }
            matvec_batch(at(b + "attn_output.weight"), Q, E, ab.data(), T, fb.data());
            const float* ars = reinterpret_cast<const float*>(at(b + "attn_resid_scale.weight").data);
            for (int t = 0; t < T; ++t) {
                rmsnorm(reinterpret_cast<const float*>(at(b + "post_attention_norm.weight").data),
                        fb.data() + (size_t) t * E, E, eps);
                for (int i = 0; i < E; ++i)
                    xb[(size_t) t * E + i] = fb[(size_t) t * E + i] + inpSA[(size_t) t * E + i] * ars[i];
                std::memcpy(xnb.data() + (size_t) t * E, xb.data() + (size_t) t * E, sizeof(float) * E);
                rmsnorm(reinterpret_cast<const float*>(at(b + "ffn_norm.weight").data),
                        xnb.data() + (size_t) t * E, E, eps);
            }

            if (il < n_dense) {
                matvec_batch(at(b + "ffn_up.weight"), E, n_ff, xnb.data(), T, hb.data());
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < n_ff; ++i) {
                        float& v = hb[(size_t) t * n_ff + i];
                        v = std::max(0.f, v) * std::max(0.f, v);
                    }
                matvec_batch(at(b + "ffn_down.weight"), n_ff, E, hb.data(), T, fb.data());
                std::memcpy(moe.data(), fb.data(), sizeof(float) * (size_t) T * E);
            } else {
                const TensorRef& gate = at(b + "ffn_gate_inp.weight");
                const float* gb = reinterpret_cast<const float*>(at(b + "exp_probs_b.bias").data);
                std::vector<float> rw((size_t) T * n_expert);
                std::vector<int> sel((size_t) T * n_used);
                std::vector<float> wsel((size_t) T * n_used);
                for (int t = 0; t < T; ++t) {
                    for (int e = 0; e < n_expert; ++e) {
                        const float* grow = reinterpret_cast<const float*>(gate.data + (size_t) e * E * 4);
                        float s = gb[e];
                        for (int i = 0; i < E; ++i) s += grow[i] * xnb[(size_t) t * E + i];
                        rw[(size_t) t * n_expert + e] = 1.0f / (1.0f + std::exp(-s));
                    }
                    std::vector<int> idx((size_t) n_expert);
                    for (int e = 0; e < n_expert; ++e) idx[(size_t) e] = e;
                    std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(),
                                      [&](int a, int c) { return rw[(size_t) t * n_expert + a] > rw[(size_t) t * n_expert + c]; });
                    float wsum = 0;
                    for (int j = 0; j < n_used; ++j) wsum += rw[(size_t) t * n_expert + idx[(size_t) j]];
                    for (int j = 0; j < n_used; ++j) {
                        const int e = idx[(size_t) j];
                        float w = rw[(size_t) t * n_expert + e];
                        if (w_norm && wsum > 0) w /= wsum;
                        sel[(size_t) t * n_used + j] = e;
                        wsel[(size_t) t * n_used + j] = w * w_scale;
                        if (!prof.empty()) ++prof[(size_t) il * n_expert + e];
                    }
                }
                std::fill(moe.begin(), moe.end(), 0.f);
                const TensorRef& up = at(b + "ffn_up_exps.weight");
                const TensorRef& down = at(b + "ffn_down_exps.weight");
                const TensorRef& pn = at(b + "ffn_post_exp_norm.weight");
                int up_elems = 1, up_bytes = 1, dn_elems = 1, dn_bytes = 1;
                maya::block_geometry(up.type, up_elems, up_bytes);
                maya::block_geometry(down.type, dn_elems, dn_bytes);
                const size_t up_rb = (size_t) ((E / up_elems) * up_bytes);
                const size_t dn_rb = (size_t) ((n_ff_exp / dn_elems) * dn_bytes);
                struct Group {
                    int e = 0;
                    std::vector<std::pair<int, float>> ents;
                    std::vector<float> d, ubuf;
                    const uint8_t* up_data = nullptr;
                    const uint8_t* dn_data = nullptr;
                    std::vector<std::vector<uint8_t>> acts, dacts;
                    std::vector<const void*> ap, dap;
                    std::vector<float*> op, dop;
                };
                std::vector<Group> groups;
                {
                    std::map<int, std::vector<std::pair<int, float>>> by_e;
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < n_used; ++j)
                            by_e[sel[(size_t) t * n_used + j]].emplace_back(t, wsel[(size_t) t * n_used + j]);
                    for (auto& kvp : by_e) groups.push_back({kvp.first, std::move(kvp.second), {}});
                }
                // One token, the GPU on: the layer's 8 experts in two batched mv calls (up, down) on the devices,
                // the activations between them kept there - no per-expert launch or round trip.
                bool gpu_done = false;
                if (T == 1 && gpu.on() && !groups.empty() && (int) groups.size() <= 8 &&
                    up.type == down.type && (up.type == 16 || up.type == 19)) {
                    std::vector<ergo::GpuExperts::Expert> refs(groups.size());
                    for (size_t i = 0; i < groups.size(); ++i) {
                        refs[i].e = groups[i].e;
                        refs[i].up = up.data + (size_t) groups[i].e * n_ff_exp * up_rb;
                        refs[i].down = down.data + (size_t) groups[i].e * E * dn_rb;
                        refs[i].up_bytes = (size_t) n_ff_exp * up_rb;
                        refs[i].down_bytes = (size_t) E * dn_rb;
                    }
                    std::vector<float> gout(groups.size() * (size_t) E);
                    const int t0 = groups[0].ents[0].first;
                    // warm the mapping before the driver's pageable copies: its own faulting of 4 KB pages, one at a
                    // time, is what made the copies crawl
                    for (size_t i = 0; i < refs.size(); ++i) {
                        prefetch_range(refs[i].up, refs[i].up_bytes);
                        prefetch_range(refs[i].down, refs[i].down_bytes);
                    }
                    if (gpu.run_group(il, refs.data(), (int) refs.size(), xnb.data() + (size_t) t0 * E, gout.data())) {
                        gpu_done = true;
                        for (size_t i = 0; i < groups.size(); ++i) {
                            groups[i].d.assign((size_t) E, 0.f);
                            std::memcpy(groups[i].d.data(), gout.data() + i * (size_t) E, (size_t) E * sizeof(float));
                            rmsnorm(reinterpret_cast<const float*>(pn.data) + (size_t) groups[i].e * E,
                                    groups[i].d.data(), E, eps);
                        }
                    }
                }
                if (gpu_done) {
                    // (g.d holds each expert's output, normed; the CPU expert lane below is skipped)
                } else if (T == 1 && !gpu.on() && !groups.empty()) {
                    ++cache_epoch;   // this layer's slots are in use: no victim among them
                    // One token: the 8 routed experts' rows are split across the pool (each expert is
                    // a GEMV of 8192x4096 / 4096x8192, and the CPU lane is otherwise 8 threads).
                    const bool q1u = up.type == 41, q1d = down.type == 41;
                    const int act_t = q1u ? 0 : maya::ds4::gguf::iq_cpu_act_type((int) up.type);
                    for (auto& g : groups) {
                        g.d.assign((size_t) E, 0.f);
                        g.ubuf.assign((size_t) n_ff_exp, 0.f);
                    }
                    // one token routes 8 experts: their reads (the cache's misses) go out one thread each, so the
                    // 8 O_DIRECT reads overlap instead of waiting behind each other
                    parallel_for((int) groups.size(), [&](int i) {
                        Group& g = groups[(size_t) i];
                        cached_expert(il, g.e, up, down, (size_t) n_ff_exp * up_rb, (size_t) E * dn_rb,
                                      g.up_data, g.dn_data);
                    });
                    for (auto& g : groups) {
                        prefetch_range(g.up_data, (size_t) n_ff_exp * up_rb);
                        prefetch_range(g.dn_data, (size_t) E * dn_rb);
                        g.acts.resize(1);
                        g.ap.resize(1);
                        g.op.resize(1);
                        g.acts[0].resize((size_t) E * 4 + 256);
                        if (!q1u) {
                            maya::ds4::gguf::iq_cpu_quant(act_t, xnb.data() + (size_t) g.ents[0].first * E, E,
                                                          g.acts[0].data());
                            g.ap[0] = g.acts[0].data();
                        }
                        g.op[0] = g.ubuf.data();
                    }
                    struct Task { Group* g; int r0, r1; };
                    std::vector<Task> tasks;
                    const int thr = std::max(1, (int) groups.size());
                    const int uck = std::max(1, std::min<int>(std::max(1, n_ff_exp / 128), (pool_n + 1) / thr));
                    for (Group& g : groups)
                        for (int c = 0; c < uck; ++c)
                            tasks.push_back({&g, n_ff_exp * c / uck, n_ff_exp * (c + 1) / uck});
                    parallel_for((int) tasks.size(), [&](int i) {
                        const Task& t = tasks[(size_t) i];
                        if (q1u) {
                            const float* xt = xnb.data() + (size_t) t.g->ents[0].first * E;
                            for (int r = t.r0; r < t.r1; ++r)
                                t.g->op[0][r] = dot_q1_0(t.g->up_data + (size_t) r * up_rb, xt, E);
                        } else {
                            maya::ds4::gguf::iq_cpu_rows((int) up.type, t.g->up_data, up_rb, E, t.g->ap.data(), 1,
                                                         t.g->op.data(), t.r0, t.r1);
                        }
                    });
                    parallel_for((int) groups.size(), [&](int i) {
                        Group& g = groups[(size_t) i];
                        for (int j = 0; j < n_ff_exp; ++j) {
                            float& v = g.ubuf[(size_t) j];
                            v = std::max(0.f, v) * std::max(0.f, v);
                        }
                        const int dact = q1d ? 0 : maya::ds4::gguf::iq_cpu_act_type((int) down.type);
                        g.dacts.resize(1);
                        g.dap.resize(1);
                        g.dop.resize(1);
                        g.dacts[0].resize((size_t) n_ff_exp * 4 + 256);
                        if (!q1d) {
                            maya::ds4::gguf::iq_cpu_quant(dact, g.ubuf.data(), n_ff_exp, g.dacts[0].data());
                            g.dap[0] = g.dacts[0].data();
                        }
                        g.dop[0] = g.d.data();
                    });
                    tasks.clear();
                    const int dck = std::max(1, std::min<int>(std::max(1, E / 128), (pool_n + 1) / thr));
                    for (Group& g : groups)
                        for (int c = 0; c < dck; ++c)
                            tasks.push_back({&g, E * c / dck, E * (c + 1) / dck});
                    parallel_for((int) tasks.size(), [&](int i) {
                        const Task& t = tasks[(size_t) i];
                        if (q1d) {
                            for (int r = t.r0; r < t.r1; ++r)
                                t.g->dop[0][r] = dot_q1_0(t.g->dn_data + (size_t) r * dn_rb, t.g->ubuf.data(),
                                                           n_ff_exp);
                        } else {
                            maya::ds4::gguf::iq_cpu_rows((int) down.type, t.g->dn_data, dn_rb, n_ff_exp,
                                                         t.g->dap.data(), 1, t.g->dop.data(), t.r0, t.r1);
                        }
                    });
                    parallel_for((int) groups.size(), [&](int i) {
                        Group& g = groups[(size_t) i];
                        rmsnorm(reinterpret_cast<const float*>(pn.data) + (size_t) g.e * E, g.d.data(), E, eps);
                    });
                } else {
                ++cache_epoch;   // this layer's slots are in use: no victim among them
                std::atomic<size_t> next{0};
                auto worker = [&] {
                    std::vector<float> ubuf;
                    std::vector<std::vector<uint8_t>> acts, dacts;
                    std::vector<const void*> ap, dap;
                    std::vector<float*> op, dop;
                    while (true) {
                        const size_t gi = next.fetch_add(1, std::memory_order_relaxed);
                        if (gi >= groups.size()) break;
                        Group& g = groups[gi];
                        const int e = g.e;
                        const int nt = (int) g.ents.size();
                        ubuf.assign((size_t) nt * n_ff_exp, 0.f);
                        g.d.assign((size_t) nt * E, 0.f);
                        const uint8_t* up_data = nullptr;
                        const uint8_t* dn_data = nullptr;
                        cached_expert(il, e, up, down, (size_t) n_ff_exp * up_rb, (size_t) E * dn_rb,
                                      up_data, dn_data);
                        if (T == 1 && gpu.on() && nt == 1 && up.type == down.type &&
                            (up.type == 16 || up.type == 19)) {
                            const int t = g.ents[0].first;
                            if (gpu.run(il, e, up_data, dn_data, (size_t) n_ff_exp * up_rb, (size_t) E * dn_rb,
                                        xnb.data() + (size_t) t * E, g.d.data())) {
                                rmsnorm(reinterpret_cast<const float*>(pn.data) + (size_t) e * E,
                                        g.d.data(), E, eps);
                                continue;
                            }
                        }
                        TensorRef ue = up;
                        ue.data = up_data;
                        TensorRef de = down;
                        de.data = dn_data;
                        prefetch_range(up_data, (size_t) n_ff_exp * up_rb);
                        prefetch_range(dn_data, (size_t) E * dn_rb);
                        if (gi + 1 < groups.size()) {
                            const int ne = groups[gi + 1].e;
                            prefetch_range(up.data + (size_t) ne * n_ff_exp * up_rb, (size_t) n_ff_exp * up_rb);
                            prefetch_range(down.data + (size_t) ne * E * dn_rb, (size_t) E * dn_rb);
                        }
                        const bool q1u = up.type == 41;
                        const int act_t = q1u ? 0 : maya::ds4::gguf::iq_cpu_act_type((int) up.type);
                        acts.assign((size_t) nt, {});
                        ap.assign((size_t) nt, nullptr);
                        op.assign((size_t) nt, nullptr);
                        for (int k = 0; k < nt; ++k) {
                            if (!q1u) {
                                acts[(size_t) k].resize((size_t) E * 4 + 256);
                                maya::ds4::gguf::iq_cpu_quant(act_t, xnb.data() + (size_t) g.ents[(size_t) k].first * E, E,
                                                              acts[(size_t) k].data());
                                ap[(size_t) k] = acts[(size_t) k].data();
                            }
                            op[(size_t) k] = ubuf.data() + (size_t) k * n_ff_exp;
                        }
                        if (q1u) {
                            for (int k = 0; k < nt; ++k) {
                                const float* xt = xnb.data() + (size_t) g.ents[(size_t) k].first * E;
                                for (int r = 0; r < n_ff_exp; ++r)
                                    op[(size_t) k][r] = dot_q1_0(ue.data + (size_t) r * up_rb, xt, E);
                            }
                        } else {
                            maya::ds4::gguf::iq_cpu_rows((int) up.type, ue.data, up_rb, E, ap.data(), nt, op.data(), 0, n_ff_exp);
                        }
                        for (int k = 0; k < nt; ++k)
                            for (int i = 0; i < n_ff_exp; ++i) {
                                float& v = ubuf[(size_t) k * n_ff_exp + i];
                                v = std::max(0.f, v) * std::max(0.f, v);
                            }
                        const bool q1d = down.type == 41;
                        const int dact = q1d ? 0 : maya::ds4::gguf::iq_cpu_act_type((int) down.type);
                        dacts.assign((size_t) nt, {});
                        dap.assign((size_t) nt, nullptr);
                        dop.assign((size_t) nt, nullptr);
                        for (int k = 0; k < nt; ++k) {
                            if (!q1d) {
                                dacts[(size_t) k].resize((size_t) n_ff_exp * 4 + 256);
                                maya::ds4::gguf::iq_cpu_quant(dact, ubuf.data() + (size_t) k * n_ff_exp, n_ff_exp,
                                                              dacts[(size_t) k].data());
                                dap[(size_t) k] = dacts[(size_t) k].data();
                            }
                            dop[(size_t) k] = g.d.data() + (size_t) k * E;
                        }
                        if (q1d) {
                            for (int k = 0; k < nt; ++k) {
                                const float* ht = ubuf.data() + (size_t) k * n_ff_exp;
                                for (int r = 0; r < E; ++r)
                                    dop[(size_t) k][r] = dot_q1_0(de.data + (size_t) r * dn_rb, ht, n_ff_exp);
                            }
                        } else {
                            maya::ds4::gguf::iq_cpu_rows((int) down.type, de.data, dn_rb, n_ff_exp, dap.data(), nt, dop.data(), 0, E);
                        }
                        for (int k = 0; k < nt; ++k)
                            rmsnorm(reinterpret_cast<const float*>(pn.data) + (size_t) e * E,
                                    g.d.data() + (size_t) k * E, E, eps);
                    }
                };
                const int n_threads = std::max(1, std::min<int>(threads, (int) groups.size()));
                std::vector<std::thread> pool;
                for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker);
                for (auto& th : pool) th.join();
                }
                for (const auto& g : groups)
                    for (int k = 0; k < (int) g.ents.size(); ++k) {
                        const int t = g.ents[(size_t) k].first;
                        const float w = g.ents[(size_t) k].second;
                        for (int i = 0; i < E; ++i) moe[(size_t) t * E + i] += w * g.d[(size_t) k * E + i];
                    }
                // shared expert
                matvec_batch(at(b + "ffn_up_shexp.weight"), E, n_ff_shexp, xnb.data(), T, hb.data());
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < n_ff_shexp; ++i) {
                        float& v = hb[(size_t) t * n_ff_shexp + i];
                        v = std::max(0.f, v) * std::max(0.f, v);
                    }
                matvec_batch(at(b + "ffn_down_shexp.weight"), n_ff_shexp, E, hb.data(), T, shb.data());
                for (int t = 0; t < T; ++t) {
                    rmsnorm(reinterpret_cast<const float*>(at(b + "ffn_post_shexp_norm.weight").data),
                            shb.data() + (size_t) t * E, E, eps);
                    for (int i = 0; i < E; ++i) moe[(size_t) t * E + i] += shb[(size_t) t * E + i];
                }
            }

            const float* frs = reinterpret_cast<const float*>(at(b + "ffn_resid_scale.weight").data);
            for (int t = 0; t < T; ++t) {
                rmsnorm(reinterpret_cast<const float*>(at(b + "post_ffw_norm.weight").data),
                        moe.data() + (size_t) t * E, E, eps);
                for (int i = 0; i < E; ++i)
                    xb[(size_t) t * E + i] = moe[(size_t) t * E + i] + xb[(size_t) t * E + i] * frs[i];
            }
        }
        const int last = T - 1;
        rmsnorm(reinterpret_cast<const float*>(at("output_norm.weight").data), xb.data() + (size_t) last * E, E, eps);
        matvec(at("output.weight"), E, n_vocab, xb.data() + (size_t) last * E, logits.data());
    }

    int greedy() const {
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (logits[(size_t) i] > logits[(size_t) best]) best = i;
        return best;
    }

    int pick(const std::map<std::string, double>& keys, std::mt19937& rng) const {
        const double temp = keys.count("temperature") ? keys.at("temperature") : 0.0;
        if (temp <= 0.0) return greedy();
        int top_k = keys.count("top_k") ? (int) keys.at("top_k") : 0;
        const double top_p = keys.count("top_p") ? keys.at("top_p") : 1.0;
        std::vector<int> idx((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) idx[(size_t) i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        if (top_k > 0 && top_k < n_vocab) idx.resize((size_t) top_k);
        std::vector<double> p(idx.size());
        double mx = -1e30;
        for (size_t i = 0; i < idx.size(); ++i) mx = std::max(mx, (double) logits[(size_t) idx[i]]);
        double sum = 0;
        for (size_t i = 0; i < idx.size(); ++i) {
            p[i] = std::exp(((double) logits[(size_t) idx[i]] - mx) / temp);
            sum += p[i];
        }
        for (auto& v : p) v /= sum;
        if (top_p < 1.0) {
            double c = 0;
            size_t keep = p.size();
            for (size_t i = 0; i < p.size(); ++i) {
                c += p[i];
                if (c >= top_p) { keep = i + 1; break; }
            }
            p.resize(keep);
            idx.resize(keep);
            sum = 0;
            for (double v : p) sum += v;
            for (auto& v : p) v /= sum;
        }
        std::discrete_distribution<int> dist(p.begin(), p.end());
        return idx[(size_t) dist(rng)];
    }
};

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        if (*p == ',' || *p == ' ') { ++p; continue; }
        char* e = nullptr;
        long x = std::strtol(p, &e, 10);
        if (e == p) throw std::runtime_error("bad ids");
        v.push_back((int) x);
        p = e;
    }
    return v;
}

bool parse_gen(const std::string& line, int& max_new, std::map<std::string, double>& keys,
               std::vector<int>& ids) {
    std::istringstream is(line);
    std::string cmd;
    if (!(is >> cmd) || cmd != "GEN") return false;
    if (!(is >> max_new)) return false;
    std::string p;
    while (is >> p) {
        const size_t eq = p.find('=');
        if (eq != std::string::npos) {
            try { keys[p.substr(0, eq)] = std::stod(p.substr(eq + 1)); } catch (...) { return false; }
        } else {
            for (int id : parse_ids(p)) ids.push_back(id);
        }
    }
    return !ids.empty();
}

long long ms_between(const std::chrono::steady_clock::time_point& a,
                     const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, ids_s = "1", out, prof_out, profile_in;
    int n = 1, ctx = 2048, eos = -1;
    bool serve = false, batch = true, kv_f32 = false;
    int threads = 8;
    double cache_gb = 0.0;
    double vram_gb = 0.0;
    int ssd_policy = 0;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("missing value");
                return argv[i];
            };
            if (a == "--serve") serve = true;
            else if (a == "--no-batch") batch = false;
            else if (a == "--layer-split") { (void) next(); }   // (the server's multi-GPU shape: experts, not layers)
            else if (a == "--kv-f32") kv_f32 = true;
            else if (a == "--kv-f16") kv_f32 = false;
            else if (a == "--model") model = next();
            else if (a == "--ids") ids_s = next();
            else if (a == "--n") n = std::stoi(next());
            else if (a == "--ctx" || a == "--max-context") ctx = std::stoi(next());
            else if (a == "--out") out = next();
            else if (a == "--eos") eos = std::stoi(next());
            else if (a == "--gpus") { (void) next(); }
            else if (a == "--threads") threads = std::max(1, std::stoi(next()));
            else if (a == "--expert-cache-gb" || a == "--ssd-cache" || a == "--expert-cache") {
                const std::string v = next();
                if (v == "auto") cache_gb = -1.0;
                else if (v == "off") cache_gb = 0.0;
                else cache_gb = std::max(0.0, std::stod(v));
            }
            else if (a == "--ssd-policy") {
                const std::string v = next();
                ssd_policy = v == "lfu" ? 1 : 0;
            }
            else if (a == "--vram-cache-gb") vram_gb = std::max(0.0, std::stod(next()));
            else if (a == "--profile-out") prof_out = next();
            else if (a == "--expert-profile") profile_in = next();
            else throw std::runtime_error("unknown option " + a);
        }
        Ergo m;
        m.ctx = ctx;
        m.kv_f32 = kv_f32;
        m.threads = threads;
        m.cache_max = cache_gb > 0 ? (size_t) (cache_gb * 1024.0 * 1024.0 * 1024.0) : 0;
        m.cache_auto = cache_gb < 0;
        m.cache_policy = ssd_policy;
        m.vram_gb = vram_gb;
        m.prof_out = prof_out;
        m.profile_path = profile_in;
        m.load(model);
        m.pool_start(threads);
        if (eos >= 0) m.eos = eos;

        if (!serve) {
            std::vector<int> ids = parse_ids(ids_s);
            if (ids.empty()) ids.push_back(1);
            if (batch) {
                m.forward_batch(ids, 0);
            } else {
                for (size_t i = 0; i < ids.size(); ++i) m.forward_token(ids[i], (int) i);
            }
            for (int i = 0; i < n; ++i) {
                int tok = m.greedy();
                std::printf("%d\n", tok);
                std::fflush(stdout);
                if (tok == m.eos) break;
                m.forward_batch(std::vector<int>{tok}, (int) (ids.size() + i));
            }
            m.profile_write();
            if (!out.empty()) {
                std::ofstream f(out, std::ios::binary);
                f.write(reinterpret_cast<const char*>(m.logits.data()), (std::streamsize) m.logits.size() * 4);
            }
            return 0;
        }

        // Maya's engine protocol: INFO / READY, then GEN, T, DONE; QUIT.
#if defined(MAYA_ERGO_GPU)
        std::printf("INFO engine=maya-ergo ssd=1\n");
#else
        std::printf("INFO engine=maya-ergo-cpu ssd=1\n");
#endif
        std::printf("READY %d stop\n", ctx);
        std::fflush(stdout);
        std::mt19937 rng(1234567);
        for (std::string line; std::getline(std::cin, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "QUIT") break;
            if (line == "STOP" || line.empty()) continue;
            if (line.rfind("GEN ", 0) != 0) {
                std::printf("ERR unknown command\n");
                std::fflush(stdout);
                continue;
            }
            int max_new = 0;
            std::map<std::string, double> keys;
            std::vector<int> ids;
            if (!parse_gen(line, max_new, keys, ids) || (int) ids.size() >= ctx) {
                std::printf("ERR bad GEN\n");
                std::fflush(stdout);
                continue;
            }
            if (keys.count("seed")) rng.seed((uint32_t) (int64_t) keys.at("seed"));
            const auto t0 = std::chrono::steady_clock::now();
            try {
                m.forward_batch(ids, 0);
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                continue;
            }
            const auto t1 = std::chrono::steady_clock::now();
            int generated = 0;
            const char* reason = "length";
            for (int g = 0; g < max_new && (int) ids.size() + g < ctx; ++g) {
                int tok = m.pick(keys, rng);
                std::printf("T %d\n", tok);
                std::fflush(stdout);
                ++generated;
                if (tok == m.eos) { reason = "stop"; break; }
                try {
                    m.forward_batch(std::vector<int>{tok}, (int) (ids.size() + g));
                } catch (const std::exception& e) {
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    reason = "error";
                    break;
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            std::printf("DONE %d %zu %lld %lld %s\n", generated, ids.size(),
                        ms_between(t0, t1), ms_between(t1, t2), reason);
            std::fflush(stdout);
        }
        m.profile_write();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", kEngineName, e.what());
        return 1;
    }
    return 0;
}
