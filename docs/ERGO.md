# Amazon Ergo on Maya

Amazon Ergo (1.1 T total, ~55 B active, 1 M context, text only) runs on its own
engine, `maya-ergo` (CUDA or HIP) or `maya-ergo-cpu` (no GPU). The engine is a
native C++ implementation of Ergo's graph: GQA + sliding-window/global attention,
sigmoid top-8 MoE, squared ReLU, per-expert output RMSNorm, shared expert.

The GPU build uses every visible device: the expert cache is split across them
and each expert is computed on the device that owns it. On a 2×96 GB machine the
setup asks for 153 GB of cache (80% of the VRAM, capped at 160 GB).

## Files

- GGUF: `HumanjavaEnterprises/Ergo-upstream-GGUF`, the `IQ2_XXS-onecard` set
  (7 shards, ~285 GB). The source is `Amazon-FMR/Ergo`.
- Tokenizer: `tokenizer.json` from `Amazon-FMR/Ergo` and the model's
  `chat_template.jinja`, in `<model folder>/maya-ergo/tokenizer/`.
- Config: `maya-ergo.json`, written by the setup.

## Setup

```sh
./maya.sh --setup --backend cuda --model ergo --model-dir /path/to/Ergo-IQ2_XXS  # NVIDIA
./maya.sh --setup --backend hip  --model ergo --model-dir /path/to/Ergo-IQ2_XXS  # AMD
./maya.sh --setup --model ergo --model-dir /path/to/Ergo-IQ2_XXS                 # engine on the CPU only
```

The setup finds the first shard, exports/reuses the tokenizer, installs the
Python `tokenizers` package into `.venv` (the server loads Ergo's
`tokenizer.json` with it), builds the engine and writes the config. The GGUF set is pinned in `tools/ergo/download.json`
(repo, revision, each shard's size and sha256); when the folder does not have
them, the setup offers the ~285 GB download (resumable), then the tokenizer and
chat template from `Amazon-FMR/Ergo`. `--download-model` skips the question.

## Context and KV cache

Ergo's context goes up to 1M tokens, but the KV cache lives in RAM, so the setup
only offers the contexts that fit. The cache is f16 and follows the graph: the 16
global layers keep every token, the 48 sliding-window layers only the last 512.
That is 64 KiB per token, plus a fixed 0.1 GB:

| Context | KV cache |
|---:|---:|
| 32K | 2.3 GB |
| 128K | 8.7 GB |
| 256K | 17.3 GB |
| 512K | 34.5 GB |
| 1M | 68.8 GB |

The rule is: the model is mapped, so when the RAM holds it (285 GB plus 16 GB for
the OS) the rest is shared between the KV cache and the page cache, and every
context is offered. When it does not, half the RAM goes to the KV cache and the
menu stops at the largest that fits, with 32K recommended so the page cache keeps
the experts.

On a 512 GB PC with the 285 GB model, the setup offers 2K to 1M and recommends
1M. An explicit `--context` larger than the RAM allows is refused before any
download.

The KV cache is host RAM: it is not part of `--vram-cache-gb`, which only holds
expert weights. `--kv-f32` keeps it in f32 instead (double the RAM, the baseline
used for the parity checks); `--kv-f16` is the default.

## Running

```sh
./maya.sh                 # the installed config (maya-ergo.json)
./run-maya-ergo.sh
```

Engine options in the config's `args`:

| Option | Meaning |
|---|---|
| `--max-context N` | context (the setup writes the chosen one, up to 1M) |
| `--threads N` | CPU workers: the attention, dense and shared-expert rows are split across them (the routed expert groups cap at 8); the setup asks for `cores - 2`, up to 96 |
| `--expert-cache-gb N` | RAM expert cache; the setup sets it to hold the whole model when the RAM allows (269 GiB on a 512 GB PC) |
| `--vram-cache-gb N` | VRAM expert cache, total across the GPUs; off by default, and the setup leaves it off unless the model fits in the cards (see below) |
| `--kv-f32` | f32 KV cache instead of f16 (double the RAM; the parity baseline) |
| `--no-batch` | prompt token by token (benchmarking only) |

A long prompt is fed in chunks of 2048 tokens: the per-layer scratch is sized by
the prompt, not the context, so a big `--max-context` does not allocate it. The
KV cache itself is allocated once for the whole context.

## Performance measured here

Machine: 2×16 GB AMD (RX 6800 + RX 9070), 62 GB RAM, NVMe.

| Run | Result |
|---|---:|
| first 4 tokens (cold page cache) | 42 s, 31 GB read |
| 3 prompt + 1 generated (warm) | 7,8 s |
| 3 prompt + 4 generated (warm) | 23,5 s |
| 49-token Ergo system prompt (CPU) | ~4 min |

The experts are read on demand from the mapped GGUF; the page cache does the
caching. The GPU path works (`--vram-cache-gb 20`, both 16 GB cards, same token) but is
slower on this machine because 20 GB of VRAM cannot compete with ~43 GB of page
cache.

The same holds on a 2×96 GB machine: the 285 GB model does not fit in the cards,
and the GPU path copies every routed expert over PCIe for each token (64 layers ×
8 experts × 17 MB ≈ 8.9 GB, from pageable memory). Measured there: **0.3 tok/s**
before the CPU pool below. The setup therefore leaves `--vram-cache-gb` at 0 when
the model is larger than the cards and uses the CPU lane with the page cache. Put
`--vram-cache-gb 153` back in `maya-ergo.json` to compare on your machine.

The attention, dense and shared-expert matvecs used to run on one thread
(~17 billion MACs a token); they are now split by rows across `--threads` workers,
which is where a many-core machine pays off. A one-token decode also splits each
routed expert's rows across the pool; a prompt keeps one thread per routed expert
(up to 8) because a 466-token prompt already has all 256 experts of a layer to
spread over the workers.

On a machine with ~320 GB of RAM the whole model stays in memory and the CPU lane
reads it at RAM speed. When the setup sees that the RAM holds the model beside
the context, it sets `--expert-cache-gb` to the model's size: the **first prompt
reads all 285 GB once** (about 4 minutes at 1.2 GB/s) and the cache keeps them
afterwards. Every later prompt and answer comes from RAM.

## Limits

- Text only, one request at a time, no drafting, no tensor parallel.
- The first answer after a cold start is slow: it reads the whole model once. The
  explicit RAM cache (see above) keeps it from then on; a restart reads it again
  unless the page cache still holds the shards.
- The KV cache and attention run on the CPU: the GPUs hold experts only. Reading
  a 1M-token prompt is therefore O(n²) on the CPU and very slow; generating at a
  long position is O(n) per token, which is the usable case.
- The GPU expert path handles one token at a time (`T == 1`) and IQ2_XXS weights;
  a prompt is computed by the CPU.
