# Amazon Ergo on Maya

Amazon Ergo (1.1 T total, ~55 B active, 1 M context, text only) runs on its own
engine, `maya-ergo` (CUDA or HIP) or `maya-ergo-cpu` (no GPU). The engine is a
native C++ implementation of Ergo's graph: GQA + sliding-window/global attention,
sigmoid top-8 MoE, squared ReLU, per-expert output RMSNorm, shared expert.

The GPU build uses every visible device: the expert cache is split across them
and each expert is computed on the device that owns it. On a 2×96 GB machine the
setup asks for 160 GB of cache (80% of the VRAM, capped at 160 GB).

## Files

- GGUF: `HumanjavaEnterprises/Ergo-upstream-GGUF`, the `IQ2_XXS-onecard` set
  (7 shards, ~285 GB). The source is `Amazon-FMR/Ergo`.
- Tokenizer: `tokenizer.json` from `Amazon-FMR/Ergo` and the model's
  `chat_template.jinja`, in `<model folder>/maya-ergo/tokenizer/`.
- Config: `maya-ergo.json`, written by the setup.

## Setup

```sh
./maya.sh --setup --model ergo --model-dir /path/to/Ergo-IQ2_XXS
./maya.sh --setup --backend hip --model ergo --model-dir /path/to/Ergo-IQ2_XXS  # AMD
```

The setup finds the first shard, exports/reuses the tokenizer, builds the engine
and writes the config. The GGUF set is pinned in `tools/ergo/download.json`
(repo, revision, each shard's size and sha256); when the folder does not have
them, the setup offers the ~285 GB download (resumable), then the tokenizer and
chat template from `Amazon-FMR/Ergo`. `--download-model` skips the question.

## Running

```sh
./maya.sh                 # the installed config (maya-ergo.json)
./run-maya-ergo.sh
```

Engine options in the config's `args`:

| Option | Meaning |
|---|---|
| `--max-context N` | context (default 8192) |
| `--threads N` | CPU workers for the expert groups (default 8) |
| `--expert-cache-gb N` | RAM expert cache, off by default |
| `--vram-cache-gb N` | VRAM expert cache, total across the GPUs; the setup picks 80% of their VRAM when a card has 64 GB or more |
| `--no-batch` | prompt token by token (benchmarking only) |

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
cache. On the 2×96 GB target it keeps 160 GB of experts instead.

On a machine with ~320 GB of RAM the whole model stays in memory and this
overhead disappears.

## Limits

- Text only, one request at a time, no drafting, no tensor parallel.
- The first answer after a cold start is slow; the page cache then keeps what it
  can.
- The engine's `--gpus` argument is accepted for the config's shape but the
  current HIP path uses GPU 0 only.
