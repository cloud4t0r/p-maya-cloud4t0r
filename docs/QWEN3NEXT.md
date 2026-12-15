# Qwen3-Coder-Next

**[Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)** (Qwen; 80 B parameters, about 3 B active for
a token, Apache-2.0) runs on Maya's `maya-qwen4moe` engine, the one Qwen4-35B-A3B uses
([QWEN4.md](QWEN4.md)). It is the plain ancestor of the `qwen4exp` architecture: no MTP block, no PLE/engram
table, no QSA indexer, no hyper-connections and no vision tower. Its exact maths are in
[qwen3next/SPEC.md](qwen3next/SPEC.md). Back to the [models](MODELS.md).

**Licence:** the engine is under the Project Maya Attribution License 1.0 (SPDX identifier
`LicenseRef-Maya-Attribution-1.0`), not MIT; its text is in [qwen4moe/LICENSE](qwen4moe/LICENSE), and
[LICENSES.md](../LICENSES.md) lists every path and its licence. The model weights are Apache-2.0
([LICENSE.qwen3next](../LICENSE.qwen3next)); the setup reads unsloth's GGUF quants.

## The model

| | |
| --- | --- |
| Total / active | 80 B / about 3 B a token |
| Layers | 48 trunk layers |
| Attention | 36 Gated DeltaNet layers; 12 full-attention layers (3, 7, ..., 47), 16 query heads, 2 KV heads, head 256, partial RoPE on 64 values |
| Experts | 512 routed experts a layer, 10 used a token, beside one shared expert |
| Draft block / n-gram table / pictures | none |
| Vocabulary / context | 151,936 tokens / 262,144 positions |
| Tokenizer / chat | Qwen2 byte-level BPE (`pre "qwen2"`), Qwen `<\|im_start\|>`/`<\|im_end\|>` turns and XML tool calls; no thinking blocks (it answers directly) |

The GGUF files are read in place by `maya-qwen4moe`: no conversion and no pack step. The setup writes the tokenizer
from the GGUF (into `<model folder>/maya-qwen4moe/tokenizer`) and the chat template it carries.

## Where it runs

The same backends as the engine: **NVIDIA GPUs** (CUDA; V100 / RTX 20 and newer, Pascal experimental), **AMD
Radeon GPUs on Linux** (HIP), **Intel Arc discrete GPUs** (SYCL, preview; Windows or WSL2), and **x86-64 CPUs**
(Linux and Windows). On NVIDIA and AMD, several GPUs can share the model through layer splitting (`--gpus`,
`--layer-split auto`). It is text only, one request at a time for now; the mixed AMD + NVIDIA helper GPU and
tensor/expert parallel are not available for it.

| | |
| --- | --- |
| NVIDIA (`sm_70` and newer, CUDA; Pascal experimental) | one GPU, or several cards sharing the model via layer split; Linux and Windows |
| AMD Radeon / Ryzen AI Max (HIP) | Linux; one or several GPUs via layer split |
| Intel Arc discrete GPUs (SYCL, preview) | Windows and Linux (WSL2); plain decoding there for now |
| Linux / Windows x86-64 CPU | runs without a GPU, or holds overflow experts in RAM when a quant does not fit VRAM |
| macOS | not supported |

## The files

[unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) at one pinned revision
(`ce09c67b53bc8739eef83fe67b2f5d293c270632`): 22 UD GGUF quants, one file each, pinned by size and sha256 in
`tools/qwen4/qwen3next_download.json`. The setup lists them from the manifest; the recommended one is the largest
whose main file fits this PC's GPUs with room for the context (hybrid VRAM + RAM where it fits there, otherwise the
smallest, since a quant is never refused - it runs from the drive, slower).

| Quant | Setup id (`--model`) | Download |
| --- | --- | ---: |
| **UD-TQ1_0** | `qwen3-coder-next-ud-tq1_0` | 18.9 GB |
| **UD-IQ1_S** | `qwen3-coder-next-ud-iq1_s` | 21.5 GB |
| **UD-IQ1_M** | `qwen3-coder-next-ud-iq1_m` | 21.7 GB |
| **UD-IQ2_XXS** | `qwen3-coder-next-ud-iq2_xxs` | 23.3 GB |
| **UD-IQ2_M** | `qwen3-coder-next-ud-iq2_m` | 25.0 GB |
| **UD-Q2_K_XL** | `qwen3-coder-next-ud-q2_k_xl` | 26.8 GB |
| **UD-IQ3_XXS** | `qwen3-coder-next-ud-iq3_xxs` | 28.5 GB |
| **UD-IQ3_S** | `qwen3-coder-next-ud-iq3_s` | 29.7 GB |
| **UD-Q3_K_S** | `qwen3-coder-next-ud-q3_k_s` | 33.3 GB |
| **UD-Q3_K_M** | `qwen3-coder-next-ud-q3_k_m` | 35.9 GB |
| **UD-Q3_K_XL** | `qwen3-coder-next-ud-q3_k_xl` | 36.3 GB |
| **UD-IQ4_XS** | `qwen3-coder-next-ud-iq4_xs` | 38.4 GB |
| **UD-IQ4_NL** | `qwen3-coder-next-ud-iq4_nl` | 39.2 GB |
| **UD-Q4_K_S** | `qwen3-coder-next-ud-q4_k_s` | 46.1 GB |
| **UD-Q4_K_M** | `qwen3-coder-next-ud-q4_k_m` | 49.3 GB |
| **UD-Q4_K_XL** | `qwen3-coder-next-ud-q4_k_xl` | 49.6 GB |
| **UD-Q5_K_S** | `qwen3-coder-next-ud-q5_k_s` | 55.8 GB |
| **UD-Q5_K_M** | `qwen3-coder-next-ud-q5_k_m` | 59.2 GB |
| **UD-Q5_K_XL** | `qwen3-coder-next-ud-q5_k_xl` | 59.5 GB |
| **UD-Q6_K** | `qwen3-coder-next-ud-q6_k` | 65.8 GB |
| **UD-Q6_K_XL** | `qwen3-coder-next-ud-q6_k_xl` | 73.1 GB |
| **UD-Q8_K_XL** | `qwen3-coder-next-ud-q8_k_xl` | 86.3 GB |

The files go to `Maya-data/models/Qwen3-Coder-Next/` beside the Maya folder unless `--models-dir` says where.
Single-file quants (UD-TQ1_0 through UD-Q4_K_XL) sit directly in it; the six larger quants (UD-Q5_K_S through
UD-Q8_K_XL) come in three numbered parts under their own `<quant>/` subfolder, as in the repo. `maya-qwen4moe/` holds
the tokenizer and this PC's calibration store.

## Setting it up

```sh
./maya.sh --setup --model qwen3-coder-next-ud-q4_k_xl          # a quant by its setup id
./maya.sh --setup --model qwen3-coder-next                    # asks which quant and the context
./maya.sh --setup --model qwen3-coder-next --qwen3next-quant UD-Q6_K
./maya.sh --setup --model qwen3-coder-next --model-dir /path/to/Qwen3-Coder-Next   # files you already have
./maya.sh --check --model qwen3-coder-next-ud-q4_k_xl          # only check the PC and show the suggested quant
```

On Windows: `START-MAYA.bat --setup --model ...`. The setup id `qwen3-coder-next-<quant>` and the quant name
`--qwen3next-quant UD-Q6_K` (or full name `Qwen3-Coder-Next-UD-Q6_K`, file name, or
`unsloth/Qwen3-Coder-Next-GGUF:UD-Q6_K`) name the same files, in any case. `--model qwen3-coder-next` alone asks
which quant. `--model-dir` takes the folder with the file (or a GGUF of your own, checked by
`tools/qwen4moe_detect.py`).

The setup runs the same steps as the other models: checks the PC, asks the choices (context, KV format, drafting),
builds `maya-qwen4moe` (`build/maya-qwen4moe`), downloads what is missing (resumable, disk checked first, every
file's sha256 verified after), writes the tokenizer and chat template from the GGUF into
`<model folder>/maya-qwen4moe/tokenizer` (a `chat_template.jinja` you put beside the model wins), writes the config
`maya-qwen3-coder-next-<quant>.json` (a GGUF of your own: `maya-qwen3-coder-next.json`) and its start script
`run-maya-qwen3-coder-next-<quant>.sh`, and with the setup screen starts the dashboard.

The dashboard shows "Qwen3-Coder-Next · UD-Q4_K_XL"; the API calls it `qwen3-coder-next`. `--yes` takes every
suggested answer; `--context` sets the context; `--qwen4moe-kv f16|q8` sets the cache; `--drafting lookup|off`
the drafting; `--calibrate` clears what the engine measured on this PC; `--bench` runs the standard speed test.

### The Models page and downloads

The Models page lists all 22 quants under **Qwen3-Coder-Next** (in the "Download a model" list) and its settings
sheet offers only what the engine takes for it: context, GPUs, VRAM kept free, KV cache (F16, the default, or Q8),
drafting (Lookup or Off), prompt chunk and CPU threads. A download from the page runs the setup's own command
(`--setup --model qwen3-coder-next-<quant> --download-model --yes --plain --no-start`) and writes the same config.

## Drafting, context and memory

- **Drafting:** the prompt lookup (`--drafting lookup`, the default), with the server's copy/edit policy turning it
  on for copy/edit requests (`lookup_policy: copy_edit` in the config). There is no MTP block or n-gram table; `off`
  decodes token by token. On Intel GPUs the setup writes `off` (plain decoding there for now). The copy/edit policy
  needs `maya-qwen4moe`'s own server support; lookups are verified by the full model, so they do not change the
  model's greedy answers.
- **Context:** 262,144 tokens trained; the setup offers 8K, 32K, 64K, 128K (the default) and 256K. The Models page
  warns that sizes past 32K have not been run end to end on this model yet. KV cache: F16 default (24,576 bytes a
  context token for the 12 full-attention layers), Q8 option (13,056 bytes a token); the GDN layers keep a fixed
  state per sequence. On the CPU the reference cache is kept in FP32.
- **Experts and profile:** the same placement as Qwen4-35B-A3B: experts VRAM does not hold stay in RAM (or on the
  drive if neither holds them), experts are placed by use, and idle VRAM is lent to them where that helps
  (`MAYA_Q4_GPU_EXPERT_LEND=auto` is on for plain `qwen3next` models). The learned expert profile is created on
  the PC at the first start and kept beside the calibration store:
  `<model folder>/maya-qwen4moe/expert-profile-<quant>.bin` (`expert-profile.bin` for a GGUF of your own). It
  depends on your use, not on the hardware; deleting it or starting on another PC starts fresh and learns again.
  Its counted history is capped at 1,000,000 picks by default (`MAYA_Q4_EXPERT_PROFILE_CAP=0` disables the cap,
  another number changes it). The calibration store is `<model folder>/maya-qwen4moe/qwen4moe-calibration-<quant>.txt`
  (or `qwen4moe-calibration.txt`); the engine measures at its first start and keeps what it measures there.
- **Defaults:** sampling temperature 1.0, top-p 0.95, top-k 20, min-p 0; no thinking mode (`reasoning_effort:
  "none"`), matching its chat template. The engine argument `--reserve-gb` takes one GiB value for every GPU or a
  comma-separated list, one per selected GPU in order (`--reserve-gb 0.5,1.0` leaves 512 MiB free on device 0 and
  1 GiB on device 1); the setup writes one value (3 GiB on AMD, or `--vram-reserve-mib N`).

## The APIs and limits

The same server as every Maya model (OpenAI Chat Completions and Responses, Anthropic Messages, `/v1/models`,
`/health`); text only and one answer at a time. Not available for this model: MTP drafting, an n-gram/PLE table,
pictures, `--parallel` above 1, tensor/expert parallel, the mixed AMD+NVIDIA helper, and a refusal-direction file
(the Models page shows no ablation switch). All engine switches shared with Qwen4-35B-A3B:
[qwen4moe/SWITCHES.md](qwen4moe/SWITCHES.md).
