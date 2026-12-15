# qwen3next: Qwen3-Coder-Next specification

Project Maya - qwen3next

Reference: llama.cpp at commit 32da68d (the clone under `build-ergo/llama.cpp`), `src/models/qwen3next.cpp`
(`llama_model_qwen3next::load_arch_hparams / load_arch_tensors`, `graph::graph`,
`build_layer_attn`, `build_layer_attn_linear`, `build_layer_ffn`) and `src/models/delta-net-base.cpp`.
Architecture name in the GGUF: `qwen3next`. The model: Qwen/Qwen3-Coder-Next (80B-A3B, Apache 2.0).

This is the plain ancestor of `qwen4exp`: **no hyper-connections, no PLE / n-gram table, no QSA indexer,
no MTP**. The trunk is a plain residual stack of 48 layers: Gated DeltaNet layers and full-attention layers
(one full attention every `full_attention_interval` layers, the fourth: layers 3, 7, ..., 47 at index 0).

## 1. GGUF keys (`qwen3next.*`)

| Key | Value (Qwen3-Coder-Next) | Use |
|---|---|---|
| `embedding_length` | 2048 | E, residual width |
| `block_count` | 48 | L (no `nextn_predict_layers`) |
| `expert_count` | 512 | n_exp |
| `expert_used_count` | 10 | k_exp |
| `expert_feed_forward_length` | 512 | F_e |
| `expert_shared_feed_forward_length` | 512 | F_s |
| `attention.head_count` | 16 | H |
| `attention.head_count_kv` | 2 | H_kv |
| `attention.key_length` / `value_length` | 256 | D |
| `attention.layer_norm_rms_epsilon` | 1e-6 | eps |
| `rope.dimension_count` | 64 | n_rot (partial RoPE on 64 of 256 dims) |
| `rope.freq_base` | 5000000 | theta |
| `full_attention_interval` | 4 | is_recr[i] = ((i+1) % 4 != 0) |
| `ssm.conv_kernel` | 4 | K_c |
| `ssm.group_count` | 16 | H_k (key heads) |
| `ssm.inner_size` | 4096 | value_dim = d_k * H_v |
| `ssm.state_size` | 128 | d_k (head dim) |
| `ssm.time_step_rank` | 32 | H_v (value heads) |
| `context_length` | 262144 | context |
| `vocab` (`tokenizer.ggml.tokens`) | 151936 | V |

`tokenizer.ggml.model` = gpt2, `tokenizer.ggml.pre` = qwen2, EOS = 151645, BOS = 151643.
No `expert_weights_scale` (routed_scaling_factor absent -> 1.0); `norm_topk_prob` is true (renormalise the
top-k weights). No attention bias.

Derived: key_dim = d_k * H_k = 2048; value_dim = d_k * H_v = 4096; conv_dim = 2*key_dim + value_dim = 8192.
Full attention: 16 query heads, 2 KV heads (8 query heads share a KV head), head_dim 256, full RoPE is
partial (n_rot 64). GDN: 16 key heads, 32 value heads (value head j reads key head j / (H_v / H_k), integer
division: j // 2 - value heads 2h and 2h+1 share key head h), d_k 128.

## 2. Tensors

Every block (`blk.N.*`), trunk only, and the shared ones:

- every layer: `attn_norm.weight` [E] (RMSNorm), `post_attention_norm.weight` [E] (RMSNorm),
  MoE: `ffn_gate_inp.weight` [E, n_exp], `ffn_gate_exps.weight` [E, F_e, n_exp],
  `ffn_up_exps.weight` [E, F_e, n_exp], `ffn_down_exps.weight` [F_e, E, n_exp],
  shared expert: `ffn_gate_inp_shexp.weight` [E, 1], `ffn_gate_shexp.weight` [E, F_s],
  `ffn_up_shexp.weight` [E, F_s], `ffn_down_shexp.weight` [F_s, E];
- GDN layers (i not multiple of 4): `attn_qkv.weight` [E, conv_dim] (fused q | k | v, in that order),
  `attn_gate.weight` [E, value_dim] (z), `ssm_ba.weight` [E, 2*dt_rank] (b then a),
  `ssm_dt.bias` [dt_rank], `ssm_a` [dt_rank], `ssm_conv1d.weight` [K_c, conv_dim],
  `ssm_norm.weight` [d_k], `attn_output.weight` [value_dim, E];
- full-attention layers (i % 4 == 3): `attn_q.weight` [E, 2*D*H] (per head q | gate), `attn_k.weight`
  [E, D*H_kv], `attn_v.weight` [E, D*H_kv], `attn_q_norm.weight` [D], `attn_k_norm.weight` [D],
  `attn_output.weight` [D*H, E];
- `token_embd.weight` [E, V], `output_norm.weight` [E], `output.weight` [E, V].

## 3. Forward

All activations F32.

1. `x = token_embd[token]`.
2. For each layer il (0..L-1):
   a. `cur = RMSNorm(x, attn_norm)`.
   b. Linear attention (GDN): `qkv = attn_qkv·cur` split as q|k|v (key_dim, key_dim, value_dim);
      `z = attn_gate·cur`; `ba = ssm_ba·cur` split b|a (dt_rank each); `beta = sigmoid(b)`;
      `alpha = softplus(a + ssm_dt)`; `gate = alpha * ssm_a` (ssm_a is negative in the weights);
      causal depthwise conv1d over time on `qkv` with kernel `ssm_conv1d` (state = last K_c-1 rows),
      then SiLU; L2-normalise q and k per head (eps 1e-6); repeat-interleave q,k from 16 to 32 heads
      (value head j reads key head j / (H_v / H_k), integer division: j // 2 - value heads 2h and 2h+1 share
      key head h); gated delta rule with state S [32][128][128] (f32) and decay
      `gate` (per value head, per token): `S = S * exp(gate) + beta * k * (v - S·k)`, `out = S·q`
      (the llama.cpp gated-delta-net recurrence, delta-net-base.cpp); gated RMSNorm: `out = RMSNorm_per_head(out, ssm_norm) * SiLU(z)`;
      flatten heads (value_dim), `x += attn_output·out`.
   c. Full attention: `qg = attn_q·cur`, per head q (D=256) then gate (D=256); `q = RMSNorm(q, attn_q_norm)`,
      `k = RMSNorm(attn_k·cur, attn_k_norm)`, `v = attn_v·cur`; partial RoPE (n_rot=64) on q and k at the
      token position (theta 5e6); GQA attention with scale 1/sqrt(256) (8 query heads per KV head, causal
      over the K/V cache, K/V in f16 by default); `attn = attn * sigmoid(gate)`; flatten (D*H);
      `x += attn_output·attn`.
   d. `x = x + attn_out` (plain residual).
   e. `cur = RMSNorm(x, post_attention_norm)`.
   f. MoE: `logits = ffn_gate_inp·cur`; `p = softmax(logits)`; top-k (10) by p; weights = p[top] /
      max(sum, 6.103515625e-5) (norm_topk_prob, scale 1); for each picked expert e:
      `y_e = (down_e · (SiLU(gate_e · cur) * (up_e · cur)))`; `moe = sum_e w_e * y_e`.
      Shared expert: `shexp = down_s · (SiLU(gate_s · cur) * (up_s · cur)) * sigmoid(ffn_gate_inp_shexp · cur)`.
      `x += moe + shexp`.
3. `h = RMSNorm(x, output_norm)`; `logits = output·h`.

No MTP block in this checkpoint (`nextn_predict_layers` absent). If a future GGUF has one, its graph is the
same layer with `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`, `nextn.shared_head_head`.

## 4. State (per sequence)

- full attention layers (12): K/V cache [n][D*H_kv] each (f16 default, q8/f32 options).
- GDN layers (36): conv state [K_c-1][conv_dim] (3*8192 floats) and the recurrent state S [32][128][128]
  (524288 floats) per layer. No PLE history, no indexer keys.

KV per token: 12 layers * 2 (K,V) * 2 * 256 values. f16: 12*2*512*2 = 24576 bytes a token; at 262144 tokens
the K/V is 6.4 GB in f16 (3.2 GB in q8).

## 5. Tokenizer and chat

Qwen2 byte-level BPE (vocab 151936, `tokenizer.ggml.pre` = `qwen2`), the GGUF's template (Qwen's
`<|im_start|>`/`<|im_end|>` turns and XML tool calls; no thinking blocks - the model answers directly).
