# YAL LastKV Source Audit — Round 1

Date: 2026-12-28

## Verified findings

### 1. Core architecture
The released LLM implementation is a custom Llama-derived architecture named `CustomRecurrentMarinAKV254ReuseKVForCausalLM`. It is not a drop-in modification to stock Llama attention.

The configuration enforces:
- `chunk_size=1024`
- final-layer KV reuse (`v_gap` must reach the final layer)
- learnable value rescaling (`deep_rescale_mode='v'`)
- compatible query/KV head counts

### 2. KV-cache lifecycle
`LastKVCache` stores:
- `deep`: completed history represented by the final layer's KV
- `previous`: the immediately preceding chunk's per-layer KV
- `current`: the current chunk's per-layer KV

At a chunk boundary, the implementation promotes the final layer's current KV into `deep`, moves current state into `previous`, and resets current state.

Within attention:
- old history reads the shared final-layer K/V;
- the previous chunk blends shared deep K/V with the layer's own previous K/V;
- the current chunk retains its own layer KV.

This is a recurrent state mechanism, not ordinary KV quantization or eviction.

### 3. Memory implication
The repository documentation reports older history at approximately 4 KiB/token for the released 8B configuration in its vLLM implementation, versus 128 KiB/token for a same-shape Transformer KV cache. This is a cache-memory reduction, not a reduction of model weights.

### 4. vLLM status
The released vLLM documentation currently states that its server runs one model per GPU and does not implement tensor or pipeline parallelism. Therefore the public implementation is not yet a direct solution for a large multi-GPU MoE model such as DeepSeek-V4-Pro.

The vLLM code does contain sophisticated batching and chunk-aligned scheduling machinery, but its validated runtime contract is still constrained and version-pinned.

### 5. Training vs inference boundary
The repository includes separate training code for 124M, 760M and 8B models. The released inference checkpoint is trained with the LastKV recurrence; stock Llama attention plus a standard `DynamicCache` cannot reproduce the checkpoint.

Therefore, simply adding LastKV cache logic to an arbitrary pretrained DeepSeek/Qwen checkpoint is not expected to preserve model behavior without architecture/training adaptation.

### 6. Multi-GPU
The current released vLLM serving README explicitly states no tensor or pipeline parallelism. The compatibility/runtime code also contains strict runtime profiles and fail-closed checks.

## YAL implications

### High-value opportunity
Use LastKV as a research baseline for a new YAL memory layer that separates:
1. persistent external memory (YAL Memory Engine), and
2. transient recurrent model state (LastKV-style KV state).

### Main engineering challenge
The key research problem is not implementing the cache container. It is adapting the recurrent attention semantics to modern MoE architectures while retaining correctness, multi-GPU support, and measurable memory/latency benefits.

### Recommended next audit
1. Trace the exact model tensor shapes through `LastKVAttention.forward`.
2. Identify every dependency on Llama/Morin-style architecture assumptions.
3. Map the recurrence onto a Qwen/DeepSeek-style attention block.
4. Determine the minimum training/fine-tuning required for a pretrained model to use the new cache semantics.
5. Separately prototype multi-GPU tensor-parallel state ownership without changing `main`.

## Safety
No production environment, production database, or destructive operation was touched. Main branch remains unchanged.
