# YAL LastKV Architecture Adjustment — Qwen / DeepSeek Mapping

Date: 2026-12-28

## Decision

YAL will not treat LastKV as a universal drop-in KV-cache optimization.

Instead, maintain two adaptation tracks:

### Track A — Qwen-style attention (first implementation target)
Use the existing LastKV recurrent state semantics at the historical-KV boundary while preserving the model's native:
- Q/K/V projection interface
- GQA head layout
- Q/K normalization where present
- RoPE positioning
- causal attention
- tensor-parallel ownership

Goal: establish the first end-to-end YAL recurrent-KV prototype with the smallest architectural gap from the released LastKV Llama-derived implementation.

### Track B — DeepSeek-style MLA (second implementation target)
Do not inject LastKV directly at the full K/V tensor level.

Instead research a recurrent latent-state representation for:
- compressed latent K/V state
- positional K/V components
- MLA query/key/value reconstruction
- chunk-boundary state promotion
- tensor-parallel ownership of latent state

Goal: preserve DeepSeek MLA semantics while reducing long-context historical state.

## Memory boundary

Keep two memory layers strictly separate:

1. YAL Memory Engine
   - durable documents, code, logs, evidence, provenance, project history
   - persistent across processes and sessions

2. LastKV-style recurrent state
   - transient runtime context
   - current / previous / deep historical state
   - invalidated when the model session ends unless explicitly serialized

Persistent memory may retrieve text/chunks into a prompt, but persistent records must not be treated as raw KV state.

## Multi-GPU requirement

Every YAL implementation must define state ownership under tensor parallelism before performance claims are made.

The public LastKV vLLM backend currently documents one-model-per-GPU serving without tensor/pipeline parallelism. YAL should treat multi-GPU recurrent state ownership as a new engineering problem.

## Development order

1. Freeze upstream LastKV baseline.
2. Build a Qwen attention adapter on `yal-research`.
3. Validate recurrence equivalence on small models.
4. Add tensor-parallel state ownership.
5. Integrate retrieval boundaries with `yal-memory`.
6. Only after Qwen is validated, start DeepSeek MLA adaptation.
7. Benchmark memory, throughput, latency, and quality against standard KV cache.

## Non-goals for this phase

- Do not claim DeepSeek compatibility before architecture-level validation.
- Do not modify `main`.
- Do not assume active-parameter count equals model-weight memory.
- Do not mix persistent YAL Memory Engine records with transient KV cache.
