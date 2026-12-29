# YAL LastKV Research Baseline

This branch is the YAL research workspace forked from upstream LastKV.

## Upstream baseline
- Upstream: https://github.com/Zefan-Cai/LastKV
- Baseline commit: cbc0bf67448540050bbf48fada0d87b25bc0ad9c
- Baseline date: 2026-11-06
- License: MIT

## Safety rule
- Do not modify `main` for research work.
- Treat `main` as the upstream-derived baseline.
- Keep YAL experiments isolated in dedicated branches.

## Research tracks
- `yal-research`: source audit, benchmarks, and algorithm experiments.
- `yal-memory`: YAL Memory Engine integration experiments.
- `yal-vllm`: vLLM serving and multi-GPU experiments.

## Initial audit questions
1. Where exactly does LastKV alter attention/KV-cache construction and lifecycle?
2. How are layer sharing and chunk transitions represented in code?
3. What is actually supported for tensor parallel / multi-GPU serving?
4. Which parts are research-only versus production-serving code?
5. What changes are required for DeepSeek/Qwen/MoE architectures?
6. Where should YAL Memory Engine integrate without coupling persistent memory to transient KV state?

No production environment, production database, or destructive operation is part of this workspace.
