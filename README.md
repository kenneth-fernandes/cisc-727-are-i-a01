# CISC-727 ARE-I — Sprint 1 (A01)

**Author:** Kenneth Peter Fernandes  
**Course:** CISC-727 Research Explorations Computer Science I  
**Institution:** Harrisburg University of Science and Technology

## Research Query v1

I want to study how to make Transformer-based LLMs cheaper to run for long contexts by reducing GPU compute time, memory, and energy per generated token. My focus is dense attention, which is powerful but becomes expensive as context grows. I will keep exact dense attention but make it run more efficiently using IO-aware kernels (FlashAttention) combined with KV-cache compression and management.

## Claim Type and Baseline

- **Claim type:** performance, cost/energy-efficiency, scalability.
- **Primary baseline:** vLLM / PagedAttention with dense MHA and FP16/BF16 KV cache.
- **Secondary baseline:** FlashAttention-only (no KV compression) to isolate kernel gains.

## Metrics and Constraints

- **Metrics:** energy per token (≥20% lower), peak GPU memory (≥30% lower), throughput (≥25% higher), LongBench score (≤1% drop).
- **Constraints:** single GPU, Llama-2-7B / Mistral-7B class, public benchmarks (LongBench), Linux + PyTorch + CUDA.

## Sprint 2 Deliverables

- Literature map across sparse, linear, and IO-aware + KV-cache method families.
- Gap matrix mapping prior work coverage to dimensions (kernel IO, KV footprint, evaluation consistency).

## Deliverable

`are-i/a01/research_contract_v1.pdf`
