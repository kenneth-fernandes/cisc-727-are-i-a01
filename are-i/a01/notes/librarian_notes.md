# Librarian Notes — Technical Term Definitions

Notes on the technical terminology used in the A01 research contract, with field references. These definitions ground the contract's prose so terms are not used loosely.

## Core terms

**Self-attention.** The mechanism introduced by Vaswani et al. (2017) in which each token in a sequence produces a query (Q), key (K), and value (V) vector; for every token, attention scores are computed as `softmax(QKᵀ / √d_k)` and used to combine V. Per-layer cost is `O(n² · d)` in sequence length `n`.

**Dense (vs. sparse) attention.** *Dense* attention computes the full `n × n` score matrix — every token attends to every other. *Sparse* attention restricts the set of allowed token pairs (e.g., local windows, random connections, global tokens), so the score matrix becomes structurally sparse.

**Exact (vs. approximate) attention.** *Exact* attention computes the same softmax-weighted output as the original definition. *Approximate* attention substitutes a different mathematical form (low-rank projection, random feature maps, kernelization) that yields a similar but non-identical result.

**KV cache.** During autoregressive decoding, previously computed K and V tensors for past tokens are stored and reused so each new token only requires computing its own Q, K, V. KV-cache memory grows linearly with context length and dominates GPU memory at long context (Kwon et al., 2023).

**Multi-Query Attention (MQA) / Grouped-Query Attention (GQA).** Variants that reduce KV-cache footprint by sharing K and V across multiple heads (MQA: one shared K/V per layer; GQA: shared across groups of heads). MQA is from Shazeer (2019); GQA from Ainslie et al. (2023).

**PagedAttention.** A KV-cache management technique inspired by OS virtual memory paging: KV memory is allocated in fixed-size blocks rather than per-request contiguous regions, eliminating internal fragmentation and enabling efficient sharing across requests (Kwon et al., 2023). Implemented in the vLLM serving system.

## Hardware / systems terms

**HBM (High-Bandwidth Memory).** The large but slower-access GPU memory (e.g., 40 GB on an A100). Reads and writes to HBM are expensive in time and energy compared to on-chip operations.

**On-chip SRAM (also "shared memory" or "L1 / scratchpad").** The small but fast memory inside an SM (Streaming Multiprocessor). Tiled algorithms aim to keep working data in on-chip SRAM and minimize HBM traffic.

**IO-aware (kernel).** A kernel design that explicitly minimizes reads/writes between HBM and on-chip memory. The FlashAttention papers (Dao et al., 2022; Dao, 2023; Shah et al., 2024) reframe attention as an IO problem and use tiling + online softmax accumulation + kernel fusion to avoid materializing the full `n × n` attention matrix in HBM.

**Tiling / blocking.** Dividing a large computation into smaller blocks that fit in fast memory, processing one block at a time, and accumulating partial results.

**Memory-bound vs. compute-bound.** A workload is *memory-bound* when its performance is limited by data movement bandwidth (typical for attention at long context); *compute-bound* when limited by arithmetic throughput. The roofline model formalizes this distinction.

## Evaluation / methodology terms

**Long Range Arena (LRA).** A benchmark suite for long-context Transformer evaluation (Tay et al., 2021) that documents and partially mitigates the problem of inconsistent benchmarking across efficient-Transformer papers.

**LongBench.** A long-context evaluation suite covering tasks like document QA, summarization, code completion, and few-shot learning at sequence lengths from 1K to 32K tokens. Used as the long-context quality benchmark in this study.

**Pre-registration.** Recording hypotheses, conditions, baselines, and success thresholds *before* running the experiments, to prevent post-hoc adjustment of goals based on results.

**Pareto front.** In multi-metric evaluation, the set of configurations that are not dominated by any other (no other configuration is better on every metric simultaneously). Used here for quality-vs.-resource trade-off visualization.

## Notes on usage in the contract

- "Dense attention" in the contract refers specifically to the standard `O(n²)` softmax attention, *not* to FlashAttention. FlashAttention computes dense attention more efficiently but does not change its mathematical form.
- "Exact" is used to distinguish FlashAttention-class methods from sparse (BigBird, Longformer) and approximate (Linformer, Performer) methods.
- "KV-cache management" covers the systems-level question of *how* KV memory is allocated and accessed (PagedAttention), distinct from "KV-cache reduction" methods that change *what* is stored (MQA/GQA, KVQuant).

## References

Per-paper deep-read notes are stored in `are-i/knowledge/a02/notes/a_Foundational`. APA-formatted citations are in `are-i/references/references.bib`.
