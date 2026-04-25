# Search Map (Exercise 1.6)

This file records the librarian-style search artifacts used to scope the literature for the A01 research contract. The same content appears as Appendix B of `research_contract_v1.pdf`; this Markdown copy exists for repo-level navigation.

## Keywords and Subject Terms

**Primary keywords:** efficient transformers, IO-aware attention, FlashAttention, dense self-attention, KV cache, KV-cache compression, KV-cache management, paged attention, long-context inference, GPU memory bandwidth, HBM, on-chip SRAM, tiling, kernel fusion.

**Adjacent keywords:** sparse attention, linear attention, low-rank attention, Multi-Query Attention (MQA), Grouped-Query Attention (GQA), KV quantization, attention sinks, streaming LLM, long-document Transformer, Long Range Arena (LRA), benchmarking efficient Transformers.

**Subject terms (ACM/IEEE-style):**
- Computing methodologies → Machine learning → Neural networks
- Computer systems organization → Single instruction, multiple data
- Hardware → Hardware accelerators
- Information systems → Information retrieval → Evaluation of retrieval results

## Prevalent Authors

| Author | Contribution |
|---|---|
| Tri Dao | FlashAttention v1 / v2 / v3 — exact IO-aware attention |
| Iz Beltagy, Matthew E. Peters, Arman Cohan | Longformer — sparse local + global attention |
| Manzil Zaheer et al. | BigBird — sparse attention with theoretical expressivity |
| Sinong Wang et al. | Linformer — low-rank attention approximation |
| Krzysztof Choromanski et al. | Performer — FAVOR+ kernel approximation |
| Noam Shazeer; Joshua Ainslie et al. | MQA / GQA — KV-cache reduction via head sharing |
| Woosuk Kwon et al. | PagedAttention / vLLM — OS-style KV memory management |
| Yi Tay et al. | Long Range Arena and Efficient Transformers survey |

## Papers Skimmed (13)

1. Vaswani et al. (2017) — *Attention Is All You Need* (foundational Transformer)
2. Dao et al. (2022) — *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (anchor)
3. Dao (2023) — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*
4. Shah et al. (2024) — *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*
5. Beltagy et al. (2020) — *Longformer: The Long-Document Transformer*
6. Zaheer et al. (2020) — *Big Bird: Transformers for Longer Sequences*
7. Wang et al. (2020) — *Linformer: Self-Attention with Linear Complexity*
8. Choromanski et al. (2021) — *Rethinking Attention with Performers*
9. Shazeer (2019) — *Fast Transformer Decoding: One Write-Head is All You Need* (MQA)
10. Ainslie et al. (2023) — *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*
11. Kwon et al. (2023) — *Efficient Memory Management for Large Language Model Serving with PagedAttention*
12. Hooper et al. (2024) — *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*
13. Xiao et al. (2024) — *Efficient Streaming Language Models with Attention Sinks*

## Search Strategy and Citation Chaining

- **Databases:** Google Scholar, arXiv, ACL/NeurIPS/ICML proceedings.
- **Forward chaining** from FlashAttention v1 surfaced the v2/v3 follow-ups and the PagedAttention/vLLM systems thread.
- **Backward chaining** from FlashAttention v1 produced the foundational Transformer paper and the early sparse/linear-attention literature.
- **Subject-term search** through the institutional library guide surfaced the Long Range Arena benchmarking paper, which motivated the evaluation-consistency framing in the literature review seed.

## Related Reading Notes

Per-paper deep-read notes (anchor + contrast methods) are in `are-i/knowledge/a02/notes/a_Foundational`.
