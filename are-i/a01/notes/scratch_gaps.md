1) Long sequences → quadratic attention cost (compute + memory)

AIAYN explicitly points out that for very long sequences, self-attention becomes expensive and suggests restricting attention to a neighborhood (local/restricted attention) as future work.
Why it’s a resource problem: dense attention creates an 
𝑛
×
𝑛
n×n interaction pattern—more tokens → much more compute + memory footprint.

➡️ This is exactly where sparse/local attention fits.

2) Dense attention is often memory/IO bound on GPUs (HBM ↔ on-chip SRAM traffic)

Even if FLOPs look manageable, standard attention implementations spend lots of time moving big tensors in and out of GPU memory. FlashAttention reframes attention as an IO problem and shows how tiling + fused kernels reduce HBM reads/writes while keeping exact attention.
Why it’s a resource problem: you waste GPU time waiting on memory bandwidth, not arithmetic.

3) Autoregressive decoding is sequential → inefficient inference throughput

AIAYN decoding generates tokens one-by-one (can’t fully parallelize).
Why it’s a resource problem: low GPU utilization during serving; high latency and cost per output token.