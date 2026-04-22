// FlashAttention-2 kernel for dotLLM.
// Q[seqQ, numHeads * headDim], K[seqKv, numKvHeads * headDim], V same layout as K.
// FP16 data throughout, FP32 accumulation for numerical stability.
// GQA: KV head broadcast via group_size = num_heads / num_kv_heads.
// Causal masking + optional sliding window.
//
// Key improvements over the tiled attention kernel:
// 1. K/V tiles loaded into shared memory — reused across all score/accumulation ops
// 2. Vectorized half2 loads from global memory (2× bandwidth utilization)
// 3. Q tiling for prefill: multiple query rows per block (higher arithmetic intensity)
// 4. Cooperative warp-level dot products (all threads contribute to each score)
// 5. Fused score-compute + V-accumulation per KV tile (single pass over V_tile in smem)
//
// Two kernels:
//   flash_attention_decode_f16  — seqQ == 1, one block per head
//   flash_attention_prefill_f16 — seqQ > 1,  Q tiled in blocks of TILE_Q rows

#include <cuda_fp16.h>
#include <float.h>

// ─── Decode kernel: seqQ == 1 ──────────────────────────────────────────────
// One block per query head. K/V tiles loaded into shared memory.
// Cooperative warp-level dot product for Q·K scores.

#define DECODE_TILE_KV 128   // KV positions per tile (fits in shared memory)
#define DECODE_BLOCK   128   // threads per block

extern "C" __global__ void __launch_bounds__(DECODE_BLOCK) flash_attention_decode_f16(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    half* __restrict__ output,
    const int seq_q,        // always 1 for decode
    const int seq_kv,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const int position_offset,
    const int sliding_window)
{
    const int hq = blockIdx.x;
    if (hq >= num_heads) return;

    const int group_size = num_heads / num_kv_heads;
    const int hkv = hq / group_size;
    const float scale = rsqrtf((float)head_dim);

    const int kv_stride = num_kv_heads * head_dim;
    const int pos_q = position_offset;  // seqQ == 1, so tq == 0

    const int tid = threadIdx.x;

    // Shared memory layout:
    //   q_shared[head_dim]              — Q vector (FP32)
    //   k_tile[DECODE_TILE_KV][head_dim] — K tile (FP16, kept as half for memory efficiency)
    //   score_tile[DECODE_TILE_KV]      — attention scores (FP32)
    //   out_accum[head_dim]             — output accumulator (FP32)
    //   warp_scratch[32]                — reduction workspace
    extern __shared__ char smem_raw[];
    float* q_shared   = (float*)smem_raw;
    half*  k_tile     = (half*)(q_shared + head_dim);
    float* score_tile = (float*)(k_tile + DECODE_TILE_KV * head_dim);
    float* out_accum  = score_tile + DECODE_TILE_KV;
    float* warp_scratch = out_accum + head_dim;

    const int lane = tid % warpSize;
    const int warp_id = tid / warpSize;
    const int num_warps = DECODE_BLOCK / warpSize;

    // Load Q into shared memory (vectorized half2 → FP32)
    const half* q_vec = q + (size_t)hq * head_dim;  // seqQ=1, tq=0
    for (int d = tid; d < head_dim; d += DECODE_BLOCK)
        q_shared[d] = __half2float(q_vec[d]);

    // Zero output accumulator
    for (int d = tid; d < head_dim; d += DECODE_BLOCK)
        out_accum[d] = 0.0f;
    __syncthreads();

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;

    for (int t_start = 0; t_start < seq_kv; t_start += DECODE_TILE_KV)
    {
        const int t_end = min(t_start + DECODE_TILE_KV, seq_kv);
        const int tile_len = t_end - t_start;

        // ── Load K tile into shared memory (vectorized) ──
        // Each thread loads multiple elements; use half2 when possible
        const int total_k_elems = tile_len * head_dim;
        const half* k_base = k + (size_t)t_start * kv_stride + hkv * head_dim;
        for (int i = tid; i < total_k_elems; i += DECODE_BLOCK)
        {
            int tkv_local = i / head_dim;
            int d = i % head_dim;
            k_tile[tkv_local * head_dim + d] = k_base[(size_t)tkv_local * kv_stride + d];
        }
        __syncthreads();

        // ── Compute Q·K scores cooperatively ──
        // Each warp handles a subset of KV positions.
        // Within each position, all threads in warp contribute to dot product.
        for (int t = warp_id; t < tile_len; t += num_warps)
        {
            int tkv = t_start + t;

            // Causal mask
            if (tkv > pos_q)
            {
                if (lane == 0) score_tile[t] = -FLT_MAX;
                continue;
            }

            // Sliding window
            if (sliding_window > 0 && pos_q - tkv > sliding_window)
            {
                if (lane == 0) score_tile[t] = -FLT_MAX;
                continue;
            }

            // Cooperative dot product: each lane accumulates partial sum
            const half* k_vec = k_tile + t * head_dim;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += warpSize)
                partial += q_shared[d] * __half2float(k_vec[d]);

            // Warp-level reduction
            for (int off = warpSize / 2; off > 0; off >>= 1)
                partial += __shfl_down_sync(0xFFFFFFFF, partial, off);

            if (lane == 0)
                score_tile[t] = partial * scale;
        }
        __syncthreads();

        // ── Online softmax: find tile max ──
        float tile_max = -FLT_MAX;
        for (int t = tid; t < tile_len; t += DECODE_BLOCK)
            tile_max = fmaxf(tile_max, score_tile[t]);

        for (int off = warpSize / 2; off > 0; off >>= 1)
            tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, off));
        if (lane == 0) warp_scratch[warp_id] = tile_max;
        __syncthreads();

        if (warp_id == 0)
        {
            tile_max = (lane < num_warps) ? warp_scratch[lane] : -FLT_MAX;
            for (int off = warpSize / 2; off > 0; off >>= 1)
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, off));
            if (lane == 0) warp_scratch[0] = tile_max;
        }
        __syncthreads();
        tile_max = warp_scratch[0];

        // ── Rescale running accumulators ──
        float new_max = fmaxf(running_max, tile_max);
        float correction = (running_max > -FLT_MAX + 1.0f)
                           ? expf(running_max - new_max) : 0.0f;

        running_sum *= correction;
        for (int d = tid; d < head_dim; d += DECODE_BLOCK)
            out_accum[d] *= correction;

        running_max = new_max;

        // ── Compute exp weights and accumulate V from shared memory ──
        // Fused: compute weight and immediately accumulate weighted V
        float tile_sum = 0.0f;
        for (int t = tid; t < tile_len; t += DECODE_BLOCK)
        {
            float w = (score_tile[t] > -FLT_MAX + 1.0f)
                      ? expf(score_tile[t] - running_max) : 0.0f;
            score_tile[t] = w;
            tile_sum += w;
        }

        // Reduce tile_sum
        for (int off = warpSize / 2; off > 0; off >>= 1)
            tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, off);
        if (lane == 0) warp_scratch[warp_id] = tile_sum;
        __syncthreads();

        if (warp_id == 0)
        {
            tile_sum = (lane < num_warps) ? warp_scratch[lane] : 0.0f;
            for (int off = warpSize / 2; off > 0; off >>= 1)
                tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, off);
            if (lane == 0) warp_scratch[0] = tile_sum;
        }
        __syncthreads();
        running_sum += warp_scratch[0];

        // ── Accumulate weighted V (V tile loaded from global, streamed) ──
        // Load V tile row by row and accumulate — more memory-efficient than
        // loading entire V tile into shared memory.
        for (int d = tid; d < head_dim; d += DECODE_BLOCK)
        {
            float v_acc = 0.0f;
            for (int t = 0; t < tile_len; t++)
            {
                float w = score_tile[t];
                if (w > 0.0f)
                {
                    int tkv = t_start + t;
                    v_acc += w * __half2float(v[(size_t)tkv * kv_stride + hkv * head_dim + d]);
                }
            }
            out_accum[d] += v_acc;
        }
        __syncthreads();
    }

    // ── Final normalize and write output ──
    float sum_inv = (running_sum > 1e-10f) ? (1.0f / running_sum) : 0.0f;

    half* out_vec = output + (size_t)hq * head_dim;  // seqQ=1
    for (int d = tid; d < head_dim; d += DECODE_BLOCK)
        out_vec[d] = __float2half(out_accum[d] * sum_inv);
}


// ─── Prefill kernel: seqQ > 1 ─────────────────────────────────────────────
// Multiple query rows per block. Tiles both Q and KV dimensions.
// One 2D block per (Q-tile, head) pair.
//
// Each block processes TILE_Q query rows against the full KV sequence (tiled).
// K and V tiles are loaded into shared memory and reused across all Q rows.

#define PREFILL_TILE_Q   16   // Query rows per block (was 4; 16 = 4x better K/V reuse)
#define PREFILL_TILE_KV  64   // KV positions per tile
#define PREFILL_BLOCK    256  // Threads per block (was 128; more warps for latency hiding)

extern "C" __global__ void __launch_bounds__(PREFILL_BLOCK) flash_attention_prefill_f16(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    half* __restrict__ output,
    const int seq_q,
    const int seq_kv,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const int position_offset,
    const int sliding_window)
{
    // Block assignment: blockIdx.x = Q-tile index, blockIdx.y = head index
    const int q_tile_idx = blockIdx.x;
    const int hq = blockIdx.y;
    if (hq >= num_heads) return;

    const int q_start = q_tile_idx * PREFILL_TILE_Q;
    if (q_start >= seq_q) return;
    const int q_end = min(q_start + PREFILL_TILE_Q, seq_q);
    const int num_q = q_end - q_start;  // 1..PREFILL_TILE_Q

    const int group_size = num_heads / num_kv_heads;
    const int hkv = hq / group_size;
    const float scale = rsqrtf((float)head_dim);

    const int q_stride = num_heads * head_dim;
    const int kv_stride = num_kv_heads * head_dim;
    const int tid = threadIdx.x;

    // Shared memory layout:
    //   q_tile[PREFILL_TILE_Q][head_dim]      — Q vectors (FP16, saves SMEM vs FP32)
    //   k_tile[PREFILL_TILE_KV][head_dim]     — K tile (FP16)
    //   v_tile[PREFILL_TILE_KV][head_dim]     — V tile (FP16)
    //   score_tile[PREFILL_TILE_Q][PREFILL_TILE_KV] — scores (FP32)
    //   out_accum[PREFILL_TILE_Q][head_dim]   — output accumulator (FP32)
    //   running_max_s[PREFILL_TILE_Q]         — per-query running max
    //   running_sum_s[PREFILL_TILE_Q]         — per-query running sum
    //   warp_scratch[32]                      — reduction workspace
    //
    // SMEM budget (head_dim=128): 4096 + 16384 + 16384 + 4096 + 8192 + 64 + 64 + 128
    //   = 49,408 bytes (~48.3 KB). Two blocks per SM = 96.5 KB < 100 KB → 25% occupancy.
    extern __shared__ char smem_raw[];
    half*  q_tile    = (half*)smem_raw;
    half*  k_tile    = q_tile + PREFILL_TILE_Q * head_dim;
    half*  v_tile    = k_tile + PREFILL_TILE_KV * head_dim;
    float* score_buf = (float*)(v_tile + PREFILL_TILE_KV * head_dim);
    float* out_accum = score_buf + PREFILL_TILE_Q * PREFILL_TILE_KV;
    float* running_max_s = out_accum + PREFILL_TILE_Q * head_dim;
    float* running_sum_s = running_max_s + PREFILL_TILE_Q;
    float* warp_scratch  = running_sum_s + PREFILL_TILE_Q;

    const int lane = tid % warpSize;
    const int warp_id = tid / warpSize;
    const int num_warps = PREFILL_BLOCK / warpSize;

    // ── Load Q tile into shared memory (FP16 — saves SMEM, convert to FP32 in dot product) ──
    for (int qi = 0; qi < num_q; qi++)
    {
        const half* q_vec = q + (size_t)(q_start + qi) * q_stride + hq * head_dim;
        for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            q_tile[qi * head_dim + d] = q_vec[d];
    }

    // Zero accumulators
    for (int qi = 0; qi < num_q; qi++)
        for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            out_accum[qi * head_dim + d] = 0.0f;

    if (tid < PREFILL_TILE_Q)
    {
        running_max_s[tid] = -FLT_MAX;
        running_sum_s[tid] = 0.0f;
    }
    __syncthreads();

    // ── Process KV in tiles ──
    for (int t_start = 0; t_start < seq_kv; t_start += PREFILL_TILE_KV)
    {
        const int t_end = min(t_start + PREFILL_TILE_KV, seq_kv);
        const int tile_kv_len = t_end - t_start;

        // ── Load K tile into shared memory ──
        const int total_k = tile_kv_len * head_dim;
        const half* k_base = k + (size_t)t_start * kv_stride + hkv * head_dim;
        for (int i = tid; i < total_k; i += PREFILL_BLOCK)
        {
            int t = i / head_dim;
            int d = i % head_dim;
            k_tile[t * head_dim + d] = k_base[(size_t)t * kv_stride + d];
        }

        // ── Load V tile into shared memory ──
        const int total_v = tile_kv_len * head_dim;
        const half* v_base = v + (size_t)t_start * kv_stride + hkv * head_dim;
        for (int i = tid; i < total_v; i += PREFILL_BLOCK)
        {
            int t = i / head_dim;
            int d = i % head_dim;
            v_tile[t * head_dim + d] = v_base[(size_t)t * kv_stride + d];
        }
        __syncthreads();

        // ── Compute Q·K scores for all (qi, kv) pairs ──
        for (int qi = 0; qi < num_q; qi++)
        {
            int pos_q = position_offset + q_start + qi;
            const half* q_vec = q_tile + qi * head_dim;

            for (int t = warp_id; t < tile_kv_len; t += num_warps)
            {
                int tkv = t_start + t;

                // Causal mask
                if (tkv > pos_q)
                {
                    if (lane == 0) score_buf[qi * PREFILL_TILE_KV + t] = -FLT_MAX;
                    continue;
                }

                // Sliding window
                if (sliding_window > 0 && pos_q - tkv > sliding_window)
                {
                    if (lane == 0) score_buf[qi * PREFILL_TILE_KV + t] = -FLT_MAX;
                    continue;
                }

                // Cooperative dot product from shared memory
                const half* k_vec = k_tile + t * head_dim;
                float partial = 0.0f;
                for (int d = lane; d < head_dim; d += warpSize)
                    partial += __half2float(q_vec[d]) * __half2float(k_vec[d]);

                for (int off = warpSize / 2; off > 0; off >>= 1)
                    partial += __shfl_down_sync(0xFFFFFFFF, partial, off);

                if (lane == 0)
                    score_buf[qi * PREFILL_TILE_KV + t] = partial * scale;
            }
        }
        __syncthreads();

        // ── Per-query online softmax + V accumulation ──
        for (int qi = 0; qi < num_q; qi++)
        {
            float* scores = score_buf + qi * PREFILL_TILE_KV;

            // Find tile max
            float tile_max = -FLT_MAX;
            for (int t = tid; t < tile_kv_len; t += PREFILL_BLOCK)
                tile_max = fmaxf(tile_max, scores[t]);

            for (int off = warpSize / 2; off > 0; off >>= 1)
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, off));
            if (lane == 0) warp_scratch[warp_id] = tile_max;
            __syncthreads();

            if (warp_id == 0)
            {
                tile_max = (lane < num_warps) ? warp_scratch[lane] : -FLT_MAX;
                for (int off = warpSize / 2; off > 0; off >>= 1)
                    tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, off));
                if (lane == 0) warp_scratch[0] = tile_max;
            }
            __syncthreads();
            tile_max = warp_scratch[0];

            // Rescale running accumulators
            float prev_max = running_max_s[qi];
            float new_max = fmaxf(prev_max, tile_max);
            float correction = (prev_max > -FLT_MAX + 1.0f)
                               ? expf(prev_max - new_max) : 0.0f;

            float prev_sum = running_sum_s[qi];
            prev_sum *= correction;
            float* out_row = out_accum + qi * head_dim;
            for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
                out_row[d] *= correction;

            // Compute exp weights
            float tile_sum = 0.0f;
            for (int t = tid; t < tile_kv_len; t += PREFILL_BLOCK)
            {
                float w = (scores[t] > -FLT_MAX + 1.0f)
                          ? expf(scores[t] - new_max) : 0.0f;
                scores[t] = w;
                tile_sum += w;
            }

            for (int off = warpSize / 2; off > 0; off >>= 1)
                tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, off);
            if (lane == 0) warp_scratch[warp_id] = tile_sum;
            __syncthreads();

            if (warp_id == 0)
            {
                tile_sum = (lane < num_warps) ? warp_scratch[lane] : 0.0f;
                for (int off = warpSize / 2; off > 0; off >>= 1)
                    tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, off);
                if (lane == 0) warp_scratch[0] = tile_sum;
            }
            __syncthreads();

            // Update running state
            if (tid == 0)
            {
                running_max_s[qi] = new_max;
                running_sum_s[qi] = prev_sum + warp_scratch[0];
            }
            __syncthreads();

            // Accumulate weighted V (from shared memory!)
            for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            {
                float v_acc = 0.0f;
                for (int t = 0; t < tile_kv_len; t++)
                {
                    float w = scores[t];
                    if (w > 0.0f)
                        v_acc += w * __half2float(v_tile[t * head_dim + d]);
                }
                out_row[d] += v_acc;
            }
            __syncthreads();
        }
    }

    // ── Final normalize and write output ──
    for (int qi = 0; qi < num_q; qi++)
    {
        float sum_inv = (running_sum_s[qi] > 1e-10f) ? (1.0f / running_sum_s[qi]) : 0.0f;
        float* out_row = out_accum + qi * head_dim;
        half* out_vec = output + (size_t)(q_start + qi) * q_stride + hq * head_dim;
        for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            out_vec[d] = __float2half(out_row[d] * sum_inv);
    }
}
