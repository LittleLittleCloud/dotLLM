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
#include <mma.h>
using namespace nvcuda;

// ─── cp.async helpers (sm_80+): GMEM → SMEM bypassing L1 ──────────────────
__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem)
{
    uint32_t s;
    asm volatile(
        "{  .reg .u64 u64addr;\n"
        "   cvta.to.shared.u64 u64addr, %1;\n"
        "   cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(s) : "l"(smem));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all()
{
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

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


// ─── Prefill kernel: seqQ > 1, Tensor Core accelerated ────────────────────
// Multiple query rows per block. Tiles both Q and KV dimensions.
// One 2D block per (Q-tile, head) pair.
//
// Q·K^T and score·V computed via wmma m16n16k16 (FP16 → FP32 accumulation).
// Online softmax stays on CUDA core (reductions, not GEMM).
// K tile area is aliased for score_f16 and delta_O at different phases.

#define PREFILL_TILE_Q   16   // = WMMA_M, one M-tile exactly
#define PREFILL_TILE_KV  64   // KV positions per tile
#define PREFILL_BLOCK    256  // 8 warps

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
    const int q_tile_idx = blockIdx.x;
    const int hq = blockIdx.y;
    if (hq >= num_heads) return;

    const int q_start = q_tile_idx * PREFILL_TILE_Q;
    if (q_start >= seq_q) return;
    const int q_end = min(q_start + PREFILL_TILE_Q, seq_q);
    const int num_q = q_end - q_start;

    const int group_size = num_heads / num_kv_heads;
    const int hkv = hq / group_size;
    const float scale = rsqrtf((float)head_dim);

    const int q_stride = num_heads * head_dim;
    const int kv_stride = num_kv_heads * head_dim;
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp_id = tid / warpSize;

    // ── Shared memory layout (~49.3 KB) ──
    //   q_tile[16][head_dim]    FP16   4 KB
    //   k_tile[64][head_dim]    FP16  16 KB  (aliased: score_f16)
    //   v_tile[64][head_dim]    FP16  16 KB
    //   score_f32[16][64]       FP32   4 KB
    //   out_accum[16][head_dim] FP32   8 KB   (only used for final output)
    //   running_max/sum/corr           ~192 B
    extern __shared__ char smem_raw[];
    half*  q_tile    = (half*)smem_raw;
    half*  k_tile    = q_tile + PREFILL_TILE_Q * head_dim;
    half*  v_tile    = k_tile + PREFILL_TILE_KV * head_dim;
    float* score_f32 = (float*)(v_tile + PREFILL_TILE_KV * head_dim);
    float* out_accum = score_f32 + PREFILL_TILE_Q * PREFILL_TILE_KV;
    float* running_max_s = out_accum + PREFILL_TILE_Q * head_dim;
    float* running_sum_s = running_max_s + PREFILL_TILE_Q;
    float* correction_s  = running_sum_s + PREFILL_TILE_Q;  // per-row correction for O rescale

    // Aliased pointer (k_tile area reused after K consumed)
    half*  score_f16 = k_tile;

    // ── Load Q tile (FP16) ──
    for (int qi = 0; qi < num_q; qi++)
    {
        const half* q_vec = q + (size_t)(q_start + qi) * q_stride + hq * head_dim;
        for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            q_tile[qi * head_dim + d] = q_vec[d];
    }
    // Zero-pad Q for partial tiles (wmma reads full 16 rows)
    for (int i = num_q * head_dim + tid; i < PREFILL_TILE_Q * head_dim; i += PREFILL_BLOCK)
        q_tile[i] = __float2half(0.0f);

    // Zero accumulators (out_accum used only for final output now)
    for (int i = tid; i < PREFILL_TILE_Q * head_dim; i += PREFILL_BLOCK)
        out_accum[i] = 0.0f;

    if (tid < PREFILL_TILE_Q)
    {
        running_max_s[tid] = -FLT_MAX;
        running_sum_s[tid] = 0.0f;
        correction_s[tid] = 0.0f;
    }
    __syncthreads();

    // ── Persistent O accumulator in wmma fragments (stays in registers across tiles) ──
    // Each warp handles one N-tile of the output (16 columns).
    // warp_id 0..7 → columns [0:16], [16:32], ..., [112:128]
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
    wmma::fill_fragment(o_frag, 0.0f);

    // ── Process KV in tiles ──
    for (int t_start = 0; t_start < seq_kv; t_start += PREFILL_TILE_KV)
    {
        const int t_end = min(t_start + PREFILL_TILE_KV, seq_kv);
        const int tile_kv_len = t_end - t_start;

        // ── Load K tile via cp.async (16B = 8 halfs per copy, bypasses L1) ──
        const half* k_base = k + (size_t)t_start * kv_stride + hkv * head_dim;
        {
            const int copies_per_pos = head_dim / 8;  // 16 for head_dim=128
            const int total_copies = tile_kv_len * copies_per_pos;
            for (int i = tid; i < total_copies; i += PREFILL_BLOCK)
            {
                int t  = i / copies_per_pos;
                int d  = (i % copies_per_pos) * 8;
                cp_async_cg_16(&k_tile[t * head_dim + d],
                               &k_base[(size_t)t * kv_stride + d]);
            }
        }
        cp_async_commit();
        // Zero-pad K for partial tiles (regular stores, non-overlapping)
        for (int i = tile_kv_len * head_dim + tid; i < PREFILL_TILE_KV * head_dim; i += PREFILL_BLOCK)
            k_tile[i] = __float2half(0.0f);
        cp_async_wait_all();
        __syncthreads();  // K tile ready

        // ── Start V tile load via cp.async (overlapped with Phase 1+2+3) ──
        const half* v_base = v + (size_t)t_start * kv_stride + hkv * head_dim;
        {
            const int copies_per_pos = head_dim / 8;
            const int total_copies = tile_kv_len * copies_per_pos;
            for (int i = tid; i < total_copies; i += PREFILL_BLOCK)
            {
                int t  = i / copies_per_pos;
                int d  = (i % copies_per_pos) * 8;
                cp_async_cg_16(&v_tile[t * head_dim + d],
                               &v_base[(size_t)t * kv_stride + d]);
            }
        }
        cp_async_commit();
        // Zero-pad V (regular stores to padding rows, safe alongside async)
        for (int i = tile_kv_len * head_dim + tid; i < PREFILL_TILE_KV * head_dim; i += PREFILL_BLOCK)
            v_tile[i] = __float2half(0.0f);
        // V loads overlap with Phase 1+2+3 — wait deferred to before Phase 4

        // ═══════════════════════════════════════════════════════════════
        // Phase 1: S = Q · K^T via Tensor Core (wmma m16n16k16)
        //   S[16, 64] = Q[16, 128] · K^T[128, 64]
        //   4 N-tiles (64/16), warps 0–3 each handle one N-tile
        //   8 K-iterations (128/16) per warp
        // ═══════════════════════════════════════════════════════════════
        {
            const int n_tiles_qk = PREFILL_TILE_KV / 16;  // 4
            if (warp_id < n_tiles_qk)
            {
                const int n_tile = warp_id;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
                wmma::fill_fragment(c_frag, 0.0f);

                for (int kk = 0; kk < head_dim; kk += 16)
                {
                    // A[16,16] = Q[0:16, kk:kk+16], row_major stride=head_dim
                    wmma::load_matrix_sync(a_frag, q_tile + kk, head_dim);
                    // B[16,16] = K^T[kk:kk+16, n*16:(n+1)*16]
                    //   K is [64,128] row_major; col_major load transposes it
                    wmma::load_matrix_sync(b_frag,
                        k_tile + n_tile * 16 * head_dim + kk, head_dim);
                    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                }

                // Apply scale
                for (int i = 0; i < c_frag.num_elements; i++)
                    c_frag.x[i] *= scale;

                // Store S[16,16] to score_f32 at column offset n_tile*16
                wmma::store_matrix_sync(
                    score_f32 + n_tile * 16, c_frag,
                    PREFILL_TILE_KV, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // ═══════════════════════════════════════════════════════════════
        // Phase 2: Causal mask + Online softmax (warp-parallel)
        //   8 warps × 2 queries each = 16 queries in parallel.
        //   Warp-level reductions via __shfl — eliminates ~100
        //   __syncthreads per KV tile from the serial-qi version.
        // ═══════════════════════════════════════════════════════════════
        {
            for (int qw = 0; qw < 2; qw++)
            {
                int qi = warp_id * 2 + qw;
                float* scores = score_f32 + qi * PREFILL_TILE_KV;

                if (qi >= num_q)
                {
                    // Padding row: zero weights so wmma Phase 4 produces zero delta
                    for (int t = lane; t < PREFILL_TILE_KV; t += warpSize)
                        scores[t] = -FLT_MAX;
                    continue;
                }

                int pos_q = position_offset + q_start + qi;

                // Apply causal mask + sliding window + tile padding
                for (int t = lane; t < PREFILL_TILE_KV; t += warpSize)
                {
                    if (t >= tile_kv_len)
                        scores[t] = -FLT_MAX;
                    else
                    {
                        int tkv = t_start + t;
                        if (tkv > pos_q)
                            scores[t] = -FLT_MAX;
                        else if (sliding_window > 0 && pos_q - tkv > sliding_window)
                            scores[t] = -FLT_MAX;
                    }
                }

                // ── Warp-level max reduction (32 lanes, 64 elements → 2 per lane) ──
                float tile_max = -FLT_MAX;
                for (int t = lane; t < PREFILL_TILE_KV; t += warpSize)
                    tile_max = fmaxf(tile_max, scores[t]);
                for (int off = warpSize / 2; off > 0; off >>= 1)
                    tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, off));
                tile_max = __shfl_sync(0xFFFFFFFF, tile_max, 0);  // broadcast to all lanes

                // Rescale running accumulators
                float prev_max = running_max_s[qi];
                float new_max = fmaxf(prev_max, tile_max);
                float correction = (prev_max > -FLT_MAX + 1.0f)
                                   ? expf(prev_max - new_max) : 0.0f;

                float prev_sum = running_sum_s[qi] * correction;

                // Store correction factor for O fragment rescale (Phase 4 preamble)
                if (lane == 0)
                    correction_s[qi] = correction;

                // ── Compute exp weights + warp-level sum ──
                float tile_sum = 0.0f;
                for (int t = lane; t < PREFILL_TILE_KV; t += warpSize)
                {
                    float w = (scores[t] > -FLT_MAX + 1.0f)
                              ? expf(scores[t] - new_max) : 0.0f;
                    scores[t] = w;
                    tile_sum += w;
                }
                for (int off = warpSize / 2; off > 0; off >>= 1)
                    tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, off);
                // lane 0 has the final sum

                // Update running state
                if (lane == 0)
                {
                    running_max_s[qi] = new_max;
                    running_sum_s[qi] = prev_sum + tile_sum;
                }
            }
        }
        __syncthreads();  // all warps done → safe for Phase 3

        // ═══════════════════════════════════════════════════════════════
        // Phase 3: Convert attention weights FP32 → FP16
        //   score_f16 aliases k_tile area (K no longer needed)
        // ═══════════════════════════════════════════════════════════════
        for (int i = tid; i < PREFILL_TILE_Q * PREFILL_TILE_KV; i += PREFILL_BLOCK)
            score_f16[i] = __float2half(score_f32[i]);
        cp_async_wait_all();   // V tile async copies complete (hidden behind Phase 1+2+3)
        __syncthreads();       // score_f16 AND v_tile AND correction_s ready

        // ═══════════════════════════════════════════════════════════════
        // Phase 4: O += score · V via Tensor Core (wmma m16n16k16)
        //   O[16, 128] += W[16, 64] · V[64, 128]
        //   8 N-tiles (128/16), all 8 warps active
        //   4 K-iterations (64/16) per warp
        //   o_frag is PERSISTENT across KV tiles (stays in registers)
        // ═══════════════════════════════════════════════════════════════
        {
            // Rescale persistent O fragment by per-row correction factors.
            // wmma accumulator m16n16k16 float layout on sm_80:
            //   Each thread holds 8 elements.
            //   Elements [0,1]: row = lane / 4
            //   Elements [2,3]: row = lane / 4
            //   Elements [4,5]: row = lane / 4 + 8
            //   Elements [6,7]: row = lane / 4 + 8
            {
                int row_lo = lane / 4;        // rows 0-7
                int row_hi = row_lo + 8;      // rows 8-15
                float c_lo = correction_s[row_lo];
                float c_hi = correction_s[row_hi];
                o_frag.x[0] *= c_lo;
                o_frag.x[1] *= c_lo;
                o_frag.x[2] *= c_lo;
                o_frag.x[3] *= c_lo;
                o_frag.x[4] *= c_hi;
                o_frag.x[5] *= c_hi;
                o_frag.x[6] *= c_hi;
                o_frag.x[7] *= c_hi;
            }

            const int n_tile = warp_id;  // 0..7, each handles 16 output columns
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> w_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;

            for (int kk = 0; kk < PREFILL_TILE_KV; kk += 16)
            {
                wmma::load_matrix_sync(w_frag, score_f16 + kk, PREFILL_TILE_KV);
                wmma::load_matrix_sync(v_frag,
                    v_tile + kk * head_dim + n_tile * 16, head_dim);
                wmma::mma_sync(o_frag, w_frag, v_frag, o_frag);
            }
        }
        __syncthreads();  // all warps done reading score_f16/v_tile
    }

    // ── Final: store persistent o_frag to out_accum, normalize, write output ──
    {
        const int n_tile = warp_id;
        wmma::store_matrix_sync(
            out_accum + n_tile * 16, o_frag,
            head_dim, wmma::mem_row_major);
    }
    __syncthreads();

    for (int qi = 0; qi < num_q; qi++)
    {
        float sum_inv = (running_sum_s[qi] > 1e-10f) ? (1.0f / running_sum_s[qi]) : 0.0f;
        float* out_row = out_accum + qi * head_dim;
        half* out_vec = output + (size_t)(q_start + qi) * q_stride + hq * head_dim;
        for (int d = tid; d < head_dim; d += PREFILL_BLOCK)
            out_vec[d] = __float2half(out_row[d] * sum_inv);
    }
}
