#pragma once
#include <cuda_runtime.h>

namespace v4 {

constexpr int warp_width = 32;

struct ModelRank {
    int count;
    double error;
    int index;
};

__device__ inline bool better(ModelRank a, ModelRank b) {
    if (a.count != b.count)
        return a.count > b.count;
    if (a.error != b.error)
        return a.error < b.error;
    return a.index < b.index;
}

__device__ inline ModelRank best_in_warp(ModelRank best) {
    constexpr unsigned all_lanes = 0xffffffffu;
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
        ModelRank other{__shfl_down_sync(all_lanes, best.count, offset),
                        __shfl_down_sync(all_lanes, best.error, offset),
                        __shfl_down_sync(all_lanes, best.index, offset)};
        if (better(other, best))
            best = other;
    }
    return best;
}

template <int BlockSize>
__device__ int best_in_block(ModelRank rank) {
    static_assert(BlockSize % warp_width == 0 && BlockSize <= warp_width * warp_width);
    constexpr int warps = BlockSize / warp_width;
    constexpr ModelRank inactive{-1, 0, -1};
    __shared__ ModelRank warp_winners[warps];
    __shared__ int block_winner;
    int warp = threadIdx.x / warp_width;
    int lane = threadIdx.x % warp_width;
    ModelRank winner = best_in_warp(rank);
    if (lane == 0)
        warp_winners[warp] = winner;
    __syncthreads();

    if (warp == 0) {
        winner = best_in_warp(lane < warps ? warp_winners[lane] : inactive);
        if (lane == 0)
            block_winner = winner.index;
    }
    __syncthreads();
    return block_winner;
}

} // namespace v4
