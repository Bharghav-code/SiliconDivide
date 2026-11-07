#pragma once

#include <cuda_runtime.h>

template<typename T>
__device__ T __forceinline__ intra_warp_gx(T fx) {
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        fx += __shfl_down_sync(0xffffffff, fx, i);
    }
    return fx;
}

template<typename T>
__device__ T sum_gx_across_warps(T fx) {
    __shared__ T gx_across_warps[32];

    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int WarpID = tx >> 5;

    T gx_warp = intra_warp_gx(fx);

    if (lane == 0) {
        gx_across_warps[WarpID] = gx_warp;
    }
    __syncthreads();

    const int numWarps = (blockDim.x + 31) / 32;
    T gx = 0;

    if (WarpID == 0) {
        gx = (lane < numWarps) ? gx_across_warps[lane] : T(0);
        gx = intra_warp_gx(gx);
    }

    return gx;
}

