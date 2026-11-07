#pragma once

#include <cuda_runtime.h>
#include <cmath>

template<typename T>
__device__ T __forceinline__ find_intra_warp_max(T value) {
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        T other = __shfl_down_sync(0xffffffff, value, i);
        value = (other > value) ? other : value;
    }
    return value;
}

template<typename T>
__device__ T find_inter_warp_max(T value) {
    __shared__ T warp_maximumn[32];

    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int warpMax_location = tx >> 5;

    const T warp_max = find_intra_warp_max(value);

    if (lane == 0) {
        warp_maximumn[warpMax_location] = warp_max;
    }
    __syncthreads();

    const int numWarps = (blockDim.x + 31) / 32;

    if (warpMax_location == 0) {
        value = (lane < numWarps) ? warp_maximumn[lane] : -INFINITY;
        value = find_intra_warp_max(value);
    }

    return value;
}

