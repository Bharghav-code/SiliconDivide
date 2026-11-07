#include <cuda_runtime.h>
#include <cmath>

#include "../reductions/max_reduction.cuh"
#include "../reductions/sum_reduction.cuh"

#define MAX_ELEMENTS_PER_THREADS 16

template<typename T>
__global__ void register_softmax(
    const T* input,
    T* output,
    const int columns
) {
    const int tx = threadIdx.x;
    const int row = blockIdx.x;

    const T* row_input = input + row * columns;
    T* row_output = output + row * columns;

    T thread_values[MAX_ELEMENTS_PER_THREADS];
    T local_max = -INFINITY;
    T local_gx = 0;

    __shared__ T GX;
    __shared__ T MAX;

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int input_id = tx + i * blockDim.x;

        if (input_id < columns) {
            thread_values[i] = row_input[input_id];
            local_max = (local_max > thread_values[i])
                        ? local_max : thread_values[i];
        }
    }

    T max = find_inter_warp_max(local_max);

    if (tx == 0) {
        MAX = max;
    }
    __syncthreads();

    #pragma unroll
    for (int regid = 0; regid < 16; regid++) {
        int input_id = regid * blockDim.x + tx;

        if (input_id < columns) {
            thread_values[regid] = expf(thread_values[regid] - MAX);
            local_gx += thread_values[regid];
        }
    }

    T gx = sum_gx_across_warps(local_gx);

    if (tx == 0) {
        GX = gx;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int output_id = tx + i * blockDim.x;

        if (output_id < columns) {
            row_output[output_id] = thread_values[i] / GX;
        }
    }
}

