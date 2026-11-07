#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>

#include "../../src/gpu/cuda/softmax/register_tiled.cu"

int main() {
    const int rows = 256;
    const int columns = 7000;
    const int size = rows * columns;

    std::vector<float> input(size);
    std::vector<float> output(size);

    for (int i = 0; i < size; i++) {
        input[i] = static_cast<float>(i);
    }

    float* input_dev = nullptr;
    float* out_dev = nullptr;

    cudaMalloc((void**)&input_dev, sizeof(float) * size);
    cudaMalloc((void**)&out_dev, sizeof(float) * size);

    cudaMemcpy(
        input_dev,
        input.data(),
        sizeof(float) * size,
        cudaMemcpyHostToDevice
    );

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaEventRecord(start);

    register_softmax<<<rows, 512>>>(
        input_dev, out_dev, columns
    );

    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float millisecond = 0;
    cudaEventElapsedTime(&millisecond, start, end);

    cudaMemcpy(
        output.data(),
        out_dev,
        sizeof(float) * size,
        cudaMemcpyDeviceToHost
    );

    std::ofstream input_file("input.bin", std::ios::binary);
    input_file.write(
        reinterpret_cast<const char*>(input.data()),
        size * sizeof(float)
    );
    input_file.close();

    std::ofstream output_file("cuda_output.bin", std::ios::binary);
    output_file.write(
        reinterpret_cast<const char*>(output.data()),
        size * sizeof(float)
    );
    output_file.close();

    std::cout << "Rows: " << rows << "\n";
    std::cout << "Columns: " << columns << "\n";
    std::cout << "Kernel Time: " << millisecond << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    cudaFree(input_dev);
    cudaFree(out_dev);

    return 0;
}
