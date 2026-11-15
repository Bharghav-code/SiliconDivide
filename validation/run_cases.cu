// Runs register_softmax on one saved test input and writes the result.
//
// Build (from the repo root):
//   nvcc -O2 -o build/gpu/run_cases validation/run_cases.cu
//
// Run:
//   build/gpu/run_cases <input.bin> <output.bin> <rows> <columns>
//
// validation/validate_cases.py calls this once per case in the manifest.

#include <cuda_runtime.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "../src/gpu/cuda/softmax/register_tiled.cu"

#define THREADS_PER_BLOCK 512

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err__ = (call);                                       \
        if (err__ != cudaSuccess) {                                       \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)      \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";   \
            return 1;                                                     \
        }                                                                 \
    } while (0)

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <input.bin> <output.bin> <rows> <columns>\n";
        return 1;
    }

    const char* input_path = argv[1];
    const char* output_path = argv[2];
    const int rows = std::atoi(argv[3]);
    const int columns = std::atoi(argv[4]);

    const int max_columns = THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREADS;
    if (rows <= 0 || columns <= 0 || columns > max_columns) {
        std::cerr << "Invalid shape " << rows << " x " << columns
                  << " (columns must be 1.." << max_columns << ")\n";
        return 1;
    }

    const size_t size = static_cast<size_t>(rows) * columns;
    const size_t bytes = size * sizeof(float);

    std::vector<float> input(size);
    std::vector<float> output(size);

    std::ifstream input_file(input_path, std::ios::binary);
    if (!input_file) {
        std::cerr << "Cannot open input file: " << input_path << "\n";
        return 1;
    }
    input_file.read(reinterpret_cast<char*>(input.data()), bytes);
    if (static_cast<size_t>(input_file.gcount()) != bytes) {
        std::cerr << "Input file " << input_path << " is smaller than "
                  << rows << " x " << columns << " float32\n";
        return 1;
    }
    input_file.close();

    float* input_dev = nullptr;
    float* out_dev = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&input_dev, bytes));
    CUDA_CHECK(cudaMalloc((void**)&out_dev, bytes));
    CUDA_CHECK(cudaMemcpy(input_dev, input.data(), bytes,
                          cudaMemcpyHostToDevice));

    // Fill the output with NaN (0xFFFFFFFF) so any element the kernel does
    // not write is caught by the validator instead of passing as a stale 0.
    CUDA_CHECK(cudaMemset(out_dev, 0xFF, bytes));

    register_softmax<<<rows, THREADS_PER_BLOCK>>>(input_dev, out_dev, columns);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(output.data(), out_dev, bytes,
                          cudaMemcpyDeviceToHost));

    std::ofstream output_file(output_path, std::ios::binary);
    if (!output_file) {
        std::cerr << "Cannot open output file: " << output_path << "\n";
        return 1;
    }
    output_file.write(reinterpret_cast<const char*>(output.data()), bytes);
    output_file.close();

    cudaFree(input_dev);
    cudaFree(out_dev);

    std::cout << "Wrote " << output_path << " (" << rows << " x " << columns
              << ")\n";
    return 0;
}
