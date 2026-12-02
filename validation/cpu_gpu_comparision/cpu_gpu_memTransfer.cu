// cpu_gpu_memTransfer.cu
// Date: 2026-12-02
//
// GPU side of the CPU vs GPU softmax comparison. For ONE input file from
// validation/test_CPU_GPU it measures:
//
//   h2d    : cudaMemcpy host -> device (into a cudaMalloc buffer)
//   d2h    : cudaMemcpy device -> host
//   kernel : register_softmax only (data already on the GPU)
//   e2e    : H2D + kernel + D2H, i.e. the full "do softmax on the GPU" cost
//
// Every measurement is taken with cudaEvents, after `warmup` untimed runs,
// `iters` times. The raw samples (milliseconds) are printed as one JSON line
// so run_cpu_gpu_comparison.py can compute medians / throughput.
//
// The kernel output from the first (untimed) run is written to <output.bin>
// for the accuracy check against torch.softmax.
//
// Build (from the repo root, inside WSL):
//   mkdir -p build/gpu
//   nvcc -O3 -std=c++17 -o build/gpu/cpu_gpu_memTransfer \
//        validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu
//
// Run (normally called by run_cpu_gpu_comparison.py):
//   build/gpu/cpu_gpu_memTransfer <input.bin> <output.bin> <rows> <cols>
//       <fp32|fp64> [warmup=10] [iters=50] [pageable|pinned]
//
// Output (stdout): a line starting with "RESULT_JSON " followed by JSON.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../../src/gpu/cuda/softmax/register_tiled.cu"

#define THREADS_PER_BLOCK 512

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err__ = (call);                                        \
        if (err__ != cudaSuccess) {                                        \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",              \
                         cudaGetErrorString(err__), __FILE__, __LINE__);   \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

struct Options {
    std::string input_path;
    std::string output_path;
    int rows = 0;
    int cols = 0;
    std::string precision;   // "fp32" or "fp64"
    int warmup = 10;
    int iters = 50;
    bool pinned = false;     // false = pageable host memory (std::vector)
};

static void print_samples(const char* key, const std::vector<float>& v,
                          bool trailing_comma) {
    std::printf("\"%s\":[", key);
    for (size_t i = 0; i < v.size(); ++i) {
        std::printf("%s%.7g", (i ? "," : ""), v[i]);
    }
    std::printf("]%s", trailing_comma ? "," : "");
}

template <typename T>
static int run(const Options& opt) {
    const size_t elements = static_cast<size_t>(opt.rows) * opt.cols;
    const size_t bytes = elements * sizeof(T);

    // ---------------- host buffers ----------------
    // std::vector value-initialises its memory, so every page is touched
    // before timing starts (no first-touch page faults inside the timings).
    std::vector<T> in_vec, out_vec;
    T* h_in = nullptr;
    T* h_out = nullptr;
    if (opt.pinned) {
        CUDA_CHECK(cudaMallocHost((void**)&h_in, bytes));
        CUDA_CHECK(cudaMallocHost((void**)&h_out, bytes));
        std::memset(h_out, 0, bytes);
    } else {
        in_vec.resize(elements);
        out_vec.resize(elements);
        h_in = in_vec.data();
        h_out = out_vec.data();
    }

    // ---------------- read input ----------------
    std::ifstream in_file(opt.input_path, std::ios::binary | std::ios::ate);
    if (!in_file) {
        std::fprintf(stderr, "Cannot open input file: %s\n",
                     opt.input_path.c_str());
        return 1;
    }
    const std::streamsize file_bytes = in_file.tellg();
    if (file_bytes != static_cast<std::streamsize>(bytes)) {
        std::fprintf(stderr,
                     "%s is %lld bytes, expected %zu (%d x %d %s)\n",
                     opt.input_path.c_str(), (long long)file_bytes, bytes,
                     opt.rows, opt.cols, opt.precision.c_str());
        return 1;
    }
    in_file.seekg(0);
    in_file.read(reinterpret_cast<char*>(h_in), bytes);
    in_file.close();

    // ---------------- device buffers ----------------
    T* d_in = nullptr;
    T* d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_in, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_out, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto h2d = [&]() {
        CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));
    };
    auto d2h = [&]() {
        CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    };
    auto kernel = [&]() {
        register_softmax<T><<<opt.rows, THREADS_PER_BLOCK>>>(d_in, d_out,
                                                             opt.cols);
        CUDA_CHECK(cudaGetLastError());
    };
    auto e2e = [&]() {
        h2d();
        kernel();
        d2h();
    };

    // Times one call of fn on the default stream, in milliseconds.
    auto time_ms = [&](auto&& fn) -> float {
        CUDA_CHECK(cudaEventRecord(start));
        fn();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    };

    // ---------------- correctness run (untimed) ----------------
    h2d();
    // 0xFF bytes are NaN for both float and double, so any element the
    // kernel forgets to write shows up in the accuracy check.
    CUDA_CHECK(cudaMemset(d_out, 0xFF, bytes));
    kernel();
    CUDA_CHECK(cudaDeviceSynchronize());
    d2h();

    std::ofstream out_file(opt.output_path, std::ios::binary);
    if (!out_file) {
        std::fprintf(stderr, "Cannot open output file: %s\n",
                     opt.output_path.c_str());
        return 1;
    }
    out_file.write(reinterpret_cast<const char*>(h_out), bytes);
    out_file.close();

    // ---------------- warmup ----------------
    for (int i = 0; i < opt.warmup; ++i) {
        e2e();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------------- timed runs ----------------
    std::vector<float> h2d_ms, d2h_ms, kernel_ms, e2e_ms;
    h2d_ms.reserve(opt.iters);
    d2h_ms.reserve(opt.iters);
    kernel_ms.reserve(opt.iters);
    e2e_ms.reserve(opt.iters);

    for (int i = 0; i < opt.iters; ++i) h2d_ms.push_back(time_ms(h2d));
    for (int i = 0; i < opt.iters; ++i) kernel_ms.push_back(time_ms(kernel));
    for (int i = 0; i < opt.iters; ++i) d2h_ms.push_back(time_ms(d2h));
    for (int i = 0; i < opt.iters; ++i) e2e_ms.push_back(time_ms(e2e));

    cudaDeviceProp prop;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    // ---------------- report ----------------
    std::printf("RESULT_JSON {");
    std::printf("\"precision\":\"%s\",", opt.precision.c_str());
    std::printf("\"rows\":%d,\"cols\":%d,", opt.rows, opt.cols);
    std::printf("\"elements\":%zu,\"bytes\":%zu,", elements, bytes);
    std::printf("\"host_memory\":\"%s\",", opt.pinned ? "pinned" : "pageable");
    std::printf("\"threads_per_block\":%d,", THREADS_PER_BLOCK);
    std::printf("\"device\":\"%s\",", prop.name);
    std::printf("\"warmup\":%d,\"iters\":%d,", opt.warmup, opt.iters);
    print_samples("h2d_ms", h2d_ms, true);
    print_samples("d2h_ms", d2h_ms, true);
    print_samples("kernel_ms", kernel_ms, true);
    print_samples("e2e_ms", e2e_ms, false);
    std::printf("}\n");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    if (opt.pinned) {
        CUDA_CHECK(cudaFreeHost(h_in));
        CUDA_CHECK(cudaFreeHost(h_out));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 6 || argc > 9) {
        std::fprintf(stderr,
                     "Usage: %s <input.bin> <output.bin> <rows> <cols> "
                     "<fp32|fp64> [warmup=10] [iters=50] [pageable|pinned]\n",
                     argv[0]);
        return 1;
    }

    Options opt;
    opt.input_path = argv[1];
    opt.output_path = argv[2];
    opt.rows = std::atoi(argv[3]);
    opt.cols = std::atoi(argv[4]);
    opt.precision = argv[5];
    if (argc > 6) opt.warmup = std::atoi(argv[6]);
    if (argc > 7) opt.iters = std::atoi(argv[7]);
    if (argc > 8) {
        const std::string mode = argv[8];
        if (mode == "pinned") {
            opt.pinned = true;
        } else if (mode != "pageable") {
            std::fprintf(stderr, "Host memory must be pageable or pinned\n");
            return 1;
        }
    }

    const int max_cols = THREADS_PER_BLOCK * MAX_ELEMENTS_PER_THREADS;
    if (opt.rows <= 0 || opt.cols <= 0 || opt.cols > max_cols) {
        std::fprintf(stderr, "Invalid shape %d x %d (cols must be 1..%d)\n",
                     opt.rows, opt.cols, max_cols);
        return 1;
    }
    if (opt.warmup < 0 || opt.iters <= 0) {
        std::fprintf(stderr, "warmup must be >= 0 and iters > 0\n");
        return 1;
    }

    if (opt.precision == "fp32") return run<float>(opt);
    if (opt.precision == "fp64") return run<double>(opt);

    std::fprintf(stderr, "Precision must be fp32 or fp64, got %s\n",
                 opt.precision.c_str());
    return 1;
}
