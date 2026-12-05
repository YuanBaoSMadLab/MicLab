// CUDA Graph / IO-binding prototype for the Vocos graph.
#include <onnxruntime_cxx_api.h>
#include <windows.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "ort_util.h"

namespace {
using PFN_cudaMemcpy = int (*)(void*, const void*, size_t, int);
using PFN_cudaSetDevice = int (*)(int);

struct Cudart {
    HMODULE lib = nullptr;
    PFN_cudaMemcpy memcpy = nullptr;
    PFN_cudaSetDevice set_device = nullptr;
    explicit Cudart() {
        lib = LoadLibraryA("cudart64_13.dll");
        if (!lib) lib = LoadLibraryA("cudart64_12.dll");
        if (!lib) return;
        memcpy = (PFN_cudaMemcpy)GetProcAddress(lib, "cudaMemcpy");
        set_device = (PFN_cudaSetDevice)GetProcAddress(lib, "cudaSetDevice");
        if (set_device) set_device(0);
    }
    ~Cudart() {
        if (lib) FreeLibrary(lib);
    }
};

struct Bench {
    Ort::Session* sess;
    Ort::MemoryInfo* mem;
    Cudart* cudart;
    const int frames = 14;
    const int samples = 2080;
    const size_t in_count = 80 * 14;
    Ort::Allocator alloc;
    Ort::Value in{nullptr};
    Ort::Value out{nullptr};
    Ort::IoBinding* bind = nullptr;
    std::vector<float> host_in;
    std::vector<float> host_out;

    Bench(Ort::Session* s, Ort::MemoryInfo* m, Cudart* c)
        : sess(s), mem(m), cudart(c), alloc(*s, *m) {
        host_in.assign(in_count, 0.1f);
        host_out.assign(samples, 0.f);
        std::vector<int64_t> ishape{1, 80, frames};
        std::cout << "  alloc input tensor\n";
        in = Ort::Value::CreateTensor<float>(alloc, ishape.data(), 3);
        std::cout << "  alloc output tensor\n";
        std::vector<int64_t> oshape{1, samples};
        out = Ort::Value::CreateTensor<float>(alloc, oshape.data(), 2);
        bind = new Ort::IoBinding(*s);
        std::cout << "  bind input\n";
        bind->BindInput("mel", in);
        std::cout << "  bind output\n";
        bind->BindOutput("wav", out);
        std::cout << "  bound\n";
    }
    ~Bench() { delete bind; }
    void run() {
        float* in_ptr = in.GetTensorMutableData<float>();
        float* out_ptr = out.GetTensorMutableData<float>();
        cudart->memcpy(in_ptr, host_in.data(), in_count * sizeof(float), 1);
        sess->Run(Ort::RunOptions{nullptr}, *bind);
        bind->SynchronizeOutputs();
        cudart->memcpy(host_out.data(), out_ptr, samples * sizeof(float), 2);
    }
};

double test(bool graph, Cudart& cudart) {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::CUDAProviderOptions cuda;
    cuda.Update({{"device_id", "0"}, {"enable_cuda_graph", graph ? "1" : "0"}});
    so.AppendExecutionProvider_CUDA_V2(*cuda);
    Ort::Session sess(mvc::Env(), L"models/120ms/vocos.onnx", so);
    Ort::MemoryInfo mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
    Bench b(&sess, &mem, &cudart);
    for (int i = 0; i < 5; ++i) b.run();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) b.run();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;
    std::cout << (graph ? "cuda_graph" : "io_binding") << " avg=" << ms << "ms\n";
    return ms;
}
}  // namespace

int main() {
    Cudart cudart;
    if (!cudart.lib) {
        std::cerr << "cudart not found\n";
        return 1;
    }
    try {
        std::cout << "starting io_binding test\n";
        test(false, cudart);
        std::cout << "starting cuda_graph test\n";
        test(true, cudart);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
