#include "ort_util.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef MVC_DML
#include <dml_provider_factory.h>
#endif

namespace mvc {

namespace {
std::wstring ToWide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize((size_t)n - 1);
    return w;
}
}  // namespace

Ort::Env& Env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "meanvc2");
    return env;
}

Ort::MemoryInfo& CpuMem() {
    static Ort::MemoryInfo mem =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return mem;
}

namespace {
void ConfigureOptions(Ort::SessionOptions& options, int threads, bool cuda) {
    options.SetIntraOpNumThreads(std::max(1, threads));
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
#ifdef MVC_DML
    if (cuda) {
        // The DirectML provider runs on any DX12-capable GPU (AMD, Intel, NVIDIA,
        // and compatible domestic adapters). DirectML chooses the default
        // high-performance adapter; CPU fallback is handled by the worker.
        int device_id = 0;
        if (const char* chosen = std::getenv("MVC_DML_DEVICE")) {
            device_id = std::atoi(chosen);
            if (device_id < 0) device_id = 0;
        }
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, device_id));
    }
#else
    if (cuda) {
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.device_id = 0;
        cuda_options.do_copy_in_default_stream = 1;
        cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        cuda_options.arena_extend_strategy = 1;
        options.AppendExecutionProvider_CUDA(cuda_options);
    }
#endif
}
}  // namespace

std::unique_ptr<Ort::Session> CreateSession(const std::string& path, int threads, bool cuda,
                                            std::string* err) {
#ifdef MVC_DML
    if (cuda) {
        try {
            Ort::SessionOptions options;
            ConfigureOptions(options, threads, true);
            return std::make_unique<Ort::Session>(Env(), ToWide(path).c_str(), options);
        } catch (const std::exception& e) {
            // Some operators are unsupported by DirectML or the adapter cannot
            // allocate the graph. Keep the app usable by falling back to CPU.
            if (std::getenv("MVC_PROFILE")) {
                std::fprintf(stderr, "[dml] session fallback for %s: %s\n", path.c_str(), e.what());
            }
        }
    }
#endif
    try {
        Ort::SessionOptions options;
        ConfigureOptions(options, threads, false);
        return std::make_unique<Ort::Session>(Env(), ToWide(path).c_str(), options);
    } catch (const std::exception& e) {
        if (err) *err = std::string("load ") + path + ": " + e.what();
        return nullptr;
    }
}

std::unique_ptr<Ort::Session> CreateSessionFromMemory(const void* data, size_t size, int threads,
                                                      bool cuda, std::string* err) {
#ifdef MVC_DML
    if (cuda) {
        try {
            Ort::SessionOptions options;
            ConfigureOptions(options, threads, true);
            return std::make_unique<Ort::Session>(Env(), data, size, options);
        } catch (const std::exception&) {
        }
    }
#endif
    try {
        Ort::SessionOptions options;
        ConfigureOptions(options, threads, false);
        return std::make_unique<Ort::Session>(Env(), data, size, options);
    } catch (const std::exception& e) {
        if (err) *err = std::string("load ONNX from memory: ") + e.what();
        return nullptr;
    }
}

Ort::Value FloatTensor(const float* data, size_t count, const std::vector<int64_t>& shape) {
    static float dummy = 0.0f;
    const float* ptr = (count == 0 || data == nullptr) ? &dummy : data;
    return Ort::Value::CreateTensor<float>(CpuMem(), const_cast<float*>(ptr), count,
                                           shape.empty() ? nullptr : shape.data(), shape.size());
}

Ort::Value FloatScalar(const float* value) {
    return Ort::Value::CreateTensor<float>(CpuMem(), const_cast<float*>(value), 1, nullptr, 0);
}

Ort::Value Int64Scalar(const int64_t* value) {
    return Ort::Value::CreateTensor<int64_t>(CpuMem(), const_cast<int64_t*>(value), 1, nullptr, 0);
}

std::vector<float> ReadFloat(const Ort::Value& value, std::vector<int64_t>* shape) {
    auto info = value.GetTensorTypeAndShapeInfo();
    if (shape) *shape = info.GetShape();
    size_t n = info.GetElementCount();
    const float* p = value.GetTensorData<float>();
    return std::vector<float>(p, p + n);
}

std::vector<Ort::Value> Run(Ort::Session& session, const std::vector<const char*>& in_names,
                            std::vector<Ort::Value>& in_values,
                            const std::vector<const char*>& out_names) {
    return session.Run(Ort::RunOptions{nullptr}, in_names.data(), in_values.data(),
                       in_values.size(), out_names.data(), out_names.size());
}

}  // namespace mvc
