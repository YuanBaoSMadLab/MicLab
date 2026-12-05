#include "cuda_graph.h"

#include <onnxruntime_cxx_api.h>
#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "ort_util.h"

namespace mvc {
namespace {

using PFN_cudaMemcpy = int (*)(void*, const void*, size_t, int);
using PFN_cudaSetDevice = int (*)(int);
using PFN_cudaStreamCreateWithPriority = int (*)(void**, unsigned int, int);
using PFN_cudaStreamDestroy = int (*)(void*);
using PFN_cudaDeviceGetStreamPriorityRange = int (*)(int*, int*);

struct Cudart {
    HMODULE lib = nullptr;
    PFN_cudaMemcpy memcpy = nullptr;
    PFN_cudaSetDevice set_device = nullptr;
    PFN_cudaStreamCreateWithPriority stream_create = nullptr;
    PFN_cudaStreamDestroy stream_destroy = nullptr;
    PFN_cudaDeviceGetStreamPriorityRange stream_range = nullptr;
    Cudart() {
        lib = LoadLibraryA("cudart64_13.dll");
        if (!lib) lib = LoadLibraryA("cudart64_12.dll");
        if (!lib) return;
        memcpy = (PFN_cudaMemcpy)GetProcAddress(lib, "cudaMemcpy");
        set_device = (PFN_cudaSetDevice)GetProcAddress(lib, "cudaSetDevice");
        stream_create = (PFN_cudaStreamCreateWithPriority)GetProcAddress(lib, "cudaStreamCreateWithPriority");
        stream_destroy = (PFN_cudaStreamDestroy)GetProcAddress(lib, "cudaStreamDestroy");
        stream_range = (PFN_cudaDeviceGetStreamPriorityRange)GetProcAddress(lib, "cudaDeviceGetStreamPriorityRange");
        if (set_device) set_device(0);
    }
    ~Cudart() {
        if (lib) FreeLibrary(lib);
    }
};

void* MakeLowPriorityStream(Cudart& c, int* err) {
    if (err) *err = 0;
    if (std::getenv("MVC_CUDA_NO_LOW_PRIORITY")) return nullptr;
    if (!c.stream_create || !c.stream_range) {
        if (err) *err = -1;
        return nullptr;
    }
    int least = 0, greatest = 0;
    c.stream_range(&least, &greatest);
    void* stream = nullptr;
    int rc = c.stream_create(&stream, 0, least);
    if (err) *err = rc;
    return rc == 0 ? stream : nullptr;
}

}  // namespace

struct CudaGraphVocos::Impl {
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem;
    std::unique_ptr<Ort::Allocator> alloc;
    std::unique_ptr<Ort::IoBinding> bind;
    Ort::Value in{nullptr};
    Ort::Value out{nullptr};
    Cudart cudart;
    int max_frames = 0;
    int max_samples = 0;
    size_t in_count = 0;
    std::vector<float> host_in;
    std::vector<float> host_out;
    void* stream = nullptr;

    Impl(const std::string& path, int frames_max) : mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault) {
        max_frames = frames_max;
        max_samples = 160 * (frames_max - 1);
        in_count = (size_t)80 * frames_max;
        if (!cudart.lib || !cudart.memcpy) throw std::runtime_error("cudart not available");

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::CUDAProviderOptions cuda;
        stream = MakeLowPriorityStream(cudart, nullptr);
        if (stream) cuda.UpdateWithValue("user_compute_stream", stream);
        cuda.Update({{"device_id", "0"}, {"enable_cuda_graph", "1"}});
        so.AppendExecutionProvider_CUDA_V2(*cuda);
        std::wstring wpath(path.begin(), path.end());
        session = std::make_unique<Ort::Session>(Env(), wpath.c_str(), so);
        alloc = std::make_unique<Ort::Allocator>(*session, mem);
        std::vector<int64_t> ishape{1, 80, frames_max};
        in = Ort::Value::CreateTensor<float>(*alloc, ishape.data(), 3);
        std::vector<int64_t> oshape{1, max_samples};
        out = Ort::Value::CreateTensor<float>(*alloc, oshape.data(), 2);
        bind = std::make_unique<Ort::IoBinding>(*session);
        bind->BindInput("mel", in);
        bind->BindOutput("wav", out);
        host_in.assign(in_count, 0.0f);
        host_out.assign(max_samples, 0.0f);
    }

    ~Impl() {
        session.reset();
        if (stream && cudart.stream_destroy) cudart.stream_destroy(stream);
    }

    std::vector<float> Run(const std::vector<float>& mel, int frames) {
        if (frames <= 1 || frames > max_frames) return {};
        const size_t n = (size_t)80 * frames;
        if (mel.size() < n) return {};
        std::fill(host_in.begin(), host_in.end(), 0.0f);
        std::memcpy(host_in.data(), mel.data(), n * sizeof(float));
        float* in_ptr = in.GetTensorMutableData<float>();
        float* out_ptr = out.GetTensorMutableData<float>();
        cudart.memcpy(in_ptr, host_in.data(), in_count * sizeof(float), 1);
        session->Run(Ort::RunOptions{nullptr}, *bind);
        bind->SynchronizeOutputs();
        cudart.memcpy(host_out.data(), out_ptr, (size_t)max_samples * sizeof(float), 2);
        const size_t out_len = (size_t)(160 * (frames - 1));
        return std::vector<float>(host_out.begin(), host_out.begin() + out_len);
    }
};

CudaGraphVocos::CudaGraphVocos(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphVocos::~CudaGraphVocos() = default;

std::unique_ptr<CudaGraphVocos> CudaGraphVocos::Create(const std::string& model_path,
                                                       int max_frames, int threads,
                                                       std::string* err) {
    (void)threads;
    try {
        return std::unique_ptr<CudaGraphVocos>(
            new CudaGraphVocos(std::make_unique<Impl>(model_path, max_frames)));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

std::vector<float> CudaGraphVocos::Run(const std::vector<float>& mel, int frames) {
    return impl_->Run(mel, frames);
}

}  // namespace mvc

namespace mvc {

struct CudaGraphAsr::Impl {
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem;
    std::unique_ptr<Ort::Allocator> alloc;
    std::unique_ptr<Ort::IoBinding> bind;
    Ort::Value xs{nullptr}, offset{nullptr}, required{nullptr}, att{nullptr}, cnn{nullptr};
    Ort::Value bn{nullptr}, new_att{nullptr}, new_cnn{nullptr};
    Cudart cudart;
    int window = 19;
    int cache_len = 8;
    std::vector<float> h_xs, h_att, h_cnn, h_bn, h_new_att, h_new_cnn;
    int64_t h_offset = 0, h_required = 8;
    void* stream = nullptr;

    Impl(const std::string& path, int win, int cache) : mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault) {
        window = win;
        cache_len = cache;
        if (!cudart.lib || !cudart.memcpy) throw std::runtime_error("cudart not available");
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::CUDAProviderOptions cuda;
        stream = MakeLowPriorityStream(cudart, nullptr);
        if (stream) cuda.UpdateWithValue("user_compute_stream", stream);
        cuda.Update({{"device_id", "0"}, {"enable_cuda_graph", "1"}});
        so.AppendExecutionProvider_CUDA_V2(*cuda);
        std::wstring wpath(path.begin(), path.end());
        session = std::make_unique<Ort::Session>(Env(), wpath.c_str(), so);
        alloc = std::make_unique<Ort::Allocator>(*session, mem);

        auto mk = [&](std::initializer_list<int64_t> shp, ONNXTensorElementDataType type) {
            std::vector<int64_t> v(shp);
            return Ort::Value::CreateTensor((OrtAllocator*)*alloc, v.data(), v.size(), type);
        };
        xs = mk({1, window, 80}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        offset = mk({1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        required = mk({1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        att = mk({6, 4, cache_len, 128}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        cnn = mk({6, 1, 256, 8}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        bn = mk({1, 4, 256}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        new_att = mk({6, 4, cache_len, 128}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        new_cnn = mk({6, 1, 256, 8}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

        bind = std::make_unique<Ort::IoBinding>(*session);
        bind->BindInput("xs", xs);
        bind->BindInput("offset", offset);
        bind->BindInput("required_cache_size", required);
        bind->BindInput("att_cache", att);
        bind->BindInput("cnn_cache", cnn);
        bind->BindOutput("bn", bn);
        bind->BindOutput("new_att_cache", new_att);
        bind->BindOutput("new_cnn_cache", new_cnn);

        h_xs.assign((size_t)window * 80, 0.f);
        h_att.assign((size_t)6 * 4 * cache_len * 128, 0.f);
        h_cnn.assign((size_t)6 * 1 * 256 * 8, 0.f);
        h_bn.assign(4 * 256, 0.f);
        h_new_att.assign(h_att.size(), 0.f);
        h_new_cnn.assign(h_cnn.size(), 0.f);
    }

    ~Impl() {
        session.reset();
        if (stream && cudart.stream_destroy) cudart.stream_destroy(stream);
    }

    bool Run(const float* xs_in, const std::vector<float>& att_in,
             const std::vector<float>& cnn_in, int64_t off,
             std::vector<float>* out_bn, std::vector<float>* out_att,
             std::vector<float>* out_cnn) {
        if (!xs_in || att_in.size() < h_att.size() || cnn_in.size() < h_cnn.size()) return false;
        std::memcpy(h_xs.data(), xs_in, h_xs.size() * sizeof(float));
        std::memcpy(h_att.data(), att_in.data(), h_att.size() * sizeof(float));
        std::memcpy(h_cnn.data(), cnn_in.data(), h_cnn.size() * sizeof(float));
        h_offset = off;
        h_required = cache_len;
        cudart.memcpy(xs.GetTensorMutableData<float>(), h_xs.data(), h_xs.size() * sizeof(float), 1);
        cudart.memcpy(att.GetTensorMutableData<float>(), h_att.data(), h_att.size() * sizeof(float), 1);
        cudart.memcpy(cnn.GetTensorMutableData<float>(), h_cnn.data(), h_cnn.size() * sizeof(float), 1);
        cudart.memcpy(offset.GetTensorMutableData<int64_t>(), &h_offset, sizeof(int64_t), 1);
        cudart.memcpy(required.GetTensorMutableData<int64_t>(), &h_required, sizeof(int64_t), 1);
        session->Run(Ort::RunOptions{nullptr}, *bind);
        bind->SynchronizeOutputs();
        cudart.memcpy(h_bn.data(), bn.GetTensorMutableData<float>(), h_bn.size() * sizeof(float), 2);
        cudart.memcpy(h_new_att.data(), new_att.GetTensorMutableData<float>(), h_new_att.size() * sizeof(float), 2);
        cudart.memcpy(h_new_cnn.data(), new_cnn.GetTensorMutableData<float>(), h_new_cnn.size() * sizeof(float), 2);
        *out_bn = h_bn;
        *out_att = h_new_att;
        *out_cnn = h_new_cnn;
        return true;
    }
};

CudaGraphAsr::CudaGraphAsr(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphAsr::~CudaGraphAsr() = default;

std::unique_ptr<CudaGraphAsr> CudaGraphAsr::Create(const std::string& model_path,
                                                   int threads, int window, int cache_len,
                                                   std::string* err) {
    (void)threads;
    try {
        return std::unique_ptr<CudaGraphAsr>(
            new CudaGraphAsr(std::make_unique<Impl>(model_path, window, cache_len)));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

bool CudaGraphAsr::Run(const float* xs, const std::vector<float>& att_cache,
                       const std::vector<float>& cnn_cache, int64_t offset,
                       std::vector<float>* bn, std::vector<float>* new_att,
                       std::vector<float>* new_cnn) {
    return impl_->Run(xs, att_cache, cnn_cache, offset, bn, new_att, new_cnn);
}

}  // namespace mvc

namespace mvc {

struct CudaGraphDit::Impl {
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem;
    std::unique_ptr<Ort::Allocator> alloc;
    std::unique_ptr<Ort::IoBinding> bind;
    std::vector<Ort::Value> ins;
    std::vector<Ort::Value> outs;
    Cudart cudart;
    std::vector<float> h_x, h_cond, h_spk, h_km, h_vm, h_u;
    std::vector<int64_t> h_pos0, h_pos2;
    std::array<std::vector<float>, 8> h_cache, h_new;
    int frames = 0;
    int cl[4] = {36, 36, 24, 24};
    int lk0 = 52;
    int lk2 = 40;
    void* stream = nullptr;

    Impl(const std::string& path, int fr, int c0, int c1, int c2, int c3)
        : mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault), frames(fr) {
        cl[0] = c0; cl[1] = c1; cl[2] = c2; cl[3] = c3;
        lk0 = cl[0] + frames;
        lk2 = cl[2] + frames;
        init(path, nullptr, 0);
    }
    Impl(const void* data, size_t size, int fr, int c0, int c1, int c2, int c3)
        : mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault), frames(fr) {
        cl[0] = c0; cl[1] = c1; cl[2] = c2; cl[3] = c3;
        lk0 = cl[0] + frames;
        lk2 = cl[2] + frames;
        init(std::string(), data, size);
    }

    void init(const std::string& path, const void* data, size_t size) {
        if (!cudart.lib || !cudart.memcpy) throw std::runtime_error("cudart not available");
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::CUDAProviderOptions cuda;
        stream = MakeLowPriorityStream(cudart, nullptr);
        if (stream) cuda.UpdateWithValue("user_compute_stream", stream);
        cuda.Update({{"device_id", "0"}, {"enable_cuda_graph", "1"}});
        so.AppendExecutionProvider_CUDA_V2(*cuda);
        std::wstring wpath(path.begin(), path.end());
        if (data && size) {
            session = std::make_unique<Ort::Session>(Env(), data, size, so);
        } else {
            session = std::make_unique<Ort::Session>(Env(), wpath.c_str(), so);
        }
        alloc = std::make_unique<Ort::Allocator>(*session, mem);
        auto mkf = [&](std::initializer_list<int64_t> shp) {
            std::vector<int64_t> v(shp);
            return Ort::Value::CreateTensor((OrtAllocator*)*alloc, v.data(), v.size(),
                                            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        };
        auto mki = [&](std::initializer_list<int64_t> shp) {
            std::vector<int64_t> v(shp);
            return Ort::Value::CreateTensor((OrtAllocator*)*alloc, v.data(), v.size(),
                                            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        };
        ins.push_back(mkf({1, frames, 80}));
        ins.push_back(mkf({1}));
        ins.push_back(mkf({1}));
        ins.push_back(mkf({1, frames, 256}));
        ins.push_back(mkf({1, 256}));
        ins.push_back(mkf({1, 32, 256}));
        ins.push_back(mkf({1, 32, 256}));
        for (int i = 0; i < 4; ++i) {
            ins.push_back(mkf({1, 2, cl[i], 64}));
            ins.push_back(mkf({1, 2, cl[i], 64}));
        }
        ins.push_back(mki({lk0}));
        ins.push_back(mki({lk2}));
        outs.push_back(mkf({1, frames, 80}));
        for (int i = 0; i < 4; ++i) {
            outs.push_back(mkf({1, 2, cl[i], 64}));
            outs.push_back(mkf({1, 2, cl[i], 64}));
        }
        bind = std::make_unique<Ort::IoBinding>(*session);
        const char* in_names[] = {"x", "t", "r", "cond", "spks", "k_mem", "v_mem",
                                  "k_cache0", "v_cache0", "k_cache1", "v_cache1",
                                  "k_cache2", "v_cache2", "k_cache3", "v_cache3",
                                  "k_pos0", "k_pos2"};
        const char* out_names[] = {"u", "new_k_cache0", "new_v_cache0", "new_k_cache1",
                                   "new_v_cache1", "new_k_cache2", "new_v_cache2",
                                   "new_k_cache3", "new_v_cache3"};
        for (size_t i = 0; i < ins.size(); ++i) bind->BindInput(in_names[i], ins[i]);
        for (size_t i = 0; i < outs.size(); ++i) bind->BindOutput(out_names[i], outs[i]);
        h_x.assign((size_t)frames * 80, 0.f);
        h_cond.assign((size_t)frames * 256, 0.f);
        h_spk.assign(256, 0.f);
        h_km.assign(32 * 256, 0.f);
        h_vm.assign(32 * 256, 0.f);
        h_u.assign((size_t)frames * 80, 0.f);
        h_pos0.assign(lk0, 0);
        h_pos2.assign(lk2, 0);
        for (int i = 0; i < 4; ++i) {
            h_cache[2 * i].assign((size_t)2 * cl[i] * 64, 0.f);
            h_cache[2 * i + 1].assign((size_t)2 * cl[i] * 64, 0.f);
            h_new[2 * i].assign((size_t)2 * cl[i] * 64, 0.f);
            h_new[2 * i + 1].assign((size_t)2 * cl[i] * 64, 0.f);
        }
    }

    ~Impl() {
        session.reset();
        if (stream && cudart.stream_destroy) cudart.stream_destroy(stream);
    }

    bool Run(const std::vector<float>& x, float t, float r, const std::vector<float>& cond,
             const std::vector<float>& spks, const std::vector<float>& k_mem,
             const std::vector<float>& v_mem, const std::array<std::vector<float>, 8>& caches,
             int64_t offset, std::vector<float>* u,
             std::array<std::vector<float>, 8>* new_caches) {
        if (offset < cl[0] || offset + frames > 8192) return false;
        if (x.size() < (size_t)frames * 80 || cond.size() < (size_t)frames * 256 ||
            spks.size() < 256 || k_mem.size() < 8192 || v_mem.size() < 8192) return false;
        for (int i = 0; i < 4; ++i) {
            size_t n = (size_t)2 * cl[i] * 64;
            if (caches[2 * i].size() != n || caches[2 * i + 1].size() != n) return false;
        }
        std::memcpy(h_x.data(), x.data(), h_x.size() * sizeof(float));
        std::memcpy(h_cond.data(), cond.data(), h_cond.size() * sizeof(float));
        std::memcpy(h_spk.data(), spks.data(), 256 * sizeof(float));
        std::memcpy(h_km.data(), k_mem.data(), 8192 * sizeof(float));
        std::memcpy(h_vm.data(), v_mem.data(), 8192 * sizeof(float));
        for (int i = 0; i < 8; ++i) {
            std::memcpy(h_cache[i].data(), caches[i].data(), h_cache[i].size() * sizeof(float));
        }
        for (int i = 0; i < lk0; ++i) h_pos0[i] = offset - cl[0] + i;
        for (int i = 0; i < lk2; ++i) h_pos2[i] = offset - cl[2] + i;
        const float tv = t, rv = r;
        cudart.memcpy(ins[0].GetTensorMutableData<float>(), h_x.data(), h_x.size() * sizeof(float), 1);
        cudart.memcpy(ins[1].GetTensorMutableData<float>(), &tv, sizeof(float), 1);
        cudart.memcpy(ins[2].GetTensorMutableData<float>(), &rv, sizeof(float), 1);
        cudart.memcpy(ins[3].GetTensorMutableData<float>(), h_cond.data(), h_cond.size() * sizeof(float), 1);
        cudart.memcpy(ins[4].GetTensorMutableData<float>(), h_spk.data(), 256 * sizeof(float), 1);
        cudart.memcpy(ins[5].GetTensorMutableData<float>(), h_km.data(), 8192 * sizeof(float), 1);
        cudart.memcpy(ins[6].GetTensorMutableData<float>(), h_vm.data(), 8192 * sizeof(float), 1);
        for (int i = 0; i < 8; ++i) {
            cudart.memcpy(ins[7 + i].GetTensorMutableData<float>(), h_cache[i].data(),
                          h_cache[i].size() * sizeof(float), 1);
        }
        cudart.memcpy(ins[15].GetTensorMutableData<int64_t>(), h_pos0.data(),
                      (size_t)lk0 * sizeof(int64_t), 1);
        cudart.memcpy(ins[16].GetTensorMutableData<int64_t>(), h_pos2.data(),
                      (size_t)lk2 * sizeof(int64_t), 1);
        session->Run(Ort::RunOptions{nullptr}, *bind);
        bind->SynchronizeOutputs();
        cudart.memcpy(h_u.data(), outs[0].GetTensorMutableData<float>(), h_u.size() * sizeof(float), 2);
        *u = h_u;
        for (int i = 0; i < 8; ++i) {
            cudart.memcpy(h_new[i].data(), outs[1 + i].GetTensorMutableData<float>(),
                          h_new[i].size() * sizeof(float), 2);
            (*new_caches)[i] = h_new[i];
        }
        return true;
    }
};

CudaGraphDit::CudaGraphDit(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphDit::~CudaGraphDit() = default;

std::unique_ptr<CudaGraphDit> CudaGraphDit::Create(const std::string& model_path,
                                                   int threads, int frames, int c0, int c1,
                                                   int c2, int c3, std::string* err) {
    (void)threads;
    try {
        return std::unique_ptr<CudaGraphDit>(
            new CudaGraphDit(std::make_unique<Impl>(model_path, frames, c0, c1, c2, c3)));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

std::unique_ptr<CudaGraphDit> CudaGraphDit::CreateFromMemory(const void* data, size_t size,
                                                             int threads, int frames, int c0,
                                                             int c1, int c2, int c3,
                                                             std::string* err) {
    (void)threads;
    try {
        return std::unique_ptr<CudaGraphDit>(
            new CudaGraphDit(std::make_unique<Impl>(data, size, frames, c0, c1, c2, c3)));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

bool CudaGraphDit::Run(const std::vector<float>& x, float t, float r,
                       const std::vector<float>& cond, const std::vector<float>& spks,
                       const std::vector<float>& k_mem, const std::vector<float>& v_mem,
                       const std::array<std::vector<float>, 8>& caches, int64_t offset,
                       std::vector<float>* u, std::array<std::vector<float>, 8>* new_caches) {
    return impl_->Run(x, t, r, cond, spks, k_mem, v_mem, caches, offset, u, new_caches);
}

}  // namespace mvc
