#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ort_util.h"
#include "cuda_graph.h"

namespace mvc {

struct Dims {
    int variant_ms = 120;
    int chunk = 12;
    int block = 4;
    int asr_window = 19;
    int asr_stride = 16;
    int asr_cache = 8;
    int asr_offset_init = 8;
    int asr_offset_step = 4;
    int bn_out = 4;
    std::array<int, 4> cache_max{36, 36, 24, 24};
    std::string family;
};

struct DitIo {
    int frames = 0;
    std::vector<float> x;
    std::vector<float> cond;
    std::vector<float> spks;
    std::vector<float> k_mem;
    std::vector<float> v_mem;
    float t = 1.0f;
    float r = 0.0f;
    int64_t offset = 0;
    std::array<std::vector<float>, 8> cache;
    std::vector<float> u;
};

class ModelBundle {
public:
    ModelBundle(const std::string& dir, int variant_ms, int threads, bool int8, bool cuda,
                std::string* err);

    const Dims& dims() const { return dims_; }
    const std::string& dir() const { return dir_; }
    int threads() const { return threads_; }
    bool cuda() const { return cuda_; }
    bool dit_cuda() const { return cuda_dit_; }
    const std::string& provider() const { return provider_; }
    bool valid() const {
        return fbank_ && (asr_ || asr_graph_) && gtm_ && dit_ && (vocos_ || vocos_graph_);
    }

    std::vector<float> Fbank(const float* frames, int frame_count);
    void Asr(const float* xs, const std::vector<float>& att_cache,
             const std::vector<float>& cnn_cache, int64_t offset, std::vector<float>* bn,
             std::vector<float>* new_att, std::vector<float>* new_cnn);
    void Gtm(const std::vector<float>& spks, std::vector<float>* k_mem,
             std::vector<float>* v_mem);
    void Dit(Ort::Session& dit, DitIo* io, CudaGraphDit* graph = nullptr);
    std::vector<float> Vocos(const std::vector<float>& mel, int frames);

    Ort::Session& base_dit() { return *dit_; }
    std::unique_ptr<Ort::Session> CreateDitFromMemory(const std::vector<uint8_t>& data,
                                                      std::string* err) const;

private:
    std::string dir_;
    Dims dims_;
    int threads_ = 2;
    bool cuda_ = false;
    bool cuda_fbank_ = false;
    bool cuda_asr_ = false;
    bool cuda_dit_ = false;
    bool cuda_vocos_ = true;
    std::string provider_ = "CPU";

    std::unique_ptr<Ort::Session> fbank_;
    std::unique_ptr<Ort::Session> asr_;
    std::unique_ptr<CudaGraphAsr> asr_graph_;
    std::unique_ptr<Ort::Session> gtm_;
    std::unique_ptr<Ort::Session> dit_;
    std::unique_ptr<CudaGraphDit> dit_graph_;
    std::unique_ptr<Ort::Session> vocos_;
    std::unique_ptr<CudaGraphVocos> vocos_graph_;
};

}  // namespace mvc
