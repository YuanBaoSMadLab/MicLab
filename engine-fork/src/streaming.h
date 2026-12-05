#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "models.h"

namespace mvc {

class StreamingVC {
public:
    StreamingVC(ModelBundle& models, Ort::Session& dit, std::vector<float> spk,
                std::vector<float> k_mem, std::vector<float> v_mem, int steps = 2,
                uint64_t seed = 0, CudaGraphDit* dit_graph = nullptr);

    void Reset();
    void SetSteps(int steps) { steps_ = steps < 1 ? 1 : steps; }

    // Feed any number of 16 kHz mono samples. Appends converted 16 kHz audio to out.
    void Process(const float* samples, size_t count, std::vector<float>* out);

    // Drain the tail (offline conversion).
    void Flush(std::vector<float>* out);

    std::vector<float> Convert(const std::vector<float>& pcm16k);

    // Prints a per-stage timing summary when MVC_PROFILE is set.
    void PrintProfile() const;

private:
    bool EncodeChunk(const float* samples, size_t count, std::vector<float>* bn_new);
    void VcStep(const std::vector<float>& cond, std::vector<float>* mel);
    void DecodeMel(const std::vector<float>& mel, std::vector<float>* wav);

    ModelBundle& models_;
    Ort::Session& dit_;
    CudaGraphDit* dit_graph_ = nullptr;
    std::vector<float> spk_;
    std::vector<float> k_mem_;
    std::vector<float> v_mem_;
    int steps_ = 2;
    std::mt19937 rng_;

    std::vector<float> samples_cache_;
    std::vector<float> frame_cache_;
    bool has_frame_cache_ = false;
    std::vector<float> encoder_output_cache_;
    int64_t asr_offset_ = 0;
    std::vector<float> att_cache_;
    std::vector<float> cnn_cache_;
    std::vector<float> bn_buffer_;

    std::array<std::vector<float>, 8> kv_;
    int64_t vc_offset_ = 0;
    std::vector<float> noise_cache_;
    bool has_noise_cache_ = false;
    std::vector<float> vocoder_cache_;
    bool has_vocoder_cache_ = false;
    std::vector<float> last_wav_;
    bool has_last_wav_ = false;

    bool profile_ = false;
    double t_fbank_ = 0.0;
    double t_asr_ = 0.0;
    double t_dit_ = 0.0;
    double t_vocos_ = 0.0;
    int asr_calls_ = 0;
    int dit_calls_ = 0;
    int chunks_ = 0;
};

}  // namespace mvc
