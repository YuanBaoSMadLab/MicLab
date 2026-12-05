#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ort_util.h"
#include "cuda_graph.h"

namespace mvc {

struct VoiceData {
    std::string id;
    std::string name;
    std::string locale;
    std::string family;
    std::string meta_json;
    uint16_t kind = 0;  // 0 = zero-shot, 1 = finetuned
    uint64_t created = 0;
    std::vector<float> embedding;  // 256
    std::vector<float> k_mem;      // 32*256
    std::vector<float> v_mem;      // 32*256
    std::vector<uint8_t> dit_onnx;
    std::vector<uint8_t> dit_steady_onnx;
};

struct VoiceSummary {
    std::string path;
    std::string id;
    std::string name;
    std::string family;
    uint16_t kind = 0;
    uint64_t created = 0;
    uint32_t payload_len = 0;
};

class Voice {
public:
    static std::unique_ptr<Voice> Load(const std::string& path, const std::string& expected_family,
                                       int threads, bool cuda, std::string* err);

    static bool Create(const std::string& name, const std::string& family,
                       const std::vector<float>& embedding, const std::vector<float>& k_mem,
                       const std::vector<float>& v_mem, const std::vector<uint8_t>& dit_onnx,
                       const std::vector<uint8_t>& dit_steady_onnx,
                       const std::string& meta_json, const std::string& private_key_path,
                       const std::string& out_path, std::string* err);

    static std::vector<VoiceSummary> List(const std::string& dir);

    const VoiceData& data() const { return data_; }
    bool has_dit() const { return dit_session_ != nullptr; }
    Ort::Session* dit_session() { return dit_session_.get(); }
    CudaGraphDit* dit_graph() { return dit_graph_.get(); }

private:
    VoiceData data_;
    std::unique_ptr<Ort::Session> dit_session_;
    std::unique_ptr<CudaGraphDit> dit_graph_;
};

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>* out, std::string* err);
bool ReadF32File(const std::string& path, std::vector<float>* out, std::string* err);

}  // namespace mvc
