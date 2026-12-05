#include "models.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace mvc {

namespace fs = std::filesystem;

namespace {

Dims MakeDims(int variant_ms) {
    Dims d;
    d.variant_ms = variant_ms;
    if (variant_ms == 120) {
        d.chunk = 12;
        d.block = 4;
        d.asr_window = 19;
        d.asr_stride = 16;
        d.asr_cache = 8;
        d.asr_offset_init = 8;
        d.asr_offset_step = 4;
        d.bn_out = 4;
        d.cache_max = {36, 36, 24, 24};
        d.family = "meanvc2-120ms-v1";
    } else if (variant_ms == 40) {
        d.chunk = 4;
        d.block = 4;
        d.asr_window = 11;
        d.asr_stride = 8;
        d.asr_cache = 4;
        d.asr_offset_init = 4;
        d.asr_offset_step = 2;
        d.bn_out = 2;
        d.cache_max = {12, 12, 8, 8};
        d.family = "meanvc2-40ms-v1";
    } else {
        throw std::runtime_error("variant must be 120 or 40");
    }
    return d;
}

std::string PathIn(const std::string& dir, const std::string& name, std::string* err) {
    fs::path p = fs::path(dir) / name;
    if (!fs::exists(p)) {
        if (err) *err = "missing model file: " + p.string();
        return {};
    }
    return p.string();
}

}  // namespace

ModelBundle::ModelBundle(const std::string& dir, int variant_ms, int threads, bool int8,
                         bool cuda, std::string* err)
    : dir_(dir), dims_(MakeDims(variant_ms)), threads_(threads), cuda_(cuda) {
#ifdef MVC_DML
    // DirectML currently accelerates the ASR encoder only. On several
    // AMD/Intel drivers the DiT/vocoder Conv and fbank ReduceMean kernels fail
    // with DML error 80070715 at runtime; those stages stay on CPU so the app
    // remains usable. MVC_DML_ALL/MVC_DML_STAGES can opt into more stages for
    // driver/model combinations that do support them.
    if (cuda_) {
        cuda_fbank_ = false;
        cuda_asr_ = true;
        cuda_dit_ = false;
        cuda_vocos_ = false;
        if (const char* all = std::getenv("MVC_DML_ALL")) {
            if (all[0] == '1') {
                cuda_fbank_ = cuda_asr_ = cuda_dit_ = cuda_vocos_ = true;
            }
        }
        if (const char* stages = std::getenv("MVC_DML_STAGES")) {
            cuda_fbank_ = std::strstr(stages, "fbank") != nullptr;
            cuda_asr_ = std::strstr(stages, "asr") != nullptr;
            cuda_dit_ = std::strstr(stages, "dit") != nullptr;
            cuda_vocos_ = std::strstr(stages, "vocos") != nullptr;
        }
    } else {
        cuda_fbank_ = cuda_asr_ = cuda_dit_ = cuda_vocos_ = false;
    }
    provider_ = cuda_ ? "DML-asr" : "CPU";
#else
    if (cuda_) {
        // Hybrid default: only the vocoder is consistently faster on this GPU.
        // MVC_CUDA_STAGES=asr,dit,vocos,fbank selects stages; MVC_CUDA_ALL=1
        // restores the old all-CUDA behaviour.
        cuda_fbank_ = false;
        cuda_asr_ = false;
        cuda_dit_ = false;
        cuda_vocos_ = true;
        if (const char* all = std::getenv("MVC_CUDA_ALL")) {
            if (all[0] == '1') {
                cuda_fbank_ = cuda_asr_ = cuda_dit_ = cuda_vocos_ = true;
            }
        }
        if (const char* stages = std::getenv("MVC_CUDA_STAGES")) {
            cuda_fbank_ = std::strstr(stages, "fbank") != nullptr;
            cuda_asr_ = std::strstr(stages, "asr") != nullptr;
            cuda_dit_ = std::strstr(stages, "dit") != nullptr;
            cuda_vocos_ = std::strstr(stages, "vocos") != nullptr;
        }
    }
    if (!cuda_) {
        cuda_fbank_ = cuda_asr_ = cuda_dit_ = cuda_vocos_ = false;
    }
    provider_ = cuda_ ? ((cuda_fbank_ && cuda_asr_ && cuda_dit_ && cuda_vocos_) ? "CUDA"
                                                                              : "CUDA-hybrid")
                      : "CPU";
#endif
    const std::string suffix = int8 ? ".int8" : "";
    std::string fbank_path = PathIn(dir, "fbank.onnx", err);
    std::string asr_path = PathIn(dir, "asr" + suffix + ".onnx", err);
    std::string gtm_path = PathIn(dir, "gtm.onnx", err);
    std::string dit_path = PathIn(dir, "dit" + suffix + ".onnx", err);
    std::string vocos_path = PathIn(dir, "vocos" + suffix + ".onnx", err);
    if (fbank_path.empty() || asr_path.empty() || gtm_path.empty() || dit_path.empty() ||
        vocos_path.empty()) {
        return;
    }

    fbank_ = CreateSession(fbank_path, threads, cuda_fbank_, err);
#ifdef MVC_DML
    asr_ = CreateSession(asr_path, threads, cuda_asr_, err);
#else
    if (cuda_ && cuda_asr_ && !std::getenv("MVC_NO_ASR_GRAPH")) {
        std::string asr_err;
        asr_graph_ = CudaGraphAsr::Create(asr_path, threads, dims_.asr_window, dims_.asr_cache,
                                          &asr_err);
        if (!asr_graph_) {
            if (std::getenv("MVC_PROFILE")) {
                std::fprintf(stderr, "[asr] cuda graph unavailable: %s\n", asr_err.c_str());
            }
            asr_ = CreateSession(asr_path, threads, true, err);
        }
    } else {
        asr_ = CreateSession(asr_path, threads, cuda_asr_, err);
    }
#endif
    gtm_ = CreateSession(gtm_path, threads, false, err);
    dit_ = CreateSession(dit_path, threads, cuda_dit_, err);
#ifndef MVC_DML
    if ((variant_ms == 120 || variant_ms == 40) && cuda_ && !std::getenv("MVC_NO_DIT_GRAPH") && dit_) {
        std::string dit_err;
        auto steady_path = PathIn(dir, "dit_steady.onnx", &dit_err);
        if (!steady_path.empty()) {
            dit_graph_ = CudaGraphDit::Create(steady_path, threads, dims_.chunk + dims_.block,
                                             dims_.cache_max[0], dims_.cache_max[1],
                                             dims_.cache_max[2], dims_.cache_max[3], &dit_err);
        }
        if (dit_graph_) {
            // Keep a CPU session for the first chunks, while the graph handles
            // the steady-state (full-cache) steps.
            if (cuda_dit_) {
                dit_ = CreateSession(dit_path, threads, false, err);
            }
        } else if (std::getenv("MVC_PROFILE")) {
            std::fprintf(stderr, "[dit] steady graph unavailable: %s\n", dit_err.c_str());
        }
    }
#endif
#ifdef MVC_DML
    vocos_ = CreateSession(vocos_path, threads, cuda_vocos_, err);
#else
    if (cuda_ && cuda_vocos_ && !std::getenv("MVC_NO_VOCOS_GRAPH")) {
        const int max_frames = (variant_ms == 40) ? 6 : 14;
        std::string graph_err;
        vocos_graph_ = CudaGraphVocos::Create(vocos_path, max_frames, threads, &graph_err);
        if (!vocos_graph_) {
            if (std::getenv("MVC_PROFILE")) {
                std::fprintf(stderr, "[vocos] cuda graph unavailable: %s\n", graph_err.c_str());
            }
            vocos_ = CreateSession(vocos_path, threads, true, err);
        }
    } else {
        vocos_ = CreateSession(vocos_path, threads, cuda_vocos_, err);
    }
#endif
    if (!fbank_ || !(asr_ || asr_graph_) || !gtm_ || !dit_ || (!vocos_ && !vocos_graph_)) return;

    try {
        auto dit_shape = dit_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (dit_shape.size() == 3 && dit_shape[1] > 0 &&
            dit_shape[1] != dims_.chunk + dims_.block) {
            if (err)
                *err = "DiT frame mismatch: graph expects " + std::to_string(dit_shape[1]) +
                       ", config expects " + std::to_string(dims_.chunk + dims_.block);
            fbank_.reset();
            asr_.reset();
            asr_graph_.reset();
            gtm_.reset();
            dit_.reset();
            vocos_.reset();
            vocos_graph_.reset();
        }
    } catch (const std::exception& e) {
        if (err) *err = std::string("inspect DiT: ") + e.what();
    }
}

std::vector<float> ModelBundle::Fbank(const float* frames, int frame_count) {
    std::vector<const char*> in_names = {"frames"};
    std::vector<const char*> out_names = {"fbank"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(FloatTensor(frames, (size_t)frame_count * 400, {frame_count, 400}));
    auto outs = Run(*fbank_, in_names, inputs, out_names);
    return ReadFloat(outs[0]);
}

void ModelBundle::Asr(const float* xs, const std::vector<float>& att_cache,
                      const std::vector<float>& cnn_cache, int64_t offset,
                      std::vector<float>* bn, std::vector<float>* new_att,
                      std::vector<float>* new_cnn) {
    if (asr_graph_ &&
        asr_graph_->Run(xs, att_cache, cnn_cache, offset, bn, new_att, new_cnn)) {
        return;
    }
    int64_t required = dims_.asr_cache;
    std::vector<const char*> in_names = {"xs", "offset", "required_cache_size", "att_cache",
                                         "cnn_cache"};
    std::vector<const char*> out_names = {"bn", "new_att_cache", "new_cnn_cache"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(FloatTensor(xs, (size_t)dims_.asr_window * 80,
                                 {1, dims_.asr_window, 80}));
    inputs.push_back(Int64Scalar(&offset));
    inputs.push_back(Int64Scalar(&required));
    inputs.push_back(FloatTensor(att_cache.data(), att_cache.size(),
                                 {6, 4, dims_.asr_cache, 128}));
    inputs.push_back(FloatTensor(cnn_cache.data(), cnn_cache.size(), {6, 1, 256, 8}));
    auto outs = Run(*asr_, in_names, inputs, out_names);
    *bn = ReadFloat(outs[0]);
    *new_att = ReadFloat(outs[1]);
    *new_cnn = ReadFloat(outs[2]);
}

void ModelBundle::Gtm(const std::vector<float>& spks, std::vector<float>* k_mem,
                      std::vector<float>* v_mem) {
    std::vector<const char*> in_names = {"spks"};
    std::vector<const char*> out_names = {"k_mem", "v_mem"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(FloatTensor(spks.data(), spks.size(), {1, 256}));
    auto outs = Run(*gtm_, in_names, inputs, out_names);
    *k_mem = ReadFloat(outs[0]);
    *v_mem = ReadFloat(outs[1]);
}

void ModelBundle::Dit(Ort::Session& dit, DitIo* io, CudaGraphDit* graph) {
    CudaGraphDit* g = graph;
    if (!g && &dit == dit_.get()) g = dit_graph_.get();
    if (g && io->offset >= dims_.cache_max[0]) {
        bool full = true;
        for (int i = 0; i < 4; ++i) {
            const size_t n = (size_t)2 * dims_.cache_max[i] * 64;
            if (io->cache[2 * i].size() != n || io->cache[2 * i + 1].size() != n) {
                full = false;
                break;
            }
        }
        if (full) {
            std::array<std::vector<float>, 8> new_cache;
            if (g->Run(io->x, io->t, io->r, io->cond, io->spks, io->k_mem, io->v_mem,
                       io->cache, io->offset, &io->u, &new_cache)) {
                io->cache = new_cache;
                return;
            }
        }
    }
    std::vector<std::string> in_storage = {"x",  "t",     "r",     "cond", "spks",
                                           "k_mem", "v_mem", "offset"};
    std::vector<std::string> out_storage = {"u"};
    for (int i = 0; i < 4; ++i) {
        in_storage.push_back("k_cache" + std::to_string(i));
        in_storage.push_back("v_cache" + std::to_string(i));
        out_storage.push_back("new_k_cache" + std::to_string(i));
        out_storage.push_back("new_v_cache" + std::to_string(i));
    }
    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    in_names.reserve(in_storage.size());
    out_names.reserve(out_storage.size());
    for (const auto& s : in_storage) in_names.push_back(s.c_str());
    for (const auto& s : out_storage) out_names.push_back(s.c_str());

    float t = io->t, r = io->r;
    int64_t off = io->offset;
    std::vector<Ort::Value> inputs;
    inputs.reserve(8 + 8);
    inputs.push_back(FloatTensor(io->x.data(), io->x.size(), {1, io->frames, 80}));
    inputs.push_back(FloatTensor(&t, 1, {1}));
    inputs.push_back(FloatTensor(&r, 1, {1}));
    inputs.push_back(FloatTensor(io->cond.data(), io->cond.size(), {1, io->frames, 256}));
    inputs.push_back(FloatTensor(io->spks.data(), io->spks.size(), {1, 256}));
    inputs.push_back(FloatTensor(io->k_mem.data(), io->k_mem.size(), {1, 32, 256}));
    inputs.push_back(FloatTensor(io->v_mem.data(), io->v_mem.size(), {1, 32, 256}));
    inputs.push_back(Int64Scalar(&off));
    for (int i = 0; i < 4; ++i) {
        int64_t len = (int64_t)(io->cache[2 * i].size() / (2 * 64));
        inputs.push_back(
            FloatTensor(io->cache[2 * i].data(), io->cache[2 * i].size(), {1, 2, len, 64}));
        inputs.push_back(FloatTensor(io->cache[2 * i + 1].data(), io->cache[2 * i + 1].size(),
                                     {1, 2, len, 64}));
    }
    auto outs = Run(dit, in_names, inputs, out_names);
    io->u = ReadFloat(outs[0]);
    for (int i = 0; i < 4; ++i) {
        io->cache[2 * i] = ReadFloat(outs[1 + 2 * i]);
        io->cache[2 * i + 1] = ReadFloat(outs[2 + 2 * i]);
    }
}

std::vector<float> ModelBundle::Vocos(const std::vector<float>& mel, int frames) {
    if (vocos_graph_) {
        auto out = vocos_graph_->Run(mel, frames);
        if (!out.empty()) return out;
    }
    if (!vocos_) return {};
    std::vector<const char*> in_names = {"mel"};
    std::vector<const char*> out_names = {"wav"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(FloatTensor(mel.data(), mel.size(), {1, 80, frames}));
    auto outs = Run(*vocos_, in_names, inputs, out_names);
    return ReadFloat(outs[0]);
}

std::unique_ptr<Ort::Session> ModelBundle::CreateDitFromMemory(
    const std::vector<uint8_t>& data, std::string* err) const {
    return CreateSessionFromMemory(data.data(), data.size(), threads_, cuda_dit_, err);
}

}  // namespace mvc
