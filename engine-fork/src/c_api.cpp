#include "mvc/c_api.h"

#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "models.h"
#include "streaming.h"
#include "voice.h"
#include "wav.h"

struct MvcBundle {
    std::unique_ptr<mvc::ModelBundle> models;
};

struct MvcVoice {
    MvcBundle* bundle = nullptr;
    std::unique_ptr<mvc::Voice> voice;
};

struct MvcStream {
    MvcBundle* bundle = nullptr;
    std::unique_ptr<mvc::StreamingVC> vc;
};

namespace {

void SetErr(char* err, int cap, const std::string& msg) {
    if (!err || cap <= 0) return;
    strncpy_s(err, (size_t)cap, msg.c_str(), _TRUNCATE);
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

Ort::Session* PickDit(MvcVoice* voice, MvcBundle* bundle) {
    if (voice && voice->voice && voice->voice->has_dit()) return voice->voice->dit_session();
    return &bundle->models->base_dit();
}

}  // namespace

extern "C" {

const char* mvc_version(void) { return "meanvc2-cpp 0.1.0"; }

const char* mvc_bundle_provider(MvcBundle* bundle) {
    if (!bundle || !bundle->models) return "unknown";
    return bundle->models->provider().c_str();
}

MvcBundle* mvc_bundle_create(const char* models_dir, int variant_ms, int threads, int int8,
                             int cuda, char* err, int errcap) {
    try {
        auto b = std::make_unique<MvcBundle>();
        std::string e;
        b->models = std::make_unique<mvc::ModelBundle>(models_dir ? models_dir : "", variant_ms,
                                                       threads, int8 != 0, cuda != 0, &e);
        if (!b->models || !b->models->valid()) {
            SetErr(err, errcap, e.empty() ? "cannot load models" : e);
            return nullptr;
        }
        return b.release();
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return nullptr;
    }
}

void mvc_bundle_destroy(MvcBundle* bundle) { delete bundle; }

MvcVoice* mvc_voice_load(MvcBundle* bundle, const char* pack_path, char* err, int errcap) {
    if (!bundle) {
        SetErr(err, errcap, "null bundle");
        return nullptr;
    }
    try {
        auto v = std::make_unique<MvcVoice>();
        v->bundle = bundle;
        std::string e;
        v->voice = mvc::Voice::Load(pack_path ? pack_path : "",
                                    bundle->models->dims().family, bundle->models->threads(),
#ifdef MVC_DML
                                    // A voice pack may embed its own DiT. In the
                                    // DirectML hybrid build the backbone stays on
                                    // CPU, so do not initialize the embedded DiT
                                    // with the DML provider.
                                    bundle->models->dit_cuda(),
#else
                                    bundle->models->cuda(),
#endif
                                    &e);
        if (!v->voice) {
            SetErr(err, errcap, e);
            return nullptr;
        }
        return v.release();
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return nullptr;
    }
}

void mvc_voice_destroy(MvcVoice* voice) { delete voice; }

MvcStream* mvc_stream_create(MvcBundle* bundle, MvcVoice* voice, int steps,
                             unsigned long long seed, char* err, int errcap) {
    if (!bundle || !voice) {
        SetErr(err, errcap, "bundle and voice are required");
        return nullptr;
    }
    try {
        auto s = std::make_unique<MvcStream>();
        s->bundle = bundle;
        s->vc = std::make_unique<mvc::StreamingVC>(
            *bundle->models, *PickDit(voice, bundle), voice->voice->data().embedding,
            voice->voice->data().k_mem, voice->voice->data().v_mem, steps,
            (uint64_t)seed, voice->voice->dit_graph());
        return s.release();
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return nullptr;
    }
}

void mvc_stream_destroy(MvcStream* stream) { delete stream; }

void mvc_stream_reset(MvcStream* stream) {
    if (stream && stream->vc) stream->vc->Reset();
}

int mvc_stream_process(MvcStream* stream, const float* input, int input_count, float* out,
                       int out_cap, int* out_count, char* err, int errcap) {
    if (!stream || !stream->vc) {
        SetErr(err, errcap, "null stream");
        return -1;
    }
    if (out_count) *out_count = 0;
    try {
        std::vector<float> converted;
        stream->vc->Process(input, (size_t)input_count, &converted);
        if ((int)converted.size() > out_cap) {
            SetErr(err, errcap, "output buffer too small");
            return -1;
        }
        if (!converted.empty()) std::memcpy(out, converted.data(), converted.size() * sizeof(float));
        if (out_count) *out_count = (int)converted.size();
        return 0;
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return -1;
    }
}

int mvc_convert_file(MvcBundle* bundle, MvcVoice* voice, const char* in_wav, const char* out_wav,
                     int steps, int seed, char* err, int errcap) {
    if (!bundle || !voice) {
        SetErr(err, errcap, "bundle and voice are required");
        return -1;
    }
    try {
        mvc::Audio audio;
        std::string e;
        if (!mvc::ReadWav(in_wav, &audio, &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        if (audio.sample_rate != 16000) {
            audio.samples = mvc::Resample(audio.samples, audio.sample_rate, 16000);
            audio.sample_rate = 16000;
        }
        mvc::StreamingVC vc(*bundle->models, *PickDit(voice, bundle),
                            voice->voice->data().embedding, voice->voice->data().k_mem,
                            voice->voice->data().v_mem, steps, (uint64_t)seed,
                            voice->voice->dit_graph());
        auto out = vc.Convert(audio.samples);
        if (!mvc::WriteWav16(out_wav, out.data(), out.size(), 16000, &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        return (int)out.size();
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return -1;
    }
}

int mvc_pack_create(const char* name, const char* family, const char* embedding_f32,
                    const char* gtm_k_f32, const char* gtm_v_f32, const char* dit_onnx,
                    const char* meta_json, const char* private_key, const char* out_path,
                    char* err, int errcap) {
    try {
        std::vector<float> emb, k, v;
        std::string e;
        if (!mvc::ReadF32File(embedding_f32, &emb, &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        if (!mvc::ReadF32File(gtm_k_f32, &k, &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        if (!mvc::ReadF32File(gtm_v_f32, &v, &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        std::vector<uint8_t> dit;
        if (dit_onnx && *dit_onnx) {
            if (!mvc::ReadFileBytes(dit_onnx, &dit, &e)) {
                SetErr(err, errcap, e);
                return -1;
            }
        }
        if (!mvc::Voice::Create(name ? name : "voice", family ? family : "meanvc2-120ms-v1",
                                emb, k, v, dit, {}, meta_json ? meta_json : "",
                                private_key ? private_key : "", out_path ? out_path : "", &e)) {
            SetErr(err, errcap, e);
            return -1;
        }
        return 0;
    } catch (const std::exception& ex) {
        SetErr(err, errcap, ex.what());
        return -1;
    }
}

int mvc_list_voices(const char* dir, char* out_json, int out_cap) {
    try {
        auto list = mvc::Voice::List(dir ? dir : "");
        std::ostringstream ss;
        ss << "[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) ss << ",";
            ss << "{\"id\":\"" << JsonEscape(list[i].id) << "\",\"name\":\""
               << JsonEscape(list[i].name) << "\",\"family\":\"" << JsonEscape(list[i].family)
               << "\",\"kind\":" << list[i].kind << ",\"created\":" << list[i].created
               << ",\"path\":\"" << JsonEscape(list[i].path) << "\"}";
        }
        ss << "]";
        auto s = ss.str();
        if ((int)s.size() + 1 > out_cap) return -2;
        std::memcpy(out_json, s.data(), s.size());
        out_json[s.size()] = 0;
        return (int)s.size();
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
