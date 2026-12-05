#include "streaming.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace mvc {

namespace {
constexpr int kKeep = 160;

double NowMs() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
}  // namespace

StreamingVC::StreamingVC(ModelBundle& models, Ort::Session& dit, std::vector<float> spk,
                         std::vector<float> k_mem, std::vector<float> v_mem, int steps,
                         uint64_t seed, CudaGraphDit* dit_graph)
    : models_(models),
      dit_(dit),
      dit_graph_(dit_graph),
      spk_(std::move(spk)),
      k_mem_(std::move(k_mem)),
      v_mem_(std::move(v_mem)),
      steps_(steps < 1 ? 1 : steps),
      rng_((uint32_t)seed),
      profile_(std::getenv("MVC_PROFILE") != nullptr) {
    Reset();
}

void StreamingVC::Reset() {
    const auto& d = models_.dims();
    samples_cache_.clear();
    frame_cache_.clear();
    has_frame_cache_ = false;
    encoder_output_cache_.clear();
    asr_offset_ = d.asr_offset_init;
    att_cache_.assign((size_t)6 * 4 * d.asr_cache * 128, 0.0f);
    cnn_cache_.assign((size_t)6 * 1 * 256 * 8, 0.0f);
    bn_buffer_.clear();
    for (auto& c : kv_) c.clear();
    vc_offset_ = 0;
    noise_cache_.clear();
    has_noise_cache_ = false;
    vocoder_cache_.clear();
    has_vocoder_cache_ = false;
    last_wav_.clear();
    has_last_wav_ = false;
}

bool StreamingVC::EncodeChunk(const float* samples, size_t count, std::vector<float>* bn_new) {
    const auto& d = models_.dims();

    std::vector<float> padded;
    padded.reserve(samples_cache_.size() + count);
    padded.insert(padded.end(), samples_cache_.begin(), samples_cache_.end());
    padded.insert(padded.end(), samples, samples + count);

    if (padded.size() < 400) {
        samples_cache_ = std::move(padded);
        return false;
    }

    const int nframes = 1 + (int)((padded.size() - 400) / 160);
    std::vector<float> frames((size_t)nframes * 400);
    for (int f = 0; f < nframes; ++f) {
        const float* src = padded.data() + (size_t)f * 160;
        float* dst = frames.data() + (size_t)f * 400;
        for (int i = 0; i < 400; ++i) dst[i] = src[i] * 32768.0f;
    }
    samples_cache_.assign(padded.begin() + (size_t)160 * nframes, padded.end());

    const double tf0 = profile_ ? NowMs() : 0.0;
    std::vector<float> fb = models_.Fbank(frames.data(), nframes);
    if (profile_) t_fbank_ += NowMs() - tf0;
    std::vector<float> all_fb;
    if (has_frame_cache_ && !frame_cache_.empty()) {
        all_fb.reserve(frame_cache_.size() + fb.size());
        all_fb.insert(all_fb.end(), frame_cache_.begin(), frame_cache_.end());
        all_fb.insert(all_fb.end(), fb.begin(), fb.end());
    } else {
        all_fb = std::move(fb);
    }
    const int total_frames = (int)(all_fb.size() / 80);

    if (asr_offset_ >= 4000) asr_offset_ = std::max<int64_t>(d.asr_cache, asr_offset_ - 4000);

    std::vector<float> bns;
    int i = 0;
    while (i + d.asr_window <= total_frames) {
        std::vector<float> bn, new_att, new_cnn;
        const double ta0 = profile_ ? NowMs() : 0.0;
        models_.Asr(all_fb.data() + (size_t)i * 80, att_cache_, cnn_cache_, asr_offset_, &bn,
                    &new_att, &new_cnn);
        if (profile_) {
            t_asr_ += NowMs() - ta0;
            ++asr_calls_;
        }
        bns.insert(bns.end(), bn.begin(), bn.end());
        att_cache_ = std::move(new_att);
        cnn_cache_ = std::move(new_cnn);
        asr_offset_ += d.asr_offset_step;
        i += d.asr_stride;
    }
    if (i < total_frames) {
        frame_cache_.assign(all_fb.begin() + (size_t)i * 80, all_fb.end());
        has_frame_cache_ = true;
    } else {
        frame_cache_.clear();
        has_frame_cache_ = false;
    }

    if (bns.empty()) return false;
    const int new_frames = (int)(bns.size() / 256);
    int bn_frames = new_frames;
    std::vector<float> bn;
    if (!encoder_output_cache_.empty()) {
        bn.reserve(encoder_output_cache_.size() + bns.size());
        bn.insert(bn.end(), encoder_output_cache_.begin(), encoder_output_cache_.end());
        bn.insert(bn.end(), bns.begin(), bns.end());
        bn_frames += 1;
    } else {
        bn = std::move(bns);
    }
    encoder_output_cache_.assign(bn.end() - 256, bn.end());
    if (bn_frames < 2) return false;

    // BN frames are 40 ms; the DiT works at 10 ms. Map the *new* BN frames to
    // 4x frames and drop the first interpolated frame (the cached overlap),
    // matching upstream run_rt.py's interp(..., 17)[1:].
    const int target = new_frames * 4 + 1;
    bn_new->assign((size_t)(target - 1) * 256, 0.0f);
    const double scale = (double)(bn_frames - 1) / (double)(target - 1);
    for (int t = 1; t < target; ++t) {
        double pos = t * scale;
        int lo = (int)std::floor(pos);
        lo = std::min(std::max(lo, 0), bn_frames - 2);
        const double w = pos - lo;
        const float* a = bn.data() + (size_t)lo * 256;
        const float* b = bn.data() + (size_t)(lo + 1) * 256;
        float* dst = bn_new->data() + (size_t)(t - 1) * 256;
        for (int c = 0; c < 256; ++c) dst[c] = (float)(a[c] * (1.0 - w) + b[c] * w);
    }
    return true;
}

void StreamingVC::VcStep(const std::vector<float>& cond, std::vector<float>* mel) {
    const auto& d = models_.dims();
    const int need = d.chunk + d.block;

    std::vector<float> x((size_t)need * 80);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : x) v = dist(rng_);
    if (has_noise_cache_) {
        std::memcpy(x.data(), noise_cache_.data(), (size_t)d.block * 80 * sizeof(float));
    }
    noise_cache_.assign(x.end() - (size_t)d.block * 80, x.end());
    has_noise_cache_ = true;

    if (vc_offset_ >= 4000) {
        vc_offset_ = 0;
        for (auto& c : kv_) c.clear();
    }

    const float dt = 1.0f / (float)steps_;
    for (int step = 0; step < steps_; ++step) {
        DitIo io;
        io.frames = need;
        io.x = x;
        io.cond = cond;
        io.spks = spk_;
        io.k_mem = k_mem_;
        io.v_mem = v_mem_;
        io.t = 1.0f - step * dt;
        io.r = std::max(0.0f, io.t - dt);
        io.offset = vc_offset_;
        io.cache = kv_;
        const double td0 = profile_ ? NowMs() : 0.0;
        models_.Dit(dit_, &io, dit_graph_);
        if (profile_) {
            t_dit_ += NowMs() - td0;
            ++dit_calls_;
        }
        for (size_t j = 0; j < x.size(); ++j) x[j] -= dt * io.u[j];
        if (step == steps_ - 1) kv_ = std::move(io.cache);
    }
    vc_offset_ += d.chunk;
    if (profile_) ++chunks_;

    mel->assign((size_t)80 * d.chunk, 0.0f);
    for (int c = 0; c < 80; ++c) {
        for (int t = 0; t < d.chunk; ++t) {
            (*mel)[(size_t)c * d.chunk + t] = x[(size_t)t * 80 + c];
        }
    }
}

void StreamingVC::DecodeMel(const std::vector<float>& mel, std::vector<float>* wav) {
    const auto& d = models_.dims();
    const int mel_frames = d.chunk;
    const int frames = has_vocoder_cache_ ? mel_frames + 2 : mel_frames;

    std::vector<float> all((size_t)80 * frames, 0.0f);
    if (has_vocoder_cache_) {
        for (int c = 0; c < 80; ++c) {
            all[(size_t)c * frames + 0] = vocoder_cache_[(size_t)c * 2 + 0];
            all[(size_t)c * frames + 1] = vocoder_cache_[(size_t)c * 2 + 1];
            for (int t = 0; t < mel_frames; ++t) {
                all[(size_t)c * frames + 2 + t] = mel[(size_t)c * mel_frames + t];
            }
        }
    } else {
        for (int c = 0; c < 80; ++c) {
            for (int t = 0; t < mel_frames; ++t) {
                all[(size_t)c * frames + t] = mel[(size_t)c * mel_frames + t];
            }
        }
    }

    vocoder_cache_.assign((size_t)80 * 2, 0.0f);
    for (int c = 0; c < 80; ++c) {
        vocoder_cache_[(size_t)c * 2 + 0] = all[(size_t)c * frames + frames - 2];
        vocoder_cache_[(size_t)c * 2 + 1] = all[(size_t)c * frames + frames - 1];
    }
    has_vocoder_cache_ = true;

    std::vector<float> norm(all.size());
    for (size_t i = 0; i < all.size(); ++i) norm[i] = (all[i] + 1.0f) * 0.5f;
    const double tv0 = profile_ ? NowMs() : 0.0;
    std::vector<float> decoded = models_.Vocos(norm, frames);
    if (profile_) t_vocos_ += NowMs() - tv0;

    const int len = (int)decoded.size();
    if (len < 2 * kKeep) {
        wav->assign(decoded.begin(), decoded.end());
        last_wav_ = decoded;
        has_last_wav_ = true;
        return;
    }

    if (has_last_wav_) {
        wav->clear();
        wav->reserve((size_t)len - kKeep);
        for (int j = 0; j < kKeep; ++j) {
            const float down = 1.0f - (float)j / (float)(kKeep - 1);
            const float up = (float)j / (float)(kKeep - 1);
            wav->push_back(last_wav_[j] * down + decoded[j] * up);
        }
        wav->insert(wav->end(), decoded.begin() + kKeep, decoded.end() - kKeep);
        last_wav_.assign(decoded.end() - kKeep, decoded.end());
    } else {
        wav->assign(decoded.begin(), decoded.end() - kKeep);
        last_wav_.assign(decoded.end() - kKeep, decoded.end());
        has_last_wav_ = true;
    }
}

void StreamingVC::Process(const float* samples, size_t count, std::vector<float>* out) {
    const auto& d = models_.dims();
    out->clear();
    std::vector<float> bn_new;
    if (!EncodeChunk(samples, count, &bn_new)) return;

    bn_buffer_.insert(bn_buffer_.end(), bn_new.begin(), bn_new.end());
    const int need_frames = d.chunk + d.block;
    const size_t need = (size_t)need_frames * 256;

    for (int n = 0; n < 4; ++n) {
        if (bn_buffer_.size() < need) break;
        std::vector<float> cond(bn_buffer_.begin(), bn_buffer_.begin() + need);
        bn_buffer_.erase(bn_buffer_.begin(), bn_buffer_.begin() + (size_t)d.chunk * 256);
        std::vector<float> mel;
        VcStep(cond, &mel);
        std::vector<float> wav;
        DecodeMel(mel, &wav);
        out->insert(out->end(), wav.begin(), wav.end());
    }
}

void StreamingVC::Flush(std::vector<float>* out) {
    const auto& d = models_.dims();
    out->clear();
    const int need_frames = d.chunk + d.block;

    while ((int)(bn_buffer_.size() / 256) >= d.chunk) {
        const int frames = (int)(bn_buffer_.size() / 256);
        std::vector<float> cond((size_t)need_frames * 256, 0.0f);
        std::memcpy(cond.data(), bn_buffer_.data(), (size_t)d.chunk * 256 * sizeof(float));

        if (frames > d.chunk) {
            const int avail = std::min(d.block, frames - d.chunk);
            std::memcpy(cond.data() + (size_t)d.chunk * 256,
                        bn_buffer_.data() + (size_t)d.chunk * 256,
                        (size_t)avail * 256 * sizeof(float));
            for (int f = avail; f < d.block; ++f) {
                std::memcpy(cond.data() + (size_t)(d.chunk + f) * 256,
                            cond.data() + (size_t)(d.chunk + avail - 1) * 256,
                            256 * sizeof(float));
            }
        } else {
            for (int f = 0; f < d.block; ++f) {
                std::memcpy(cond.data() + (size_t)(d.chunk + f) * 256,
                            cond.data() + (size_t)(d.chunk - 1) * 256, 256 * sizeof(float));
            }
        }
        bn_buffer_.erase(bn_buffer_.begin(), bn_buffer_.begin() + (size_t)d.chunk * 256);

        std::vector<float> mel;
        VcStep(cond, &mel);
        std::vector<float> wav;
        DecodeMel(mel, &wav);
        out->insert(out->end(), wav.begin(), wav.end());
    }

    const int rem = (int)(bn_buffer_.size() / 256);
    if (rem > 0) {
        std::vector<float> cond((size_t)need_frames * 256, 0.0f);
        const float* last = bn_buffer_.data() + (size_t)(rem - 1) * 256;
        for (int f = 0; f < need_frames; ++f) {
            std::memcpy(cond.data() + (size_t)f * 256, last, 256 * sizeof(float));
        }
        std::memcpy(cond.data(), bn_buffer_.data(), (size_t)rem * 256 * sizeof(float));
        bn_buffer_.clear();

        std::vector<float> mel;
        VcStep(cond, &mel);
        std::vector<float> wav;
        DecodeMel(mel, &wav);
        out->insert(out->end(), wav.begin(), wav.end());
    }

    if (has_last_wav_) out->insert(out->end(), last_wav_.begin(), last_wav_.end());
}

std::vector<float> StreamingVC::Convert(const std::vector<float>& pcm16k) {
    Reset();
    t_fbank_ = t_asr_ = t_dit_ = t_vocos_ = 0.0;
    asr_calls_ = dit_calls_ = chunks_ = 0;
    std::vector<float> out;
    const size_t step = 2560;
    for (size_t pos = 0; pos < pcm16k.size(); pos += step) {
        const size_t n = std::min(step, pcm16k.size() - pos);
        std::vector<float> part;
        Process(pcm16k.data() + pos, n, &part);
        out.insert(out.end(), part.begin(), part.end());
    }
    std::vector<float> tail;
    Flush(&tail);
    out.insert(out.end(), tail.begin(), tail.end());
    PrintProfile();
    return out;
}

void StreamingVC::PrintProfile() const {
    if (!profile_) return;
    std::cerr << "[profile] chunks=" << chunks_ << " asr_calls=" << asr_calls_
              << " dit_calls=" << dit_calls_ << " fbank=" << t_fbank_
              << "ms asr=" << t_asr_ << "ms dit=" << t_dit_ << "ms vocos=" << t_vocos_
              << "ms total=" << (t_fbank_ + t_asr_ + t_dit_ + t_vocos_) << "ms\n";
}

}  // namespace mvc
