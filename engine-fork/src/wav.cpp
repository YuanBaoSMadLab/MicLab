#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>

namespace mvc {

namespace {

uint16_t Rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t Rd32(const uint8_t* p) {
    return (uint32_t)(p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24));
}
void Wr16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back((uint8_t)(v & 0xff));
    b.push_back((uint8_t)((v >> 8) & 0xff));
}
void Wr32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)((v >> (8 * i)) & 0xff));
}

}  // namespace

bool ReadWav(const std::string& path, Audio* out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    if (buf.size() < 12 || std::memcmp(buf.data(), "RIFF", 4) != 0 ||
        std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        if (err) *err = "not a RIFF/WAVE file";
        return false;
    }

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    const uint8_t* data = nullptr;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        char id[5] = {0};
        std::memcpy(id, buf.data() + pos, 4);
        uint32_t sz = Rd32(buf.data() + pos + 4);
        pos += 8;
        if (pos + sz > buf.size()) sz = (uint32_t)(buf.size() - pos);
        if (std::strcmp(id, "fmt ") == 0 && sz >= 16) {
            format = Rd16(buf.data() + pos);
            channels = Rd16(buf.data() + pos + 2);
            sample_rate = Rd32(buf.data() + pos + 4);
            bits = Rd16(buf.data() + pos + 14);
            if (format == 0xFFFE && sz >= 40) format = Rd16(buf.data() + pos + 24);
        } else if (std::strcmp(id, "data") == 0) {
            data = buf.data() + pos;
            data_size = sz;
        }
        pos += sz + (sz & 1u);
    }

    if (!data || channels == 0 || sample_rate == 0) {
        if (err) *err = "missing fmt/data chunk";
        return false;
    }
    if (!((format == 1 && (bits == 16 || bits == 24 || bits == 32)) ||
          (format == 3 && bits == 32))) {
        if (err) *err = "unsupported WAV format " + std::to_string(format) + "/" +
                        std::to_string(bits) + "-bit";
        return false;
    }

    const size_t bytes_per_sample = bits / 8;
    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t frames = data_size / frame_bytes;
    out->sample_rate = (int)sample_rate;
    out->samples.assign(frames, 0.0f);

    for (size_t i = 0; i < frames; ++i) {
        double acc = 0.0;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = data + i * frame_bytes + c * bytes_per_sample;
            double v = 0.0;
            if (format == 3) {
                float fv;
                std::memcpy(&fv, p, 4);
                v = fv;
            } else if (bits == 16) {
                int16_t s;
                std::memcpy(&s, p, 2);
                v = s / 32768.0;
            } else if (bits == 24) {
                int32_t s = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (s & 0x800000) s |= (int32_t)0xFF000000;
                v = s / 8388608.0;
            } else {
                int32_t s;
                std::memcpy(&s, p, 4);
                v = s / 2147483648.0;
            }
            acc += v;
        }
        out->samples[i] = (float)(acc / channels);
    }
    return true;
}

bool WriteWav16(const std::string& path, const float* samples, size_t count, int sample_rate,
                std::string* err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot write " + path;
        return false;
    }
    std::vector<uint8_t> h;
    h.reserve(44);
    h.insert(h.end(), {'R', 'I', 'F', 'F'});
    Wr32(h, (uint32_t)(36 + count * 2));
    h.insert(h.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    Wr32(h, 16);
    Wr16(h, 1);
    Wr16(h, 1);
    Wr32(h, (uint32_t)sample_rate);
    Wr32(h, (uint32_t)(sample_rate * 2));
    Wr16(h, 2);
    Wr16(h, 16);
    h.insert(h.end(), {'d', 'a', 't', 'a'});
    Wr32(h, (uint32_t)(count * 2));
    f.write((const char*)h.data(), (std::streamsize)h.size());
    std::vector<int16_t> pcm(count);
    for (size_t i = 0; i < count; ++i) {
        float v = std::clamp(samples[i], -1.0f, 1.0f);
        pcm[i] = (int16_t)std::lround(v * 32767.0f);
    }
    f.write((const char*)pcm.data(), (std::streamsize)(pcm.size() * sizeof(int16_t)));
    return (bool)f;
}

std::vector<float> Resample(const std::vector<float>& input, int from_rate, int to_rate) {
    if (from_rate == to_rate || input.empty()) return input;
    const double ratio = (double)to_rate / (double)from_rate;
    const size_t out_len = (size_t)std::llround((double)input.size() * ratio);
    std::vector<float> out(out_len, 0.0f);

    constexpr int kHalfTaps = 16;
    const double cutoff = 0.5 * std::min(1.0, ratio) * 0.94;
    const double window_scale = (double)kHalfTaps;

    for (size_t i = 0; i < out_len; ++i) {
        const double t = (double)i / ratio;
        const long long base = (long long)std::floor(t);
        double acc = 0.0, wsum = 0.0;
        for (int k = -kHalfTaps; k < kHalfTaps; ++k) {
            const long long idx = base + k;
            if (idx < 0 || idx >= (long long)input.size()) continue;
            const double x = t - (double)idx;
            if (std::abs(x) >= window_scale) continue;
            const double sinc =
                std::abs(x) < 1e-9 ? 2.0 * cutoff
                                   : std::sin(std::numbers::pi * x * 2.0 * cutoff) /
                                         (std::numbers::pi * x);
            const double w = 0.5 + 0.5 * std::cos(std::numbers::pi * x / window_scale);
            const double weight = sinc * w;
            acc += (double)input[(size_t)idx] * weight;
            wsum += weight;
        }
        out[i] = (float)(wsum != 0.0 ? acc / wsum : 0.0);
    }
    return out;
}

}  // namespace mvc
