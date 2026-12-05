#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mvc {

struct Audio {
    int sample_rate = 16000;
    std::vector<float> samples;  // mono, float32, [-1, 1]
};

bool ReadWav(const std::string& path, Audio* out, std::string* err);
bool WriteWav16(const std::string& path, const float* samples, size_t count, int sample_rate,
                std::string* err);

// Windowed-sinc resampler. Mono only. Good enough for 16k <-> 44.1k/48k.
std::vector<float> Resample(const std::vector<float>& input, int from_rate, int to_rate);

}  // namespace mvc
