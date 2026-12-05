#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mvc {

Ort::Env& Env();
Ort::MemoryInfo& CpuMem();

std::unique_ptr<Ort::Session> CreateSession(const std::string& path, int threads, bool cuda,
                                            std::string* err);
std::unique_ptr<Ort::Session> CreateSessionFromMemory(const void* data, size_t size, int threads,
                                                      bool cuda, std::string* err);

Ort::Value FloatTensor(const float* data, size_t count, const std::vector<int64_t>& shape);
Ort::Value FloatScalar(const float* value);
Ort::Value Int64Scalar(const int64_t* value);

std::vector<float> ReadFloat(const Ort::Value& value, std::vector<int64_t>* shape = nullptr);

std::vector<Ort::Value> Run(Ort::Session& session, const std::vector<const char*>& in_names,
                            std::vector<Ort::Value>& in_values,
                            const std::vector<const char*>& out_names);

}  // namespace mvc
