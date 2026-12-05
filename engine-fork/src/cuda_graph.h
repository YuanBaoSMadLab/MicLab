#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace mvc {

// Fixed-shape Vocos runner using CUDA EP + IO binding + CUDA Graph.
class CudaGraphVocos {
  public:
    static std::unique_ptr<CudaGraphVocos> Create(const std::string& model_path,
                                                  int max_frames, int threads,
                                                  std::string* err);
    ~CudaGraphVocos();
    std::vector<float> Run(const std::vector<float>& mel, int frames);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaGraphVocos(std::unique_ptr<Impl> impl);
};

// Fixed-shape ASR runner (xs/att_cache/cnn_cache -> bn/new caches).
class CudaGraphAsr {
  public:
    static std::unique_ptr<CudaGraphAsr> Create(const std::string& model_path,
                                                int threads, int window, int cache_len,
                                                std::string* err);
    ~CudaGraphAsr();
    bool Run(const float* xs, const std::vector<float>& att_cache,
             const std::vector<float>& cnn_cache, int64_t offset,
             std::vector<float>* bn, std::vector<float>* new_att,
             std::vector<float>* new_cnn);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaGraphAsr(std::unique_ptr<Impl> impl);
};

// Fixed-shape steady-state DiT step (full 36/36/24/24 caches).
class CudaGraphDit {
  public:
    static std::unique_ptr<CudaGraphDit> Create(const std::string& model_path,
                                                int threads, int frames, int c0, int c1,
                                                int c2, int c3, std::string* err);
    static std::unique_ptr<CudaGraphDit> CreateFromMemory(const void* data, size_t size,
                                                          int threads, int frames, int c0,
                                                          int c1, int c2, int c3,
                                                          std::string* err);
    ~CudaGraphDit();
    bool Run(const std::vector<float>& x, float t, float r, const std::vector<float>& cond,
             const std::vector<float>& spks, const std::vector<float>& k_mem,
             const std::vector<float>& v_mem, const std::array<std::vector<float>, 8>& caches,
             int64_t offset, std::vector<float>* u,
             std::array<std::vector<float>, 8>* new_caches);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaGraphDit(std::unique_ptr<Impl> impl);
};

}  // namespace mvc
