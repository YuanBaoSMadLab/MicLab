// DirectML builds do not use the CUDA Graph fast paths. This stub keeps the
// same class ABI so voice.cpp/models.cpp can be compiled without the CUDA
// runtime and without linking cuda_graph.cpp (which targets a newer ORT API).
#include "cuda_graph.h"

#include <utility>

namespace mvc {

struct CudaGraphVocos::Impl {};
struct CudaGraphAsr::Impl {};
struct CudaGraphDit::Impl {};

CudaGraphVocos::CudaGraphVocos(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphVocos::~CudaGraphVocos() = default;
std::unique_ptr<CudaGraphVocos> CudaGraphVocos::Create(const std::string&, int, int,
                                                       std::string* err) {
    if (err) *err = "CUDA graph disabled in DirectML build";
    return nullptr;
}
std::vector<float> CudaGraphVocos::Run(const std::vector<float>&, int) { return {}; }

CudaGraphAsr::CudaGraphAsr(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphAsr::~CudaGraphAsr() = default;
std::unique_ptr<CudaGraphAsr> CudaGraphAsr::Create(const std::string&, int, int, int,
                                                   std::string* err) {
    if (err) *err = "CUDA graph disabled in DirectML build";
    return nullptr;
}
bool CudaGraphAsr::Run(const float*, const std::vector<float>&, const std::vector<float>&,
                       int64_t, std::vector<float>*, std::vector<float>*,
                       std::vector<float>*) {
    return false;
}

CudaGraphDit::CudaGraphDit(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaGraphDit::~CudaGraphDit() = default;
std::unique_ptr<CudaGraphDit> CudaGraphDit::Create(const std::string&, int, int, int, int, int,
                                                   int, std::string* err) {
    if (err) *err = "CUDA graph disabled in DirectML build";
    return nullptr;
}
std::unique_ptr<CudaGraphDit> CudaGraphDit::CreateFromMemory(const void*, size_t, int, int, int,
                                                             int, int, int, std::string* err) {
    if (err) *err = "CUDA graph disabled in DirectML build";
    return nullptr;
}
bool CudaGraphDit::Run(const std::vector<float>&, float, float, const std::vector<float>&,
                       const std::vector<float>&, const std::vector<float>&,
                       const std::vector<float>&, const std::array<std::vector<float>, 8>&,
                       int64_t, std::vector<float>*,
                       std::array<std::vector<float>, 8>*) {
    return false;
}

}  // namespace mvc
