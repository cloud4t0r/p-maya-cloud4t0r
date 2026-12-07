// src/ergo/ergo_gpu.cpp - the stub used by maya-ergo-cpu (no GPU).  The HIP build
// implements the same class in ergo_gpu_device.cu.
#include "ergo_gpu.hpp"

#if !defined(MAYA_ERGO_GPU)
namespace ergo {

struct GpuExperts::Impl {};

bool GpuExperts::init(int, int, double, int, std::string& err) {
    err = "built without a GPU backend";
    return false;
}
bool GpuExperts::on() const { return false; }
bool GpuExperts::run(int, int, const uint8_t*, const uint8_t*, size_t, size_t, const float*, float*) { return false; }
bool GpuExperts::run_group(int, const Expert*, int, const float*, float*) { return false; }
bool GpuExperts::pin(int, int, const uint8_t*, const uint8_t*, size_t, size_t) { return false; }
void GpuExperts::close() { delete p; p = nullptr; }

}  // namespace ergo
#endif
