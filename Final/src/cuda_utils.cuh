#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define CUDA_CHECK(operation) check_cuda((operation), #operation)

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) {
        if (count)
            CUDA_CHECK(cudaMalloc(&data_, count * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (data_)
            cudaFree(data_);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *data() const { return data_; }

private:
    T *data_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_{};
};

class CudaTimer {
public:
    template <typename Work>
    double measure(Work work) {
        CUDA_CHECK(cudaEventRecord(begin_.get()));
        work();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(end_.get()));
        CUDA_CHECK(cudaEventSynchronize(end_.get()));
        float elapsed = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin_.get(), end_.get()));
        return elapsed;
    }

private:
    CudaEvent begin_, end_;
};
