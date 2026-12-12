#pragma once
#include "../cuda_utils.cuh"

namespace v6 {

class Stream {
public:
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;

    cudaStream_t get() const { return stream_; }

private:
    cudaStream_t stream_{};
};

class InputStaging {
public:
    InputStaging(size_t left_bytes, size_t right_bytes)
        : left_bytes_(left_bytes), right_bytes_(right_bytes) {
        CUDA_CHECK(cudaMallocHost(&data_, left_bytes_ + right_bytes_));
    }
    ~InputStaging() { cudaFreeHost(data_); }
    InputStaging(const InputStaging &) = delete;
    InputStaging &operator=(const InputStaging &) = delete;

    bool fits(size_t left_bytes, size_t right_bytes) const {
        return left_bytes <= left_bytes_ && right_bytes <= right_bytes_;
    }
    unsigned char *left() const { return static_cast<unsigned char *>(data_); }
    unsigned char *right() const { return left() + left_bytes_; }

    Stream left_stream, right_stream;

private:
    size_t left_bytes_, right_bytes_;
    void *data_ = nullptr;
};

} // namespace v6
