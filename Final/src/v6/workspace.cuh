#pragma once
#include "streaming.cuh"
#include <cstdint>
#include <memory>

namespace v6 {

struct Candidate {
    int pixel, level;
    float response;
};

struct RansacWork {
    size_t seed_hypotheses = 0;
    size_t seed_best_inliers = 0;
    size_t fitted_hypotheses = 0;
    size_t rejected_hypotheses = 0;
    std::uint64_t full_match_checks = 0;
    std::uint64_t executed_match_checks = 0;
};

template <typename T>
class ReusableDeviceBuffer {
public:
    bool reserve(size_t count) {
        if (count <= capacity_)
            return false;
        // These scratch buffers have no pending users when the required size grows.
        buffer_.reset();
        capacity_ = 0;
        buffer_ = std::make_unique<DeviceBuffer<T>>(count);
        capacity_ = count;
        return true;
    }

    T *data() const { return buffer_->data(); }
    size_t bytes() const { return capacity_ * sizeof(T); }

private:
    std::unique_ptr<DeviceBuffer<T>> buffer_;
    size_t capacity_ = 0;
};

struct Workspace {
    Workspace(size_t left_bytes, size_t right_bytes) : staging(left_bytes, right_bytes) {}

    void prepare_detection(size_t pixels) {
        device_growths += dog.reserve(4 * pixels);
        device_growths += candidates.reserve(2 * pixels);
        device_growths += candidate_count.reserve(1);
    }

    void prepare_panorama(size_t bytes) {
        device_growths += panorama.reserve(bytes);
    }

    size_t device_bytes() const {
        return dog.bytes() + candidates.bytes() + candidate_count.bytes() + panorama.bytes();
    }

    InputStaging staging;
    ReusableDeviceBuffer<float> dog;
    ReusableDeviceBuffer<Candidate> candidates;
    ReusableDeviceBuffer<int> candidate_count;
    ReusableDeviceBuffer<unsigned char> panorama;
    RansacWork ransac_work;
    size_t device_growths = 0;
    double host_panorama_prepare_ms = 0;
};

} // namespace v6
