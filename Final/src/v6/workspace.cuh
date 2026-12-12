#pragma once
#include "streaming.cuh"
#include <memory>

namespace v6 {

struct Candidate {
    int pixel, level;
    float response;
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

    void prepare_inlier_scan(size_t matches, size_t scan_bytes) {
        device_growths += inlier_indices.reserve(4 * matches);
        device_growths += reprojection_errors.reserve(matches);
        device_growths += scan_storage.reserve(scan_bytes);
    }

    size_t device_bytes() const {
        return dog.bytes() + candidates.bytes() + candidate_count.bytes() + panorama.bytes() +
               inlier_indices.bytes() + reprojection_errors.bytes() + scan_storage.bytes();
    }

    InputStaging staging;
    ReusableDeviceBuffer<float> dog;
    ReusableDeviceBuffer<Candidate> candidates;
    ReusableDeviceBuffer<int> candidate_count;
    ReusableDeviceBuffer<unsigned char> panorama;
    // Four slices for flags, offsets, and the two ordered inlier lists.
    ReusableDeviceBuffer<int> inlier_indices;
    ReusableDeviceBuffer<double> reprojection_errors;
    ReusableDeviceBuffer<unsigned char> scan_storage;
    size_t device_growths = 0;
    double host_panorama_prepare_ms = 0;
};

} // namespace v6
