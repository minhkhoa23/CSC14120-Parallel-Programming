#include "pipeline.cuh"
#include "../brief_pattern.h"

namespace v1 {
namespace {
struct OffsetPair {
    int x0, y0, x1, y1;
};

__global__ void brief_descriptors(const float *smooth, int width, const Keypoint *points,
                                  int count, const OffsetPair *pattern, BriefDescriptor *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int x = int(points[i].x), y = int(points[i].y);
    BriefDescriptor descriptor{};
    for (int bit = 0; bit < 256; ++bit) {
        auto p = pattern[bit];
        if (smooth[(y + p.y0) * width + x + p.x0] < smooth[(y + p.y1) * width + x + p.x1])
            descriptor.words[bit / 32] |= uint32_t(1) << (bit % 32);
    }
    out[i] = descriptor;
}
} // namespace

void describe(DeviceImage &a, DeviceImage &b, Execution &execution) {
    if (!a.count && !b.count)
        return;
    std::array<OffsetPair, brief_pattern.size()> offsets;
    for (size_t i = 0; i < offsets.size(); ++i) {
        const auto &p = brief_pattern[i];
        offsets[i] = {p[0], p[1], p[2], p[3]};
    }
    DeviceBuffer<OffsetPair> pattern(offsets.size());
    execution.upload(pattern.data(), offsets.data(), offsets.size());
    execution.kernels(Description, [&] {
        for (auto *image : {&a, &b}) {
            if (image->count)
                brief_descriptors<<<blocks(image->count), block_size>>>(image->gaussian.data(),
                    image->w, image->points.data(), image->count, pattern.data(),
                    image->descriptors.data());
        }
    });
}

} // namespace v1
