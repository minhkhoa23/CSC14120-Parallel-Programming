#include "pipeline.cuh"
#include "../gaussian.h"

namespace v2 {
namespace {
constexpr int gaussian_levels = 5;
struct GaussianFilters {
    std::vector<float> weights;
    int offsets[gaussian_levels + 1]{};

    GaussianFilters() {
        for (int level = 0; level < gaussian_levels; ++level) {
            auto filter = gaussian_weights(level);
            weights.insert(weights.end(), filter.begin(), filter.end());
            offsets[level + 1] = int(weights.size());
        }
    }

    int radius(int level) const { return (offsets[level + 1] - offsets[level]) / 2; }
};

__global__ void rgb_to_gray(const unsigned char *rgb, float *gray, int pixels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels)
        gray[i] = (0.299f * rgb[3 * size_t(i)] + 0.587f * rgb[3 * size_t(i) + 1] +
                   0.114f * rgb[3 * size_t(i) + 2]) / 255;
}

template <bool horizontal>
__global__ void gaussian_pass(const float *in, float *out, int w, int h,
                              const float *weights, int radius) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h)
        return;
    int x = i % w, y = i / w;
    float value = 0;
    for (int k = -radius; k <= radius; ++k) {
        int sx = horizontal ? max(0, min(x + k, w - 1)) : x;
        int sy = horizontal ? y : max(0, min(y + k, h - 1));
        value += weights[k + radius] * in[sy * w + sx];
    }
    out[i] = value;
}

} // namespace

void preprocess(const Image &image, DeviceImage &out, Execution &execution) {
    const GaussianFilters filters;
    DeviceBuffer<float> device_weights(filters.weights.size()), gray(out.pixels), temp(out.pixels);
    execution.upload(out.rgb.data(), image.rgb.data(), image.rgb.size());
    execution.upload(device_weights.data(), filters.weights.data(), filters.weights.size());
    int grid = blocks(out.pixels);
    execution.kernels(Preprocess, [&] {
        rgb_to_gray<<<grid, block_size>>>(out.rgb.data(), gray.data(), out.pixels);
        for (int level = 0; level < gaussian_levels; ++level) {
            int radius = filters.radius(level);
            auto filter = device_weights.data() + filters.offsets[level];
            gaussian_pass<true><<<grid, block_size>>>(gray.data(), temp.data(), out.w, out.h,
                                                      filter, radius);
            gaussian_pass<false><<<grid, block_size>>>(temp.data(),
                out.gaussian.data() + size_t(level) * out.pixels, out.w, out.h, filter, radius);
        }
    });
}

} // namespace v2
