#include "pipeline.cuh"
#include "../gaussian.h"
#include <mutex>

namespace v3 {
namespace {
constexpr int gaussian_levels = 5;
constexpr int tile_width = 32;
constexpr int tile_height = 8;
constexpr int weight_capacity = 128;
__constant__ float constant_weights[weight_capacity];
std::mutex weights_mutex;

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

const GaussianFilters &gaussian_filters() {
    static const GaussianFilters filters;
    if (filters.weights.size() > weight_capacity)
        throw std::runtime_error("Gaussian filters exceed constant-memory capacity");
    return filters;
}

__global__ void rgb_to_gray(const unsigned char *rgb, float *gray, int pixels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels)
        gray[i] = (0.299f * rgb[3 * size_t(i)] + 0.587f * rgb[3 * size_t(i) + 1] +
                   0.114f * rgb[3 * size_t(i) + 2]) / 255;
}

template <bool horizontal>
__global__ void gaussian_pass_tiled(const float *in, float *out, int w, int h,
                                    int tiles_x, int weight_offset, int radius) {
    extern __shared__ float pixels[];
    const int origin_x = (blockIdx.x % tiles_x) * tile_width;
    const int origin_y = (blockIdx.x / tiles_x) * tile_height;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int pitch = tile_width + (horizontal ? 2 * radius : 0);
    const int rows = tile_height + (horizontal ? 0 : 2 * radius);

    // Threads in an incomplete tile also load clamped pixels before the block barrier.
    for (int row = ty; row < rows; row += tile_height) {
        const int y = max(0, min(origin_y + row - (horizontal ? 0 : radius), h - 1));
        for (int col = tx; col < pitch; col += tile_width) {
            const int x = max(0, min(origin_x + col - (horizontal ? radius : 0), w - 1));
            pixels[row * pitch + col] = in[y * w + x];
        }
    }
    __syncthreads();

    const int x = origin_x + tx, y = origin_y + ty;
    if (x >= w || y >= h)
        return;
    const int base = ty * pitch + tx;
    const int stride = horizontal ? 1 : pitch;
    float value = 0;
    for (int tap = 0; tap <= 2 * radius; ++tap)
        value += constant_weights[weight_offset + tap] * pixels[base + tap * stride];
    out[y * w + x] = value;
}

void launch_preprocess(DeviceImage &out, float *gray, float *temp, const GaussianFilters &filters) {
    const dim3 block(tile_width, tile_height);
    const int tiles_x = (out.w + tile_width - 1) / tile_width;
    const int tiles_y = (out.h + tile_height - 1) / tile_height;
    const int grid = tiles_x * tiles_y;
    rgb_to_gray<<<blocks(out.pixels), block_size>>>(out.rgb.data(), gray, out.pixels);
    for (int level = 0; level < gaussian_levels; ++level) {
        const int radius = filters.radius(level);
        const int offset = filters.offsets[level];
        const size_t horizontal_bytes = (tile_width + 2 * radius) * tile_height * sizeof(float);
        const size_t vertical_bytes = tile_width * (tile_height + 2 * radius) * sizeof(float);
        gaussian_pass_tiled<true><<<grid, block, horizontal_bytes>>>(gray, temp,
            out.w, out.h, tiles_x, offset, radius);
        gaussian_pass_tiled<false><<<grid, block, vertical_bytes>>>(temp,
            out.gaussian.data() + size_t(level) * out.pixels, out.w, out.h, tiles_x, offset, radius);
    }
}

void preprocess_tiled_image(const Image &image, DeviceImage &out, Execution &execution,
                            const GaussianFilters &filters) {
    DeviceBuffer<float> gray(out.pixels), temp(out.pixels);
    execution.upload(out.rgb.data(), image.rgb.data(), image.rgb.size());
    execution.kernels(Preprocess, [&] {
        launch_preprocess(out, gray.data(), temp.data(), filters);
    });
}

} // namespace

void preprocess(const Image &a, const Image &b, DeviceImage &left, DeviceImage &right,
                Execution &execution) {
    const auto &filters = gaussian_filters();
    // Hold the symbol stable until both images have finished reading it.
    const std::lock_guard lock(weights_mutex);
    execution.upload_constant(constant_weights, filters.weights.data(), filters.weights.size());
    preprocess_tiled_image(a, left, execution, filters);
    preprocess_tiled_image(b, right, execution, filters);
}

} // namespace v3
