#include "pipeline.cuh"
#include "../gaussian.h"
#include "../v4/streaming.cuh"
#include <cstring>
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

void launch_preprocess(DeviceImage &out, float *gray, float *temp, const GaussianFilters &filters,
                       cudaStream_t stream = nullptr) {
    const dim3 block(tile_width, tile_height);
    const int tiles_x = (out.w + tile_width - 1) / tile_width;
    const int tiles_y = (out.h + tile_height - 1) / tile_height;
    const int grid = tiles_x * tiles_y;
    rgb_to_gray<<<blocks(out.pixels), block_size, 0, stream>>>(out.rgb.data(), gray, out.pixels);
    for (int level = 0; level < gaussian_levels; ++level) {
        const int radius = filters.radius(level);
        const int offset = filters.offsets[level];
        const size_t horizontal_bytes = (tile_width + 2 * radius) * tile_height * sizeof(float);
        const size_t vertical_bytes = tile_width * (tile_height + 2 * radius) * sizeof(float);
        gaussian_pass_tiled<true><<<grid, block, horizontal_bytes, stream>>>(gray, temp,
            out.w, out.h, tiles_x, offset, radius);
        gaussian_pass_tiled<false><<<grid, block, vertical_bytes, stream>>>(temp,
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

struct InputEvents {
    CudaEvent start, uploaded, finished;
};

void enqueue_preprocess(const Image &image, unsigned char *pinned, DeviceImage &out,
                        float *gray, float *temp, const GaussianFilters &filters,
                        cudaStream_t stream, const InputEvents &events) {
    std::memcpy(pinned, image.rgb.data(), image.rgb.size());
    CUDA_CHECK(cudaEventRecord(events.start.get(), stream));
    CUDA_CHECK(cudaMemcpyAsync(out.rgb.data(), pinned, image.rgb.size(), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaEventRecord(events.uploaded.get(), stream));
    launch_preprocess(out, gray, temp, filters, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events.finished.get(), stream));
}

double elapsed(const CudaEvent &start, const CudaEvent &end) {
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), end.get()));
    return ms;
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

void preprocess_streamed(const Image &a, const Image &b, DeviceImage &left, DeviceImage &right,
                         Execution &execution, v4::InputStaging &staging) {
    if (!staging.fits(a.rgb.size(), b.rgb.size()))
        throw std::invalid_argument("V4 pinned buffers are too small for the input images");
    const auto &filters = gaussian_filters();
    DeviceBuffer<float> left_gray(left.pixels), left_temp(left.pixels);
    DeviceBuffer<float> right_gray(right.pixels), right_temp(right.pixels);
    const InputEvents left_events, right_events;
    const auto left_stream = staging.left_stream.get(), right_stream = staging.right_stream.get();
    const std::lock_guard lock(weights_mutex);
    execution.upload_constant(constant_weights, filters.weights.data(), filters.weights.size());

    try {
        enqueue_preprocess(a, staging.left(), left, left_gray.data(), left_temp.data(), filters,
                           left_stream, left_events);
        // The right upload can start as soon as the left upload frees the H2D engine.
        CUDA_CHECK(cudaStreamWaitEvent(right_stream, left_events.uploaded.get(), 0));
        enqueue_preprocess(b, staging.right(), right, right_gray.data(), right_temp.data(),
                           filters, right_stream, right_events);
        CUDA_CHECK(cudaEventSynchronize(left_events.finished.get()));
        CUDA_CHECK(cudaEventSynchronize(right_events.finished.get()));
    } catch (...) {
        // Drain outstanding work before releasing the inputs, scratch buffers and weights.
        cudaStreamSynchronize(left_stream);
        cudaStreamSynchronize(right_stream);
        throw;
    }

    const double copies = elapsed(left_events.start, left_events.uploaded) +
                          elapsed(right_events.start, right_events.uploaded);
    const double kernels = elapsed(left_events.uploaded, left_events.finished) +
                           elapsed(right_events.uploaded, right_events.finished);
    const double span = std::max(elapsed(left_events.start, left_events.finished),
                                 elapsed(left_events.start, right_events.finished));
    execution.streamed_preprocess(kernels, copies, span);
}

} // namespace v3
