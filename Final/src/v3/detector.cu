#include "pipeline.cuh"

namespace v3 {
namespace {
struct Candidate {
    int pixel, level;
    float response;
};

__global__ void differences_of_gaussians(const float *gaussian, float *dog, int pixels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4 * pixels)
        dog[i] = gaussian[i + pixels] - gaussian[i];
}

__global__ void reset_candidate_count(int *count) { *count = 0; }

__global__ void find_extrema(const float *dog, int w, int h, double contrast,
                             Candidate *candidates, int *count) {
    int pixels = w * h, index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 2 * pixels)
        return;
    int i = index % pixels, level = index / pixels + 1;
    int x = i % w, y = i / w;
    if (x < 15 || y < 15 || x >= w - 15 || y >= h - 15)
        return;
    const float *d = dog + level * pixels;
    float v = d[i], response = fabsf(v);
    if (response < contrast)
        return;
    bool maximum = true, minimum = true;
    for (int ds = -1; ds <= 1; ++ds)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (!ds && !dy && !dx)
                    continue;
                float neighbor = d[i + ds * pixels + dy * w + dx];
                maximum = maximum && v > neighbor;
                minimum = minimum && v < neighbor;
            }
    if (!maximum && !minimum)
        return;
    double xx = d[i - 1] + d[i + 1] - 2 * v, yy = d[i - w] + d[i + w] - 2 * v;
    double xy = (d[i + w + 1] - d[i + w - 1] - d[i - w + 1] + d[i - w - 1]) * 0.25;
    double det = xx * yy - xy * xy, trace = xx + yy;
    if (det <= 0 || trace * trace / det >= 12.1)
        return;
    candidates[atomicAdd(count, 1)] = {i, level, response};
}
} // namespace

void detect(DeviceImage &image, const Params &p, Execution &execution) {
    DeviceBuffer<float> dog(4 * size_t(image.pixels));
    DeviceBuffer<Candidate> candidates(2 * size_t(image.pixels));
    DeviceBuffer<int> device_count(1);
    execution.kernels(Detection, [&] {
        differences_of_gaussians<<<blocks(4 * size_t(image.pixels)), block_size>>>(
            image.gaussian.data(), dog.data(), image.pixels);
        reset_candidate_count<<<1, 1>>>(device_count.data());
        find_extrema<<<blocks(2 * size_t(image.pixels)), block_size>>>(dog.data(), image.w,
            image.h, p.contrast, candidates.data(), device_count.data());
    });
    int count = 0;
    execution.download(&count, device_count.data(), 1);
    std::vector<Candidate> host_candidates(count);
    execution.download(host_candidates.data(), candidates.data(), host_candidates.size());
    // Same order as V0: descending response, then y, x and scale.
    std::sort(host_candidates.begin(), host_candidates.end(), [](const Candidate &a, const Candidate &b) {
        if (a.response != b.response)
            return a.response > b.response;
        if (a.pixel != b.pixel)
            return a.pixel < b.pixel;
        return a.level < b.level;
    });
    image.count = std::min(count, p.max_keypoints);
    std::vector<Keypoint> keypoints(image.count);
    for (int i = 0; i < image.count; ++i) {
        const auto &point = host_candidates[i];
        keypoints[i] = {double(point.pixel % image.w), double(point.pixel / image.w),
                        point.level, point.response};
    }
    execution.upload(image.points.data(), keypoints.data(), keypoints.size());
}

} // namespace v3
