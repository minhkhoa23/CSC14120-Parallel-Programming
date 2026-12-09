#include "pipeline.cuh"
#include "../versions.h"
#include <limits>

namespace {
void validate_image(const Image &image) {
    if (image.w < 3 || image.h < 3 ||
        size_t(image.w) * image.h > std::numeric_limits<int>::max() / 5 ||
        image.rgb.size() != size_t(image.w) * image.h * 3)
        throw std::runtime_error("Invalid image dimensions");
}

PipelineResult run_cuda(const Image &a, const Image &b, const Params &p,
                        v1::ModelSelection selection) {
    validate_image(a);
    validate_image(b);
    if (p.max_keypoints < 0 || p.iterations < 1)
        throw std::runtime_error("Invalid CUDA pipeline parameters");

    PipelineResult result;
    v1::Execution execution(result);
    v1::DeviceImage left(a, p), right(b, p);
    v1::preprocess(a, left, execution);
    v1::preprocess(b, right, execution);
    v1::detect(left, p, execution);
    v1::detect(right, p, execution);
    v1::describe(left, right, execution);

    DeviceBuffer<Match> matches(left.count);
    result.matches = v1::match(left, right, matches.data(), p, execution);
    result.model = v1::homography(left, right, matches.data(), result.matches, p, execution, selection);
    result.panorama = v1::warp_blend(a, b, left, right, result.model, execution);
    result.points_a = left.count;
    result.points_b = right.count;
    return result;
}
} // namespace

PipelineResult run_v1(const Image &a, const Image &b, const Params &p) {
    return run_cuda(a, b, p, v1::ModelSelection::AllHypotheses);
}

PipelineResult run_v2(const Image &a, const Image &b, const Params &p) {
    return run_cuda(a, b, p, v1::ModelSelection::BlockWinners);
}

std::string gpu_name_v1() {
    int device;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    return properties.name;
}
