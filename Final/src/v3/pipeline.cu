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
} // namespace

PipelineResult run_v3(const Image &a, const Image &b, const Params &p) {
    validate_image(a);
    validate_image(b);
    if (p.max_keypoints < 0 || p.iterations < 1)
        throw std::runtime_error("Invalid CUDA pipeline parameters");

    PipelineResult result;
    v3::Execution execution(result);
    v3::DeviceImage left(a, p), right(b, p);
    v3::preprocess(a, b, left, right, execution);
    v3::detect(left, p, execution);
    v3::detect(right, p, execution);
    v3::describe(left, right, execution);

    DeviceBuffer<Match> matches(left.count);
    result.matches = v3::match(left, right, matches.data(), p, execution);
    result.model = v3::homography(left, right, matches.data(), result.matches, p, execution);
    result.panorama = v3::warp_blend(a, b, left, right, result.model, execution);
    result.points_a = left.count;
    result.points_b = right.count;
    return result;
}
