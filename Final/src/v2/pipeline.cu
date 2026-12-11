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

PipelineResult run_v2(const Image &a, const Image &b, const Params &p) {
    validate_image(a);
    validate_image(b);
    if (p.max_keypoints < 0 || p.iterations < 1)
        throw std::runtime_error("Invalid CUDA pipeline parameters");

    PipelineResult result;
    v2::Execution execution(result);
    v2::DeviceImage left(a, p), right(b, p);
    v2::preprocess(a, left, execution);
    v2::preprocess(b, right, execution);
    v2::detect(left, p, execution);
    v2::detect(right, p, execution);
    v2::describe(left, right, execution);

    DeviceBuffer<Match> matches(left.count);
    result.matches = v2::match(left, right, matches.data(), p, execution);
    result.model = v2::homography(left, right, matches.data(), result.matches, p, execution);
    result.panorama = v2::warp_blend(a, b, left, right, result.model, execution);
    result.points_a = left.count;
    result.points_b = right.count;
    return result;
}
