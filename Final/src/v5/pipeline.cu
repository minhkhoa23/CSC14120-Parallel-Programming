#include "pipeline.cuh"
#include "workspace.cuh"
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

PipelineResult run_v5(const Image &a, const Image &b, const Params &p,
                      v5::Workspace &workspace, Image panorama) {
    validate_image(a);
    validate_image(b);
    if (p.max_keypoints < 0 || p.iterations < 1)
        throw std::runtime_error("Invalid CUDA pipeline parameters");

    PipelineResult result;
    v5::Execution execution(result);
    v5::DeviceImage left(a, p), right(b, p);
    v5::preprocess_streamed(a, b, left, right, execution, workspace.staging);
    workspace.prepare_detection(std::max(left.pixels, right.pixels));
    v5::detect(left, p, execution, workspace);
    v5::detect(right, p, execution, workspace);
    v5::describe(left, right, execution);

    DeviceBuffer<Match> matches(left.count);
    result.matches = v5::match(left, right, matches.data(), p, execution);
    result.model = v5::homography(left, right, matches.data(), result.matches, p, execution);
    result.panorama = v5::warp_blend(a, b, left, right, result.model, execution,
                                    workspace, std::move(panorama));
    result.points_a = left.count;
    result.points_b = right.count;
    return result;
}
