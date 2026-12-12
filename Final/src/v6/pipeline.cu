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

PipelineResult run_v6(const Image &a, const Image &b, const Params &p,
                      v6::Workspace &workspace, Image panorama) {
    validate_image(a);
    validate_image(b);
    if (p.max_keypoints < 0 || p.iterations < 1)
        throw std::runtime_error("Invalid CUDA pipeline parameters");

    PipelineResult result;
    v6::Execution execution(result);
    v6::DeviceImage left(a, p), right(b, p);
    v6::preprocess_streamed(a, b, left, right, execution, workspace.staging);
    workspace.prepare_detection(std::max(left.pixels, right.pixels));
    v6::detect(left, p, execution, workspace);
    v6::detect(right, p, execution, workspace);
    v6::describe(left, right, execution);

    DeviceBuffer<Match> matches(left.count);
    result.matches = v6::match(left, right, matches.data(), p, execution);
    result.model = v6::homography(left, right, matches.data(), result.matches, p, execution, workspace);
    result.panorama = v6::warp_blend(a, b, left, right, result.model, execution,
                                    workspace, std::move(panorama));
    result.points_a = left.count;
    result.points_b = right.count;
    return result;
}
