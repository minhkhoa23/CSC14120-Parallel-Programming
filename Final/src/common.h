#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct Image {
    int w = 0, h = 0;
    std::vector<unsigned char> rgb;
    std::array<double, 2> origin{};
};
struct Params {
    int max_keypoints = 4000, iterations = 10000;
    double contrast = 0.03, ratio = 0.8, reprojection = 3;
    unsigned seed = 21;
    bool profile_ransac = false;
};
struct Keypoint {
    double x, y;
    int level;
    double response;
};
using Matrix = std::array<double, 9>;
struct Match {
    int a, b, distance;
};
struct HomographyResult {
    Matrix h{};
    std::vector<int> inliers;
    double error = 0;
};
struct PipelineResult {
    Image panorama;
    HomographyResult model;
    std::array<double, 6> ms{};
    int points_a = 0, points_b = 0, matches = 0;
    double h2d_ms = 0, d2h_ms = 0;
    std::array<double, 4> ransac_profile_ms{};
    double image_h2d_ms = 0, input_preprocess_span_ms = 0;
};




Image read_image(const std::string &path);
void write_image(const std::string &path, const Image &image);

/// Chiếu điểm từ B sang A; loại điểm có mẫu số gần 0.
inline std::array<double, 2> project(const Matrix &h, double x, double y) {
    double z = h[6] * x + h[7] * y + h[8];
    if (!std::isfinite(z) || std::abs(z) < 1e-10)
        throw std::runtime_error("projective horizon");
    return {(h[0] * x + h[1] * y + h[2]) / z, (h[3] * x + h[4] * y + h[5]) / z};
}
