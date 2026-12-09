#pragma once
#include "common.h"
#include <limits>

struct WarpGeometry {
    Matrix inv;
    double xmin, ymin;
    int w, h;
};

namespace warp_geometry {
inline Matrix inverse(const Matrix &h) {
    Matrix a{h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
             h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
             h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
    double det = h[0] * a[0] + h[1] * a[3] + h[2] * a[6];
    if (!std::isfinite(det) || std::abs(det) < 1e-12)
        throw std::runtime_error("Singular homography");
    for (auto &v : a)
        v /= det;
    return a;
}

inline WarpGeometry make(const Image &a, const Image &b, const HomographyResult &model) {
    auto inv = inverse(model.h);
    double xmin = 0, ymin = 0, xmax = a.w - 1, ymax = a.h - 1;
    double sign_min = std::numeric_limits<double>::infinity(), sign_max = -sign_min;
    for (int y : {0, b.h - 1})
        for (int x : {0, b.w - 1}) {
            double z = model.h[6] * x + model.h[7] * y + model.h[8];
            sign_min = std::min(sign_min, z);
            sign_max = std::max(sign_max, z);
            auto q = project(model.h, x, y);
            xmin = std::min(xmin, q[0]);
            ymin = std::min(ymin, q[1]);
            xmax = std::max(xmax, q[0]);
            ymax = std::max(ymax, q[1]);
        }
    if (sign_min <= 0 && sign_max >= 0)
        throw std::runtime_error("Horizon crosses image B");
    xmin = std::floor(xmin);
    ymin = std::floor(ymin);
    xmax = std::ceil(xmax);
    ymax = std::ceil(ymax);
    double width = xmax - xmin + 1, height = ymax - ymin + 1;
    if (!std::isfinite(width * height) || width > 30000 || height > 30000 ||
        width * height > 80000000)
        throw std::runtime_error("Unsafe panorama canvas");
    return {inv, xmin, ymin, int(width), int(height)};
}
} // namespace warp_geometry
