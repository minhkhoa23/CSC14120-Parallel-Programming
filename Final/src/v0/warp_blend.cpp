// Tham khảo inverse warping và feather blending: ParaPano/stitcher.cpp (MIT).
#include "pipeline.h"
#include "../warp_geometry.h"
namespace {
double sample(const Image &image, double x, double y, std::array<double, 3> &color) {
    if (x < 0 || y < 0 || x > image.w - 1 || y > image.h - 1)
        return 0;
    int x0 = int(x), y0 = int(y), x1 = std::min(x0 + 1, image.w - 1),
        y1 = std::min(y0 + 1, image.h - 1);
    double dx = x - x0, dy = y - y0;
    for (int c = 0; c < 3; ++c)
        color[c] = (1 - dy) * ((1 - dx) * image.rgb[3 * (y0 * image.w + x0) + c] +
                               dx * image.rgb[3 * (y0 * image.w + x1) + c]) +
                   dy * ((1 - dx) * image.rgb[3 * (y1 * image.w + x0) + c] +
                         dx * image.rgb[3 * (y1 * image.w + x1) + c]);
    return 1 + std::min({x, y, image.w - 1 - x, image.h - 1 - y});
}
} // namespace
Image warp_blend_v0(const Image &a, const Image &b, const HomographyResult &model, const Params &) {
    auto [inv, xmin, ymin, width, height] = warp_geometry::make(a, b, model);
    Image out{width, height, std::vector<unsigned char>(size_t(width) * height * 3)};
    out.origin = {xmin, ymin};
    for (int y = 0; y < out.h; ++y)
        for (int x = 0; x < out.w; ++x) {
            double ax = x + xmin, ay = y + ymin;
            std::array<double, 3> ca{}, cb{};
            double wa = sample(a, ax, ay, ca), wb = 0;
            try {
                auto q = project(inv, ax, ay);
                wb = sample(b, q[0], q[1], cb);
            } catch (const std::runtime_error &) {
            }
            if (wa + wb == 0)
                continue;
            for (int c = 0; c < 3; ++c)
                out.rgb[3 * (size_t(y) * out.w + x) + c] = static_cast<unsigned char>(
                    std::clamp(std::round((wa * ca[c] + wb * cb[c]) / (wa + wb)), 0.0, 255.0));
        }
    return out;
}
