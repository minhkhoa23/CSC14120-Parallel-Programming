#include "pipeline.cuh"
#include "workspace.cuh"
#include "../warp_geometry.h"
#include <chrono>

namespace v5 {
namespace {
struct ImageView {
    const unsigned char *rgb;
    int w, h;
};

struct Canvas {
    int w, h;
    double xmin, ymin;
    double inv[9];
};

__device__ double sample(ImageView im, double x, double y, double *color) {
    if (!isfinite(x) || !isfinite(y) || x < 0 || y < 0 || x > im.w - 1 || y > im.h - 1)
        return 0;
    int x0 = int(x), y0 = int(y), x1 = min(x0 + 1, im.w - 1), y1 = min(y0 + 1, im.h - 1);
    double dx = x - x0, dy = y - y0;
    size_t row0 = size_t(y0) * im.w, row1 = size_t(y1) * im.w;
    for (int c = 0; c < 3; ++c)
        color[c] = (1 - dy) * ((1 - dx) * im.rgb[3 * (row0 + x0) + c] +
                               dx * im.rgb[3 * (row0 + x1) + c]) +
                   dy * ((1 - dx) * im.rgb[3 * (row1 + x0) + c] +
                         dx * im.rgb[3 * (row1 + x1) + c]);
    return 1 + fmin(fmin(x, y), fmin(im.w - 1 - x, im.h - 1 - y));
}

__global__ void blend_pixels(ImageView a, ImageView b, Canvas canvas, unsigned char *rgb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= canvas.w * canvas.h)
        return;
    double x = i % canvas.w + canvas.xmin, y = i / canvas.w + canvas.ymin;
    double ca[3]{}, cb[3]{};
    double wa = sample(a, x, y, ca), wb = 0;
    const double *h = canvas.inv;
    double z = h[6] * x + h[7] * y + h[8];
    if (isfinite(z) && fabs(z) >= 1e-10)
        wb = sample(b, (h[0] * x + h[1] * y + h[2]) / z,
                      (h[3] * x + h[4] * y + h[5]) / z, cb);
    for (int c = 0; c < 3; ++c) {
        double value = wa + wb == 0 ? 0 : round((wa * ca[c] + wb * cb[c]) / (wa + wb));
        rgb[3 * size_t(i) + c] = static_cast<unsigned char>(fmin(255., fmax(0., value)));
    }
}
} // namespace

Image warp_blend(const Image &a, const Image &b, const DeviceImage &left, const DeviceImage &right,
                 const HomographyResult &model, Execution &execution, Workspace &workspace, Image out) {
    auto geometry = warp_geometry::make(a, b, model);
    Canvas canvas{geometry.w, geometry.h, geometry.xmin, geometry.ymin, {}};
    std::copy(geometry.inv.begin(), geometry.inv.end(), canvas.inv);
    size_t pixels = size_t(canvas.w) * canvas.h;
    auto begin = std::chrono::high_resolution_clock::now();
    out.w = canvas.w;
    out.h = canvas.h;
    out.origin = {canvas.xmin, canvas.ymin};
    // Same-size resize keeps the host RGB storage for the next device-to-host copy.
    out.rgb.resize(pixels * 3);
    workspace.host_panorama_prepare_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - begin).count();
    workspace.prepare_panorama(out.rgb.size());
    auto *device_rgb = workspace.panorama.data();
    ImageView va{left.rgb.data(), left.w, left.h}, vb{right.rgb.data(), right.w, right.h};
    execution.kernels(WarpBlend, [&] {
        blend_pixels<<<blocks(pixels), block_size>>>(va, vb, canvas, device_rgb);
    });
    execution.download(out.rgb.data(), device_rgb, out.rgb.size());
    return out;
}

} // namespace v5
