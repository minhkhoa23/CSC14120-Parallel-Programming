#pragma once
#include "../common.h"
#include "../cuda_utils.cuh"

namespace v4 { class InputStaging; }

namespace v3 {

enum Stage { Preprocess, Detection, Description, Matching, Homography, WarpBlend };
enum RansacStep { SelectModel, CollectInliers, RefitModel, ScoreRefined };
constexpr int block_size = 128;

inline int blocks(size_t count) { return int((count + block_size - 1) / block_size); }

class Execution {
public:
    explicit Execution(PipelineResult &result) : result_(result) {}

    template <typename Work>
    void kernels(Stage stage, Work work) { result_.ms[stage] += timer_.measure(work); }

    template <typename Work>
    void ransac_step(RansacStep step, Work work) {
        double elapsed = timer_.measure(work);
        result_.ransac_profile_ms[step] += elapsed;
        result_.ms[Homography] += elapsed;
    }

    void streamed_preprocess(double kernels_ms, double image_h2d_ms, double span_ms) {
        result_.ms[Preprocess] += kernels_ms;
        result_.h2d_ms += image_h2d_ms;
        result_.image_h2d_ms = image_h2d_ms;
        result_.input_preprocess_span_ms = span_ms;
    }

    template <typename T>
    void upload(T *dst, const T *src, size_t count) {
        if (count)
            result_.h2d_ms += copy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
    }

    template <typename T, size_t N>
    void upload_constant(const T (&symbol)[N], const T *src, size_t count) {
        result_.h2d_ms += timer_.measure([&] {
            CUDA_CHECK(cudaMemcpyToSymbolAsync(symbol, src, count * sizeof(T)));
        });
    }

    template <typename T>
    void download(T *dst, const T *src, size_t count) {
        if (count)
            result_.d2h_ms += copy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost);
    }

private:
    double copy(void *dst, const void *src, size_t bytes, cudaMemcpyKind direction) {
        return timer_.measure([&] { CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, direction)); });
    }

    CudaTimer timer_;
    PipelineResult &result_;
};

struct BriefDescriptor {
    uint32_t words[8];
};

struct DeviceImage {
    int w, h, pixels;
    DeviceBuffer<unsigned char> rgb;
    DeviceBuffer<float> gaussian;
    DeviceBuffer<Keypoint> points;
    DeviceBuffer<BriefDescriptor> descriptors;
    int count = 0;

    DeviceImage(const Image &image, const Params &params)
        : w(image.w), h(image.h), pixels(w * h), rgb(image.rgb.size()),
          gaussian(5 * size_t(pixels)), points(params.max_keypoints),
          descriptors(params.max_keypoints) {}
};

void preprocess(const Image &, const Image &, DeviceImage &, DeviceImage &, Execution &);
void preprocess_streamed(const Image &, const Image &, DeviceImage &, DeviceImage &, Execution &,
                         v4::InputStaging &);
void detect(DeviceImage &, const Params &, Execution &);
void describe(DeviceImage &, DeviceImage &, Execution &);
int match(const DeviceImage &, const DeviceImage &, Match *, const Params &, Execution &);
HomographyResult homography(const DeviceImage &, const DeviceImage &, const Match *, int,
                            const Params &, Execution &);
Image warp_blend(const Image &, const Image &, const DeviceImage &, const DeviceImage &,
                 const HomographyResult &, Execution &);

} // namespace v3
