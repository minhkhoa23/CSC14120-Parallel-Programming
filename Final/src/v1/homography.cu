#include "pipeline.cuh"
#include "../homography_math.h"
#include <random>

namespace v1 {
namespace {
struct Sample {
    int ids[4];
};

struct IndexedPairs {
    const dlt::Pair *pairs;
    const int *ids;

    __host__ __device__ dlt::Pair operator()(int i) const { return pairs[ids[i]]; }
};

struct Model {
    double h[9];
    int count;
    double error;
};

__global__ void gather_pairs(const Keypoint *a, const Keypoint *b, const Match *matches,
                             int count, dlt::Pair *pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto &u = a[matches[i].a], &v = b[matches[i].b];
        pairs[i] = {v.x, v.y, u.x, u.y};
    }
}

__device__ void score(Model &model, const dlt::Pair *pairs, int count, double threshold,
                      int *inliers = nullptr) {
    model.count = 0;
    model.error = 0;
    const double *h = model.h;
    for (int i = 0; i < count; ++i) {
        const auto q = pairs[i];
        double z = h[6] * q.x + h[7] * q.y + h[8];
        if (!dlt::finite(z) || fabs(z) < 1e-10)
            continue;
        double x = (h[0] * q.x + h[1] * q.y + h[2]) / z;
        double y = (h[3] * q.x + h[4] * q.y + h[5]) / z;
        double error = dlt::distance(x - q.u, y - q.v);
        if (error <= threshold) {
            if (inliers)
                inliers[model.count] = i;
            ++model.count;
            model.error += error;
        }
    }
}

__global__ void ransac_hypotheses(const dlt::Pair *pairs, int count, const Sample *samples,
                                  int iterations, double threshold, Model *models) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= iterations)
        return;
    Sample sample = samples[i];
    Model candidate{};
    if (dlt::fit(IndexedPairs{pairs, sample.ids}, 4, candidate.h))
        score(candidate, pairs, count, threshold);
    models[i] = candidate;
}

__global__ void select_and_refit(const Model *models, int iterations, const dlt::Pair *pairs,
                                 int count, double threshold, Model *out, int *inliers) {
    Model best{};
    for (int i = 0; i < iterations; ++i) {
        const auto &candidate = models[i];
        if (candidate.count > best.count ||
            (candidate.count == best.count && candidate.error < best.error))
            best = candidate;
    }
    if (best.count < 4) {
        *out = best;
        return;
    }
    score(best, pairs, count, threshold, inliers);
    Model refined{};
    if (!dlt::fit(IndexedPairs{pairs, inliers}, best.count, refined.h)) {
        best.count = -1;
        *out = best;
        return;
    }
    score(refined, pairs, count, threshold);
    if (refined.count >= best.count) {
        best = refined;
        score(best, pairs, count, threshold, inliers);
    }
    best.error /= best.count;
    *out = best;
}
} // namespace

HomographyResult homography(const DeviceImage &a, const DeviceImage &b, const Match *matches,
                            int count, const Params &p, Execution &execution) {
    if (count < 4)
        throw std::runtime_error("Need at least four matches");
    // Sinh mẫu theo đúng thứ tự mt19937/uniform_int_distribution của V0.
    std::mt19937 rng(p.seed);
    std::uniform_int_distribution<int> choose(0, count - 1);
    std::vector<Sample> samples(p.iterations);
    for (auto &sample : samples) {
        int n = 0;
        while (n < 4) {
            int id = choose(rng);
            if (std::find(sample.ids, sample.ids + n, id) == sample.ids + n)
                sample.ids[n++] = id;
        }
    }

    DeviceBuffer<Sample> device_samples(samples.size());
    DeviceBuffer<dlt::Pair> pairs(count);
    DeviceBuffer<Model> hypotheses(samples.size()), best(1);
    DeviceBuffer<int> inliers(count);
    execution.upload(device_samples.data(), samples.data(), samples.size());
    execution.kernels(Homography, [&] {
        gather_pairs<<<blocks(count), block_size>>>(a.points.data(), b.points.data(), matches,
                                                    count, pairs.data());
        ransac_hypotheses<<<blocks(samples.size()), block_size>>>(pairs.data(), count,
            device_samples.data(), p.iterations, p.reprojection, hypotheses.data());
        select_and_refit<<<1, 1>>>(hypotheses.data(), p.iterations, pairs.data(), count,
                                   p.reprojection, best.data(), inliers.data());
    });
    Model fitted{};
    execution.download(&fitted, best.data(), 1);
    if (fitted.count < 0)
        throw std::runtime_error("Invalid or degenerate DLT refit");
    if (fitted.count < 4)
        throw std::runtime_error("RANSAC found no valid model");
    HomographyResult result;
    std::copy_n(fitted.h, 9, result.h.begin());
    result.error = fitted.error;
    result.inliers.resize(fitted.count);
    execution.download(result.inliers.data(), inliers.data(), result.inliers.size());
    return result;
}

} // namespace v1
