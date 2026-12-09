#include "pipeline.cuh"
#include "../homography_math.h"
#include "../v2/select_model.cuh"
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

__device__ __forceinline__ Model evaluate_hypothesis(const dlt::Pair *pairs, int count,
                                                     Sample sample, double threshold) {
    Model candidate{};
    if (dlt::fit(IndexedPairs{pairs, sample.ids}, 4, candidate.h))
        score(candidate, pairs, count, threshold);
    return candidate;
}

__global__ void ransac_hypotheses(const dlt::Pair *pairs, int count, const Sample *samples,
                                  int iterations, double threshold, Model *models) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < iterations)
        models[i] = evaluate_hypothesis(pairs, count, samples[i], threshold);
}

__global__ void ransac_block_winners(const dlt::Pair *pairs, int count, const Sample *samples,
                                    int iterations, double threshold, Model *models) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Model candidate{};
    v2::ModelRank rank{-1, 0, -1};
    if (i < iterations) {
        candidate = evaluate_hypothesis(pairs, count, samples[i], threshold);
        rank = {candidate.count, candidate.error, i};
    }
    // The last block still participates with inactive ranks for its extra lanes.
    if (i == v2::best_in_block<block_size>(rank))
        models[blockIdx.x] = candidate;
}

__device__ __forceinline__ Model best_model(const Model *models, int model_count) {
    Model best{};
    for (int i = 0; i < model_count; ++i) {
        const auto &candidate = models[i];
        if (candidate.count > best.count ||
            (candidate.count == best.count && candidate.error < best.error))
            best = candidate;
    }
    return best;
}

__device__ __forceinline__ Model fit_inliers(const dlt::Pair *pairs, const int *inliers,
                                             int inlier_count) {
    Model refined{};
    if (!dlt::fit(IndexedPairs{pairs, inliers}, inlier_count, refined.h))
        refined.count = -1;
    return refined;
}

__device__ __forceinline__ void finish_refit(Model &best, Model &refined, const dlt::Pair *pairs,
                                             int count, double threshold, int *inliers) {
    if (refined.count < 0) {
        best.count = -1;
        return;
    }
    score(refined, pairs, count, threshold);
    if (refined.count >= best.count) {
        best = refined;
        score(best, pairs, count, threshold, inliers);
    }
    best.error /= best.count;
}

__global__ void select_and_refit(const Model *models, int model_count, const dlt::Pair *pairs,
                                 int count, double threshold, Model *out, int *inliers) {
    Model best = best_model(models, model_count);
    if (best.count >= 4) {
        score(best, pairs, count, threshold, inliers);
        Model refined = fit_inliers(pairs, inliers, best.count);
        finish_refit(best, refined, pairs, count, threshold, inliers);
    }
    *out = best;
}

// The diagnostic launches the same operations separately so CUDA events can time each one.
__global__ void profile_select(const Model *models, int model_count, Model *best) {
    *best = best_model(models, model_count);
}

__global__ void profile_collect(const dlt::Pair *pairs, int count, double threshold,
                                Model *best, int *inliers) {
    if (best->count >= 4)
        score(*best, pairs, count, threshold, inliers);
}

__global__ void profile_fit(const dlt::Pair *pairs, const int *inliers, const Model *best,
                            Model *refined) {
    if (best->count >= 4)
        *refined = fit_inliers(pairs, inliers, best->count);
}

__global__ void profile_score(const dlt::Pair *pairs, int count, double threshold,
                              Model *best, Model *refined, int *inliers) {
    if (best->count >= 4)
        finish_refit(*best, *refined, pairs, count, threshold, inliers);
}
} // namespace

HomographyResult homography(const DeviceImage &a, const DeviceImage &b, const Match *matches,
                            int count, const Params &p, Execution &execution,
                            ModelSelection selection) {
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
    int grids = blocks(samples.size());
    bool reduce = selection == ModelSelection::BlockWinners;
    int model_count = reduce ? grids : p.iterations;
    DeviceBuffer<Model> hypotheses(model_count), best(1);
    DeviceBuffer<int> inliers(count);
    execution.upload(device_samples.data(), samples.data(), samples.size());
    auto evaluate = [&] {
        gather_pairs<<<blocks(count), block_size>>>(a.points.data(), b.points.data(), matches,
                                                    count, pairs.data());
        if (reduce) {
            ransac_block_winners<<<grids, block_size>>>(pairs.data(), count, device_samples.data(),
                p.iterations, p.reprojection, hypotheses.data());
        } else {
            ransac_hypotheses<<<grids, block_size>>>(pairs.data(), count, device_samples.data(),
                p.iterations, p.reprojection, hypotheses.data());
        }
    };
    if (p.profile_ransac) {
        DeviceBuffer<Model> refined(1);
        execution.kernels(Homography, evaluate);
        execution.ransac_step(SelectModel, [&] {
            profile_select<<<1, 1>>>(hypotheses.data(), model_count, best.data());
        });
        execution.ransac_step(CollectInliers, [&] {
            profile_collect<<<1, 1>>>(pairs.data(), count, p.reprojection, best.data(), inliers.data());
        });
        execution.ransac_step(RefitModel, [&] {
            profile_fit<<<1, 1>>>(pairs.data(), inliers.data(), best.data(), refined.data());
        });
        execution.ransac_step(ScoreRefined, [&] {
            profile_score<<<1, 1>>>(pairs.data(), count, p.reprojection, best.data(), refined.data(),
                                     inliers.data());
        });
    } else {
        execution.kernels(Homography, [&] {
            evaluate();
            select_and_refit<<<1, 1>>>(hypotheses.data(), model_count, pairs.data(), count,
                                       p.reprojection, best.data(), inliers.data());
        });
    }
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
