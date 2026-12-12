#include "pipeline.cuh"
#include "../homography_math.h"
#include "select_model.cuh"
#include "workspace.cuh"
#include <random>
#include <type_traits>

namespace v6 {
namespace {
constexpr int seed_hypotheses = 4 * block_size;
constexpr int seed_block_size = warp_width;
constexpr int rejection_check_stride = 32;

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

struct HypothesisWork {
    int full_checks;
    int checked_matches;
    bool rejected;
};

__global__ void gather_pairs(const Keypoint *a, const Keypoint *b, const Match *matches,
                             int count, dlt::Pair *pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto &u = a[matches[i].a], &v = b[matches[i].b];
        pairs[i] = {v.x, v.y, u.x, u.y};
    }
}

__device__ __forceinline__ void score_match(Model &model, const dlt::Pair *pairs, int i,
                                           double threshold, int *inliers) {
    const double *h = model.h;
    const auto q = pairs[i];
    double z = h[6] * q.x + h[7] * q.y + h[8];
    if (!dlt::finite(z) || fabs(z) < 1e-10)
        return;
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

template <bool Reject = false, bool Measure = false>
__device__ void score(Model &model, const dlt::Pair *pairs, int count, double threshold,
                      int *inliers = nullptr, int bound = 0, int *checked = nullptr) {
    model.count = 0;
    model.error = 0;
    if constexpr (Reject) {
        for (int i = 0; i < count;) {
            // An equal count can still win on reprojection error or sample order.
            if (model.count + (count - i) < bound) {
                model.count = -1;
                if constexpr (Measure)
                    *checked = i;
                return;
            }
            const int stop = i + min(rejection_check_stride, count - i);
            for (; i < stop; ++i)
                score_match(model, pairs, i, threshold, inliers);
        }
    } else {
        for (int i = 0; i < count; ++i)
            score_match(model, pairs, i, threshold, inliers);
    }
    if constexpr (Measure)
        *checked = count;
}

template <bool Reject, bool Measure>
__device__ __forceinline__ Model evaluate_hypothesis(const dlt::Pair *pairs, int count,
                                                     Sample sample, double threshold, int bound,
                                                     HypothesisWork *work, int sample_id) {
    Model candidate{};
    int checked = 0;
    const bool fitted = dlt::fit(IndexedPairs{pairs, sample.ids}, 4, candidate.h);
    if (fitted)
        score<Reject, Measure>(candidate, pairs, count, threshold, nullptr, bound, &checked);
    if constexpr (Measure)
        work[sample_id] = {fitted ? count : 0, checked, candidate.count < 0};
    return candidate;
}

template <int BlockSize, bool Reject, bool Measure>
__global__ void ransac_block_winners(const dlt::Pair *pairs, int count, const Sample *samples,
                                    int first, int iterations, double threshold, Model *models,
                                    const Model *seed, HypothesisWork *work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Model candidate{};
    ModelRank rank{-1, 0, -1};
    if (i < iterations) {
        int bound = 0;
        if constexpr (Reject)
            bound = seed->count;
        const int sample_id = first + i;
        candidate = evaluate_hypothesis<Reject, Measure>(pairs, count, samples[sample_id],
                                                          threshold, bound, work, sample_id);
        if (candidate.count >= 0)
            rank = {candidate.count, candidate.error, i};
    }
    // The last block still participates with inactive ranks for its extra lanes.
    const int winner = best_in_block<BlockSize>(rank);
    if (i == winner)
        models[blockIdx.x] = candidate;
    else if (winner < 0 && threadIdx.x == 0) {
        // A block can reject every candidate. Write a sentinel for the final reduction.
        candidate.count = -1;
        models[blockIdx.x] = candidate;
    }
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

__global__ void ransac_seed_bound(const Model *models, int seed_blocks, Model *seed) {
    *seed = best_model(models, seed_blocks);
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
                            int count, const Params &p, Execution &execution, Workspace &workspace) {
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
    const int seed_count = std::min(seed_hypotheses, p.iterations);
    const int remaining = p.iterations - seed_count;
    const int seed_blocks = (seed_count + seed_block_size - 1) / seed_block_size;
    const int remaining_blocks = blocks(remaining);
    const int model_count = seed_blocks + remaining_blocks;
    DeviceBuffer<Model> hypotheses(model_count), best(1);
    DeviceBuffer<int> inliers(count);
    DeviceBuffer<HypothesisWork> work(p.profile_ransac ? samples.size() : 0);
    execution.upload(device_samples.data(), samples.data(), samples.size());
    auto evaluate = [&](auto measure) {
        constexpr bool measure_work = decltype(measure)::value;
        gather_pairs<<<blocks(count), block_size>>>(a.points.data(), b.points.data(), matches,
                                                    count, pairs.data());
        ransac_block_winners<seed_block_size, false, measure_work><<<seed_blocks, seed_block_size>>>(
            pairs.data(), count, device_samples.data(), 0, seed_count, p.reprojection,
            hypotheses.data(), nullptr, work.data());
        if (remaining || measure_work)
            ransac_seed_bound<<<1, 1>>>(hypotheses.data(), seed_blocks, best.data());
        if (remaining)
            ransac_block_winners<block_size, true, measure_work><<<remaining_blocks, block_size>>>(
                pairs.data(), count, device_samples.data(), seed_count, remaining, p.reprojection,
                hypotheses.data() + seed_blocks, best.data(), work.data());
    };
    if (p.profile_ransac) {
        DeviceBuffer<Model> refined(1);
        execution.kernels(Homography, [&] { evaluate(std::true_type{}); });
        Model seed{};
        execution.download(&seed, best.data(), 1);
        std::vector<HypothesisWork> checks(samples.size());
        execution.download(checks.data(), work.data(), checks.size());
        workspace.ransac_work = {};
        workspace.ransac_work.seed_hypotheses = seed_count;
        workspace.ransac_work.seed_best_inliers = seed.count;
        for (const auto &check : checks) {
            workspace.ransac_work.fitted_hypotheses += check.full_checks != 0;
            workspace.ransac_work.rejected_hypotheses += check.rejected;
            workspace.ransac_work.full_match_checks += check.full_checks;
            workspace.ransac_work.executed_match_checks += check.checked_matches;
        }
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
            evaluate(std::false_type{});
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

} // namespace v6
