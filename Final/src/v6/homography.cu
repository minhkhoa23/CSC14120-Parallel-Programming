#include "pipeline.cuh"
#include "../homography_math.h"
#include "select_model.cuh"
#include "workspace.cuh"
#include <cub/device/device_scan.cuh>
#include <random>

namespace v6 {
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

__device__ __forceinline__ bool inlier_error(const double *h, const dlt::Pair &q,
                                             double threshold, double &error) {
    double z = h[6] * q.x + h[7] * q.y + h[8];
    if (!dlt::finite(z) || fabs(z) < 1e-10)
        return false;
    double x = (h[0] * q.x + h[1] * q.y + h[2]) / z;
    double y = (h[3] * q.x + h[4] * q.y + h[5]) / z;
    error = dlt::distance(x - q.u, y - q.v);
    return error <= threshold;
}

__device__ void score(Model &model, const dlt::Pair *pairs, int count, double threshold) {
    model.count = 0;
    model.error = 0;
    for (int i = 0; i < count; ++i) {
        double error;
        if (inlier_error(model.h, pairs[i], threshold, error)) {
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

__global__ void ransac_block_winners(const dlt::Pair *pairs, int count, const Sample *samples,
                                    int iterations, double threshold, Model *models) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Model candidate{};
    ModelRank rank{-1, 0, -1};
    if (i < iterations) {
        candidate = evaluate_hypothesis(pairs, count, samples[i], threshold);
        rank = {candidate.count, candidate.error, i};
    }
    // The last block still participates with inactive ranks for its extra lanes.
    if (i == best_in_block<block_size>(rank))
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

struct RefitState {
    Model best;
    Model refined;
    bool refined_selected;
};

__global__ void select_model(const Model *models, int model_count, RefitState *state) {
    state->best = best_model(models, model_count);
    state->refined = {};
    state->refined.count = -1;
    state->refined_selected = false;
}

__global__ void mark_inliers(const RefitState *state, bool refining, const dlt::Pair *pairs,
                             int count, double threshold, int *flags, double *errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const Model &model = refining ? state->refined : state->best;
    double error;
    const bool inlier = state->best.count >= 4 && model.count >= 0 &&
                        inlier_error(model.h, pairs[i], threshold, error);
    flags[i] = inlier;
    if (inlier && refining)
        errors[i] = error;
}

__global__ void compact_inliers(const int *flags, const int *offsets, int count, int *inliers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && flags[i])
        inliers[offsets[i]] = i;
}

__device__ double ordered_error_sum(const double *errors, const int *inliers, int count) {
    double sum = 0;
    // Preserve the FP64 accumulation order used by the V5 scorer.
    for (int i = 0; i < count; ++i)
        sum += errors[inliers[i]];
    return sum;
}

__global__ void refit_model(const dlt::Pair *pairs, int count, const int *flags, const int *offsets,
                            const int *inliers, RefitState *state) {
    Model &best = state->best;
    if (best.count < 4)
        return;
    best.count = offsets[count - 1] + flags[count - 1];
    // The winning hypothesis already carries the ordered error sum for these inliers.
    if (!dlt::fit(IndexedPairs{pairs, inliers}, best.count, state->refined.h)) {
        best.count = -1;
        return;
    }
    state->refined.count = 0;
}

__global__ void finish_refit(int count, const int *flags, const int *offsets, const double *errors,
                              const int *refined_inliers, RefitState *state) {
    Model &best = state->best;
    if (best.count < 4)
        return;
    Model &refined = state->refined;
    refined.count = offsets[count - 1] + flags[count - 1];
    if (refined.count >= best.count) {
        refined.error = ordered_error_sum(errors, refined_inliers, refined.count);
        best = refined;
        state->refined_selected = true;
    }
    best.error /= best.count;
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
    const int grids = blocks(samples.size());
    DeviceBuffer<Model> hypotheses(grids);
    DeviceBuffer<RefitState> state(1);
    size_t scan_bytes = 0;
    int *empty = nullptr;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, empty, empty, count));
    workspace.prepare_inlier_scan(count, scan_bytes);
    int *flags = workspace.inlier_indices.data();
    int *offsets = flags + count;
    int *best_inliers = offsets + count;
    int *refined_inliers = best_inliers + count;
    double *errors = workspace.reprojection_errors.data();
    const int match_blocks = blocks(count);

    execution.upload(device_samples.data(), samples.data(), samples.size());
    auto evaluate = [&] {
        gather_pairs<<<match_blocks, block_size>>>(a.points.data(), b.points.data(), matches,
                                                 count, pairs.data());
        ransac_block_winners<<<grids, block_size>>>(pairs.data(), count, device_samples.data(),
            p.iterations, p.reprojection, hypotheses.data());
    };
    auto select = [&] {
        select_model<<<1, 1>>>(hypotheses.data(), grids, state.data());
    };
    auto collect = [&](bool refining, int *inliers) {
        mark_inliers<<<match_blocks, block_size>>>(state.data(), refining, pairs.data(), count,
                                                   p.reprojection, flags, errors);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(workspace.scan_storage.data(), scan_bytes,
                                                flags, offsets, count));
        // Each set flag gets a unique destination in match order.
        compact_inliers<<<match_blocks, block_size>>>(flags, offsets, count, inliers);
    };
    auto collect_best = [&] { collect(false, best_inliers); };
    auto refit = [&] {
        refit_model<<<1, 1>>>(pairs.data(), count, flags, offsets, best_inliers, state.data());
    };
    auto score_refined = [&] {
        collect(true, refined_inliers);
        finish_refit<<<1, 1>>>(count, flags, offsets, errors, refined_inliers, state.data());
    };

    if (p.profile_ransac) {
        execution.kernels(Homography, evaluate);
        execution.ransac_step(SelectModel, select);
        execution.ransac_step(CollectInliers, collect_best);
        execution.ransac_step(RefitModel, refit);
        execution.ransac_step(ScoreRefined, score_refined);
    } else {
        execution.kernels(Homography, [&] {
            evaluate();
            select();
            collect_best();
            refit();
            score_refined();
        });
    }
    RefitState final_state{};
    execution.download(&final_state, state.data(), 1);
    const Model &fitted = final_state.best;
    if (fitted.count < 0)
        throw std::runtime_error("Invalid or degenerate DLT refit");
    if (fitted.count < 4)
        throw std::runtime_error("RANSAC found no valid model");
    HomographyResult result;
    std::copy_n(fitted.h, 9, result.h.begin());
    result.error = fitted.error;
    result.inliers.resize(fitted.count);
    execution.download(result.inliers.data(),
        final_state.refined_selected ? refined_inliers : best_inliers, result.inliers.size());
    return result;
}

} // namespace v6
