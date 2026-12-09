// RANSAC: ParaPano; normalized DLT: Hartley và Zisserman.
#include "../common.h"
#include "../homography_math.h"
#include <random>

namespace {
Matrix fit(const Features &a, const Features &b, const std::vector<Match> &matches,
           const std::vector<int> &ids) {
    auto pair_at = [&](int i) {
        const auto &match = matches[ids[i]];
        const auto &u = a.points[match.a], &v = b.points[match.b];
        return dlt::Pair{v.x, v.y, u.x, u.y};
    };
    Matrix h{};
    if (!dlt::fit(pair_at, int(ids.size()), h.data()))
        throw std::runtime_error("Invalid or degenerate DLT sample");
    return h;
}
HomographyResult score(Matrix h, const Features &a, const Features &b,
                       const std::vector<Match> &matches, const Params &p) {
    HomographyResult result;
    result.h = h;
    for (size_t i = 0; i < matches.size(); ++i) {
        auto u = a.points[matches[i].a], v = b.points[matches[i].b];
        try {
            auto q = project(h, v.x, v.y);
            double error = std::hypot(q[0] - u.x, q[1] - u.y);
            if (error <= p.reprojection) {
                result.inliers.push_back(int(i));
                result.error += error;
            }
        } catch (const std::runtime_error &) { /* Không dùng điểm có mẫu số chiếu gần 0. */
        }
    }
    return result;
}
} // namespace
HomographyResult estimate_homography_v0(const Features &a, const Features &b,
                                        const std::vector<Match> &matches, const Params &p) {
    if (matches.size() < 4)
        throw std::runtime_error("Need at least four matches");
    std::mt19937 rng(p.seed);
    std::uniform_int_distribution<int> choose(0, int(matches.size()) - 1);
    HomographyResult best;
    for (int iteration = 0; iteration < p.iterations; ++iteration) {
        std::vector<int> sample;
        while (sample.size() < 4) {
            int id = choose(rng);
            if (std::find(sample.begin(), sample.end(), id) == sample.end())
                sample.push_back(id);
        }
        try {
            auto candidate = score(fit(a, b, matches, sample), a, b, matches, p);
            if (candidate.inliers.size() > best.inliers.size() ||
                (candidate.inliers.size() == best.inliers.size() && candidate.error < best.error))
                best = std::move(candidate);
        } catch (const std::runtime_error &) { /* Bỏ mẫu suy biến và thử mẫu khác. */
        }
    }
    if (best.inliers.size() < 4)
        throw std::runtime_error("RANSAC found no valid model");
    auto refined = score(fit(a, b, matches, best.inliers), a, b, matches, p);
    if (refined.inliers.size() >= best.inliers.size())
        best = std::move(refined);
    best.error /= best.inliers.size();
    return best;
}
