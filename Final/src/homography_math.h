#pragma once
#include <cmath>

#if defined(__CUDACC__)
#define STITCH_DLT_HD __host__ __device__
#else
#define STITCH_DLT_HD
#endif

// Normalized DLT B -> A. CPU and CUDA share the same Jacobi solver and guards.
namespace dlt {

struct Pair {
    double x, y;  // B
    double u, v;  // A
};

struct Normalization {
    double x, y, scale;
};

STITCH_DLT_HD inline bool finite(double value) {
#ifdef __CUDA_ARCH__
    return ::isfinite(value);
#else
    return std::isfinite(value);
#endif
}

STITCH_DLT_HD inline double distance(double x, double y) {
#ifdef __CUDA_ARCH__
    return ::hypot(x, y);
#else
    return std::hypot(x, y);
#endif
}

STITCH_DLT_HD inline void multiply(const double *a, const double *b, double *c) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            c[3 * i + j] = 0;
            for (int k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
        }
}

template <typename PairAt>
STITCH_DLT_HD bool normalize(PairAt pair_at, int count, bool source, Normalization &n) {
    double x = 0, y = 0, sum = 0;
    for (int i = 0; i < count; ++i) {
        auto q = pair_at(i);
        x += source ? q.x : q.u;
        y += source ? q.y : q.v;
    }
    x /= count;
    y /= count;
    for (int i = 0; i < count; ++i) {
        auto q = pair_at(i);
        sum += distance((source ? q.x : q.u) - x, (source ? q.y : q.v) - y);
    }
    sum /= count;
    if (sum < 1e-8)
        return false;
    n = {x, y, ::sqrt(2.0) / sum};
    return true;
}

template <typename PairAt>
STITCH_DLT_HD bool fit(PairAt pair_at, int count, double *h) {
    Normalization na{}, nb{};
    if (count < 4 || !normalize(pair_at, count, false, na) || !normalize(pair_at, count, true, nb))
        return false;
    double c[9][9]{}, vectors[9][9]{};
    for (int i = 0; i < 9; ++i)
        vectors[i][i] = 1;
    for (int id = 0; id < count; ++id) {
        auto pair = pair_at(id);
        double x = (pair.x - nb.x) * nb.scale, y = (pair.y - nb.y) * nb.scale;
        double X = (pair.u - na.x) * na.scale, Y = (pair.v - na.y) * na.scale;
        double rows[2][9] = {{-x, -y, -1, 0, 0, 0, X * x, X * y, X},
                             {0, 0, 0, -x, -y, -1, Y * x, Y * y, Y}};
        for (auto &row : rows)
            for (int i = 0; i < 9; ++i)
                for (int j = 0; j < 9; ++j)
                    c[i][j] += row[i] * row[j];
    }
    // Chéo hóa A^T A bằng Jacobi sau khi chuẩn hóa tọa độ.
    for (int iteration = 0; iteration < 1000; ++iteration) {
        int p = 0, q = 1;
        for (int i = 0; i < 9; ++i)
            for (int j = i + 1; j < 9; ++j)
                if (::fabs(c[i][j]) > ::fabs(c[p][q])) {
                    p = i;
                    q = j;
                }
        if (::fabs(c[p][q]) < 1e-11)
            break;
        double angle = 0.5 * ::atan2(2 * c[p][q], c[q][q] - c[p][p]);
        double co = ::cos(angle), si = ::sin(angle);
        double pp = c[p][p], qq = c[q][q], pq = c[p][q];
        c[p][p] = co * co * pp - 2 * si * co * pq + si * si * qq;
        c[q][q] = si * si * pp + 2 * si * co * pq + co * co * qq;
        c[p][q] = c[q][p] = 0;
        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                double kp = c[k][p], kq = c[k][q];
                c[k][p] = c[p][k] = co * kp - si * kq;
                c[k][q] = c[q][k] = si * kp + co * kq;
            }
            double vp = vectors[k][p], vq = vectors[k][q];
            vectors[k][p] = co * vp - si * vq;
            vectors[k][q] = si * vp + co * vq;
        }
    }
    int lowest = 0;
    for (int i = 1; i < 9; ++i)
        if (c[i][i] < c[lowest][lowest])
            lowest = i;
    for (int i = 0; i < 9; ++i)
        if (i != lowest && c[i][i] < 1e-8)
            return false;
    double eigenvector[9];
    for (int i = 0; i < 9; ++i)
        eigenvector[i] = vectors[i][lowest];
    double tb[9]{nb.scale, 0, -nb.scale * nb.x, 0, nb.scale, -nb.scale * nb.y, 0, 0, 1};
    double inverse_a[9]{1 / na.scale, 0, na.x, 0, 1 / na.scale, na.y, 0, 0, 1};
    double product[9];
    multiply(inverse_a, eigenvector, product);
    multiply(product, tb, h);
    if (::fabs(h[8]) < 1e-10)
        return false;
    double scale = h[8];
    for (int i = 0; i < 9; ++i) {
        h[i] /= scale;
        if (!finite(h[i]))
            return false;
    }
    return true;
}

} // namespace dlt
#undef STITCH_DLT_HD
