#pragma once
#include "common.h"

inline std::vector<float> gaussian_weights(int level) {
    double sigma = std::pow(std::sqrt(2.0), level), sum = 0;
    int radius = int(std::ceil(3 * sigma));
    std::vector<float> kernel(2 * radius + 1);
    for (int k = -radius; k <= radius; ++k) {
        kernel[k + radius] = std::exp(-k * k / (2 * sigma * sigma));
        sum += kernel[k + radius];
    }
    for (auto &value : kernel)
        value /= sum;
    return kernel;
}
