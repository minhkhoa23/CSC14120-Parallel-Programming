#include "pipeline.cuh"

namespace v4 {
namespace {
__device__ int hamming(const BriefDescriptor &a, const BriefDescriptor &b) {
    int distance = 0;
    for (int word = 0; word < 8; ++word) {
        uint32_t bits = a.words[word] ^ b.words[word];
        while (bits) {
            bits &= bits - 1;
            ++distance;
        }
    }
    return distance;
}

__global__ void match_descriptors(const BriefDescriptor *a, int count_a,
                                  const BriefDescriptor *b, int count_b, double ratio,
                                  Match *candidates) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count_a)
        return;
    BriefDescriptor query = a[i];
    int best = 257, second = 257, index = -1;
    for (int j = 0; j < count_b; ++j) {
        int distance = hamming(query, b[j]);
        if (distance < best) {
            second = best;
            best = distance;
            index = j;
        } else if (distance < second)
            second = distance;
    }
    candidates[i] = {i, second > 0 && best < ratio * second ? index : -1, best};
}

// Giữ thứ tự descriptor A để dùng cùng chuỗi mẫu RANSAC như V0.
__global__ void compact_matches(const Match *candidates, int count, Match *out, int *out_count) {
    int n = 0;
    for (int i = 0; i < count; ++i)
        if (candidates[i].b >= 0)
            out[n++] = candidates[i];
    *out_count = n;
}
} // namespace

int match(const DeviceImage &a, const DeviceImage &b, Match *out, const Params &p,
          Execution &execution) {
    if (!a.count || b.count < 2)
        return 0;
    DeviceBuffer<Match> candidates(a.count);
    DeviceBuffer<int> device_count(1);
    execution.kernels(Matching, [&] {
        match_descriptors<<<blocks(a.count), block_size>>>(a.descriptors.data(), a.count,
            b.descriptors.data(), b.count, p.ratio, candidates.data());
        compact_matches<<<1, 1>>>(candidates.data(), a.count, out, device_count.data());
    });
    int count = 0;
    execution.download(&count, device_count.data(), 1);
    return count;
}

} // namespace v4
