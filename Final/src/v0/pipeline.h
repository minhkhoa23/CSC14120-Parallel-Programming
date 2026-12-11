#pragma once
#include "../common.h"

using Descriptor = std::array<uint32_t, 8>;

struct PreprocessedImage {
    int w, h;
    std::vector<std::vector<float>> gaussian;
};

struct Features {
    std::vector<Keypoint> points;
    std::vector<Descriptor> descriptors;
};

/// Chuyển RGB sang ảnh xám và tạo năm mức Gaussian.
PreprocessedImage preprocess_v0(const Image &, const Params &);
/// Tìm cực trị DoG, loại điểm trên cạnh và giữ top-K theo đáp ứng.
std::vector<Keypoint> detect_v0(const PreprocessedImage &, const Params &);
/// Tính BRIEF; điểm và descriptor trả về có cùng thứ tự.
Features describe_v0(const PreprocessedImage &, const std::vector<Keypoint> &, const Params &);
/// Đếm số bit khác nhau, không dùng SIMD.
int hamming(const Descriptor &, const Descriptor &);
/// Ghép từng điểm của A với B, loại kết quả không đủ phân biệt.
std::vector<Match> match_v0(const Features &, const Features &, const Params &);
/// Ước lượng H từ B sang A; chỉ số inlier trỏ vào danh sách matches.
HomographyResult estimate_homography_v0(const Features &, const Features &,
                                        const std::vector<Match> &, const Params &);
/// Warp ngược từ canvas về B, rồi hòa trộn các pixel hợp lệ.
Image warp_blend_v0(const Image &, const Image &, const HomographyResult &, const Params &);
