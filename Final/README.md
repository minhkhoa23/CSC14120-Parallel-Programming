# README

## Setup instructions

- Linux x86-64, C++17 compiler và NVIDIA CUDA Toolkit **13.0** (`nvcc`).
- CUDA Runtime và CUB/CCCL (đi kèm CUDA Toolkit).
- `stb_image` và `stb_image_write` đã có trong `src/`; không cần cài OpenCV.

## Compilation commands

Chạy từ thư mục gốc repository; lệnh mẫu biên dịch cho Tesla T4 (`sm_75`):

```bash
mkdir -p build
NVCC=nvcc
FLAGS=(-std=c++17 -O3 -lineinfo --fmad=false -Xcompiler=-ffp-contract=off,-pthread -arch=sm_75)

"$NVCC" "${FLAGS[@]}" --lib Final/src/v0/*.cpp -o build/stitch_v0.a
for v in 1 2 3 4 5 6; do
  "$NVCC" "${FLAGS[@]}" --lib Final/src/v${v}/*.cu -o build/stitch_v${v}.a
done

"$NVCC" "${FLAGS[@]}" Final/src/main.cu Final/src/stb_impl.cpp \
  build/stitch_v{0,1,2,3,4,5,6}.a -o build/stitch
```

## Execution instructions

```text
build/stitch <anh_A> <anh_B> <anh_dau_ra.png|jpg> --version <0|1|2|3|4|5|6> [--runs N] [--metrics tep.json] [--profile-ransac]
```

- `--version 0`: CPU; `--version 1`–`6`: CUDA.
- `--runs N`: số lượt đo, mặc định `5`.
- `--metrics tep.json`: lưu số liệu dạng JSON.
- `--profile-ransac`: thêm số liệu RANSAC, chỉ áp dụng cho V1–V6.

Ví dụ chạy V6 trên ảnh mẫu 1280×720:

```bash
mkdir -p Final/results
build/stitch Dataset/image1_left_1280x720.jpg \
  Dataset/image1_right_1280x720.jpg \
  Final/results/panorama_pair1_1280x720.png \
  --version 6 --runs 5 \
  --metrics Final/results/panorama_pair1_1280x720.json
```

## Hardware requirements

- GPU: NVIDIA Tesla T4, Compute Capability 7.5, 15,360 MiB VRAM.
- Tesla T4 là GPU dùng trong benchmark; mức VRAM tối thiểu chưa được xác định.
- Khi dùng GPU khác, đổi `-arch=sm_75` trong lệnh build theo Compute Capability của GPU.

## Expected outputs

- Ảnh panorama PNG/JPG tại đường dẫn đầu ra; ảnh B được warp vào hệ tọa độ ảnh A.
- Thông tin thời gian sáu giai đoạn và tổng thời gian được in ra terminal; phiên bản CUDA cũng in tên GPU và số liệu truyền dữ liệu.
- Khi dùng `--metrics`, file JSON gồm số keypoint, match, inlier, homography, kích thước panorama và số liệu thời gian.

## Video Link
https://www.youtube.com/watch?v=WU_5oXOhA9c

## Dataset Link
https://drive.google.com/drive/folders/1vduPHVTA9waqbXzksY8V9IRk69BgFCBw?usp=drive_link
