# Kịch bản video · Panorama Stitching bằng CUDA

**CSC14120 – Lập trình song song**  
**Thời lượng mục tiêu** 25 phút, gồm lời thoại, thao tác trên Colab và thời gian chỉ vào ảnh, bảng hoặc timeline. Các đoạn trích dẫn là lời thoại. Nội dung **Trên màn hình** là chỉ dẫn khi quay. Thay tên nhóm, tên thành viên và địa điểm chụp bằng thông tin của nhóm.

| Thời gian | Nội dung | Màn hình chính |
| --- | --- | --- |
| 00:00–05:00 | Bài toán và sáu phương pháp | Hai ảnh đầu vào, panorama, sơ đồ pipeline |
| 05:00–12:00 | Demo chạy trực tiếp | Colab, lệnh `stitch`, panorama và metrics |
| 12:00–20:00 | Kết quả và phân tích hiệu năng | Bảng V0–V6, thời gian theo stage, Nsight 4K |
| 20:00–25:00 | Tối ưu chính và bài học | Timeline hai streams, sơ đồ prefix-sum, kết luận |

## 00:00–05:00 · Bài toán và cách tiếp cận

### 00:00–01:20 · Giới thiệu đầu vào và đầu ra

**Trên màn hình** — Chiếu tên đề tài, thành viên, sau đó đặt ảnh trái, ảnh phải và panorama cạnh nhau. Trỏ vào một vật thể xuất hiện trong phần giao nhau của hai ảnh.

> Em chào thầy cô. Nhóm em là [tên nhóm]. Đề tài của nhóm em là ghép hai ảnh chồng lấp thành panorama bằng CUDA. Mỗi lần chạy nhận hai ảnh RGB của cùng một cảnh. Nhóm gọi ảnh trái là A và ảnh phải là B. Đầu ra là một ảnh panorama trong hệ tọa độ của A.
>
> Ở ví dụ này, cùng một chi tiết xuất hiện ở hai vị trí khác nhau trong hai ảnh. Để ghép đúng, chương trình cần xác định những điểm tương ứng, tính phép biến đổi từ B sang A, rồi hòa màu ở vùng hai ảnh cùng phủ. Nhóm giữ nguyên phương pháp và tham số giữa các phiên bản để đo tác động của từng thay đổi về cách thực thi.
>
> Dataset có bốn cặp ảnh. Mỗi cặp được chạy ở 720p, 1080p và 4K. Nhờ dùng cùng cảnh ở ba kích thước, nhóm có thể quan sát thời gian thay đổi theo số pixel và theo số điểm đặc trưng tìm được.

### 01:20–03:15 · Xử lý riêng từng ảnh

**Trên màn hình** — Hiện sơ đồ `RGB → Grayscale/Gaussian → DoG → BRIEF`, với hai nhánh A và B chạy độc lập. Chỉ vào phần một điểm ảnh hoặc một keypoint.

> Stage đầu tiên chuyển RGB sang grayscale rồi làm trơn ở năm mức Gaussian. Bộ lọc được tách thành một lượt ngang và một lượt dọc. Với một cửa sổ rộng k, cách này cần khoảng hai k tap cho mỗi pixel thay vì k bình phương tap của phép lọc hai chiều trực tiếp. Hai ảnh cùng dùng một bộ trọng số và quy tắc xử lý biên.
>
> Stage thứ hai lấy hiệu giữa các mức Gaussian kề nhau để tạo Difference of Gaussians, hay DoG. Nhóm tìm cực trị trong 26 láng giềng ở không gian và mức làm trơn. Sau đó lọc các đáp ứng tương phản thấp, loại những điểm giống cạnh, rồi giữ tối đa bốn nghìn điểm có đáp ứng mạnh nhất trên mỗi ảnh.
>
> Stage thứ ba là mô tả mỗi keypoint bằng BRIEF 256 bit. Mỗi bit đến từ một phép so sánh mức xám giữa hai vị trí cố định trong patch 31 nhân 31. Descriptor nhị phân gọn, và khoảng cách giữa hai descriptor có thể tính bằng XOR rồi đếm số bit khác nhau. Việc tính descriptor của từng keypoint cũng độc lập, nên có thể chia cho nhiều thread.

### 03:15–05:00 · Nối hai ảnh

**Trên màn hình** — Nối hai nhánh qua `Hamming + ratio test → RANSAC + normalized DLT → inverse warp + feather blending`. Chỉ vào mũi tên `H B→A` và vùng giao.

> Đến Matching, mỗi descriptor của A so với tất cả descriptor của B bằng khoảng cách Hamming. Nhóm giữ hai ứng viên gần nhất và nhận match khi khoảng cách tốt nhất nhỏ hơn 0,8 lần khoảng cách thứ hai. Cách lọc này loại bớt những trường hợp hai ứng viên có độ tương đồng gần nhau.
>
> Từ các match còn lại, RANSAC thử mười nghìn mẫu, mỗi mẫu lấy bốn cặp điểm để tính homography bằng normalized DLT. Một match được tính là inlier nếu sai số chiếu từ B về A tối đa ba pixel. Mô hình ưu tiên số inlier lớn nhất, rồi tổng sai số nhỏ hơn khi hòa. Cuối cùng nhóm fit lại trên tập inlier.
>
> Để dựng ảnh đầu ra, với mỗi pixel trên canvas, chương trình dùng phép biến đổi nghịch đảo để tìm tọa độ lấy màu ở ảnh B. Nhóm dùng nội suy song tuyến tính ở tọa độ lẻ và feather blending theo khoảng cách tới mép ảnh để chuyển màu nhẹ hơn qua vùng giao nhau. Công việc trên từng pixel đầu ra có thể xử lý song song.

## 05:00–12:00 · Demo trực tiếp trên Colab

### 05:00–06:40 · Thiết lập và biên dịch

**Trên màn hình** — Mở `Stitch_All_Versions_5_Runs.ipynb`, chỉ GPU trong runtime, cấu hình `RUNS = 5`, các phiên bản và ba độ phân giải. Chạy ô thiết lập và ô biên dịch hoặc mở đầu ra biên dịch đã lưu nếu các ô này đã được chạy trước buổi quay.

> Đây là notebook benchmark dùng chung, chạy trên Tesla T4 của Colab. ZIP chứa Dataset và mã nguồn của từng phiên bản. Sau khi giải nén, notebook biên dịch các phiên bản thành một chương trình stitch. Tất cả dùng chung cách truyền đường dẫn hai ảnh và đường dẫn ảnh đầu ra. Tham số version là cách chọn bản CPU hoặc bản CUDA. Tham số runs xác định số lượt có đo thời gian.
>
> V0 là chương trình C++ tuần tự để làm mốc. V1 đưa phần tính chính của cả sáu stage lên GPU. Tùy stage, một thread xử lý một pixel, một keypoint, một descriptor bên A hoặc một giả thuyết RANSAC. Một số việc điều phối của V1 vẫn nằm trên host, ví dụ sắp xếp ứng viên DoG để lấy top-K, sinh mẫu RANSAC và tính biên canvas.

### 06:40–10:10 · Chạy V0 và V6 trên cặp 1080p số 1

**Trên màn hình** — Chạy ô demo ở phụ lục sau ô biên dịch. Khi V0 đang chạy, chỉ đường dẫn hai ảnh và tham số `--version`, `--runs`. Khi cả hai đã xong, mở lại ảnh ghép và trỏ vào vùng nối. Đọc các giá trị đo hiện trên màn hình của lần demo.

> Em chạy trước bản V0 trên cặp số một ở độ phân giải 1920 nhân 1080, rồi chạy V6 trên đúng hai ảnh đó. Cả hai lệnh đều có năm lượt đo và chương trình tự chạy một lượt warm-up trước đó. Chương trình ghi một ảnh PNG và một tệp JSON chứa thời gian từng stage, ma trận homography và số match, số inlier.
>
> Với cặp này, file benchmark đã lưu ghi nhận 1.039 match qua ratio test. Trong số đó, 717 match phù hợp với mô hình cuối. Sai số chiếu lại trung bình của inlier khoảng 1,50 pixel và canvas đầu ra có kích thước 2.540 nhân 1.389. Khi chạy demo, em đối chiếu số match, danh sách inlier và hai ảnh đầu ra ngay trong notebook.
>
> Trên ảnh panorama, em phóng to vùng giao để xem các đường và chi tiết có nối liền qua mép ghép hay không. Đối chiếu theo pixel với V0 giúp kiểm tra các thay đổi CUDA có giữ đầu ra của thuật toán tham chiếu.

### 10:10–12:00 · Mở kết quả kiểm chứng

**Trên màn hình** — Chuyển sang mục **Kiểm chứng ảnh ghép** của notebook. Lọc `V6/V5` rồi mở một dòng đối chiếu với V0. Nếu giới thiệu cặp khó, chiếu cặp ảnh và panorama thật trước khi nhận xét.

> Trong benchmark với 12 tổ hợp cặp ảnh và độ phân giải, cả 132 phép đối chiếu trong bảng kiểm chứng đều cho PNG trùng từng byte. Riêng V6 so với V5, ma trận homography và thứ tự danh sách inlier khớp ở cả 12 tổ hợp. Khi so với V0, sai khác chiếu lớn nhất do số học khoảng 6 nhân 10 mũ trừ 12 pixel.
>
> Một điểm cần phân biệt là độ nhất quán giữa phiên bản và độ tốt của panorama. Nhóm kiểm tra độ nhất quán bằng PNG và homography. Để xem chất lượng ghép, nhóm quan sát vùng giao và các chi tiết dễ lộ lệch. Chẳng hạn, cặp số hai ở 1080p có 113 inlier, ít hơn so với 717 của cặp vừa demo, nên đây là cặp có thể phóng to để xem mức hỗ trợ của mô hình.

Nếu chiếu lỗi thực tế, nêu chi tiết nhìn thấy, vị trí trong ảnh và nguyên nhân khả dĩ. Ví dụ, vật thể gần và nền xa lệch theo hai hướng khi vị trí máy ảnh thay đổi là dấu hiệu của parallax. Dùng ảnh thật của nhóm để minh họa nhận xét đó.

## 12:00–20:00 · Kết quả và phân tích hiệu năng

### 12:00–13:35 · Giải thích cách đo

**Trên màn hình** — Chỉ `session.json` hoặc cell ghi Tesla T4, rồi di chuyển qua các cột stage, Kernel, Transfer và E2E trên bảng.

> Bảng chính lấy từ cùng một phiên Colab Tesla T4. Mỗi tổ hợp ảnh và phiên bản có một warm-up và năm lượt có đo. Với bốn cặp, mỗi ô trung bình theo độ phân giải đại diện cho hai mươi lượt đo. Tổng cộng có 420 lượt cho bảy phiên bản.
>
> V0 đo trên CPU bằng high-resolution clock. V1 đến V6 dùng CUDA events cho thời gian từng stage và truyền giữa host với device. End-to-end đo quanh pipeline đã đồng bộ, để thao tác đọc và ghi ảnh nằm ngoài vùng đo. Với bản có hai streams, kernel và copy có thể chồng lấp. Vì vậy, nhóm báo thêm cửa sổ H2D cộng Preprocessing và so sánh end-to-end bằng thời gian thực đo của pipeline.
>
> Speedup bằng end-to-end trung bình của phiên bản mốc chia cho end-to-end trung bình của phiên bản đang xét. Nếu giá trị lớn hơn một thì phiên bản đang xét nhanh hơn. Bảng chi tiết ghi cả speedup so với V0 và speedup so với bản ngay trước.

### 13:35–16:10 · So sánh toàn bộ V0–V6

**Trên màn hình** — Chiếu bảng hoặc biểu đồ trong phần Final Comparison. Giữ bảng chi tiết khi nói về V2–V5, rồi khoanh V6 ở 720p và 1080p và hai giá trị gần nhau ở 4K.

| Phiên bản | E2E 720p (ms) | E2E 1080p (ms) | E2E 4K (ms) |
| --- | ---: | ---: | ---: |
| V0 | 1.372,69 | 3.438,75 | 8.702,30 |
| V1 | 47,08 | 66,00 | 141,59 |
| V2 | 40,30 | 57,29 | 137,73 |
| V3 | 39,91 | 56,42 | 138,84 |
| V4 | 39,56 | 54,92 | 131,66 |
| V5 | 34,84 | 46,37 | 96,31 |
| V6 | 32,40 | 43,35 | 96,34 |

> Mức giảm lớn nhất đến ở V1, khi nhóm chuyển phần tính chính từ CPU sang CUDA. Ở 1080p, thời gian giảm từ khoảng 3,44 giây xuống 66 mili giây, tức nhanh hơn khoảng 52 lần. V2 tiếp tục giảm thời gian, còn V3 và V4 có mức cải thiện phụ thuộc độ phân giải.
>
> Sau V1, thay đổi nổi bật ở 1080p và 4K là V5. So với V4, V5 nhanh hơn khoảng 1,18 lần ở 1080p và 1,37 lần ở 4K. Riêng 4K giảm hơn 35 mili giây, phần lớn đến từ thời gian ngoài các khoảng đo stage và transfer. Điều này phù hợp với mục tiêu của V5 là tái sử dụng vùng nhớ qua các lượt pipeline.
>
> Bản cuối V6 đạt 32,40 mili giây ở 720p và 43,35 mili giây ở 1080p, tương ứng 42,37 lần và 79,33 lần so với V0. So trực tiếp với V5, hai mức giảm E2E là 7,02 phần trăm và khoảng 6,53 phần trăm. Ở 4K, V5 và V6 đều đạt khoảng 96,3 mili giây, tương đương hơn 90 lần so với V0.

### 16:10–18:40 · Điểm nghẽn theo độ phân giải

**Trên màn hình** — Hiện thời gian theo stage của V6. Sau đó mở hai trace V5 và V6 của cặp số 1 ở 4K. Chỉ vào `ransac_block_winners`, `select_and_refit` hoặc `refit_model`, rồi `blend_pixels`.

> Trên V0, Preprocessing chiếm nhiều thời gian nhất ở 720p và 4K, còn Matching lớn nhất ở 1080p. Sau khi chạy CUDA, điểm nghẽn chuyển sang Homography. Trong V6, stage này mất 22,10 mili giây ở 720p, chiếm 68 phần trăm E2E. Ở 1080p, nó mất 23,50 mili giây, chiếm 54 phần trăm. Vì vậy, tiết kiệm thời gian ở Homography tác động khá trực tiếp đến end-to-end của hai kích thước này.
>
> Ở 4K, thời gian chia đều hơn. Warp and Blending mất khoảng 24,99 mili giây. Homography mất 24,51 mili giây. Hai stage mỗi phần chiếm khoảng một phần tư pipeline. Ngoài ra, riêng chiều truyền từ device về host mất 10,49 mili giây.
>
> Trace của cặp 4K số một cho thấy hậu xử lý RANSAC giảm từ 8,63 xuống 4,04 mili giây, tính trung bình năm lượt sau warm-up. Phần tốn thời gian trong V6 vẫn là kernel fit và chấm các giả thuyết, khoảng 27,57 mili giây, và kernel blend, khoảng 25,80 mili giây. Đây là số của một cặp ảnh trong trace. Bảng theo độ phân giải phía trước gộp cả bốn cặp.

### 18:40–20:00 · Vì sao V6 ở 4K gần như ngang V5?

**Trên màn hình** — Chuyển sang bảng từng lượt 4K. Chỉ lượt 139,60 ms của V6 ở cặp số 2, sau đó trở lại hai giá trị trung bình.

> Ở 4K, V6 giảm được 1,99 mili giây ở Homography, nhưng Warp and Blending trung bình tăng 1,47 mili giây và transfer tăng khoảng 0,35 mili giây. Cặp số hai có một lượt V6 lên 139,60 mili giây. Do đó, dù V6 có những lượt nhanh hơn, E2E trung bình chỉ chênh khoảng 0,024 mili giây so với V5. Với số liệu của phiên này, nhóm xem hai bản gần như ngang nhau về E2E 4K.
>
> Nhóm giữ cả số trung bình và số nhỏ nhất. Ở 4K, V6 có lượt tốt nhất 88,60 mili giây, còn V5 là 92,39 mili giây. Min cho thấy khả năng đạt thời gian thấp hơn trong một lượt. Trung bình của tất cả lượt vẫn là mốc để báo speedup.

## 20:00–25:00 · Tối ưu chính và bài học

### 20:00–21:10 · V2 và V3

**Trên màn hình** — Chiếu sơ đồ `10.000 giả thuyết → 79 mô hình thắng theo block`, rồi tile pixel có halo.

> V2 xử lý phần chọn mô hình thắng của RANSAC. Mỗi thread vẫn fit và chấm một giả thuyết. Các lane dùng warp-shuffle để trao đổi thứ hạng, sau đó gộp kết quả trong block. Với 10.000 giả thuyết và block 128 thread, bước chọn cuối đọc 79 đại diện. Nhóm giữ quy tắc ưu tiên số inlier, sai số và thứ tự mẫu. Trên trace cặp số một ở 4K, kernel chọn và fit lại giảm từ 9,15 xuống 7,42 mili giây.
>
> V3 tập trung vào Gaussian blur. Các thread trong block nạp pixel và halo vào shared memory để dùng lại dữ liệu lân cận. Trọng số Gaussian đặt trong constant memory. Đây là tối ưu truy cập của cả lượt ngang và lượt dọc. Trong bảng tổng hợp 4K, Preprocessing tăng nhẹ từ 11,16 lên 11,59 mili giây và E2E chậm hơn V2 khoảng 0,8 phần trăm. Kết quả cho thấy cần đo chi phí nạp tile và đồng bộ trên dữ liệu thực tế trước khi kết luận về lợi ích.

### 21:10–22:45 · V4 và V5

**Trên màn hình** — Chỉ hai stream của V4 trong Nsight. Sau đó chiếu các buffer được giữ lại trong V5 và cột ngoài các khoảng đo ở 4K.

> V4 dùng một CUDA stream cho mỗi ảnh và bộ nhớ pinned cho dữ liệu RGB. Sau khi upload ảnh trái xong, upload ảnh phải có thể diễn ra trong lúc GPU làm grayscale và Gaussian cho ảnh trái. Trong trace của cặp số một, 4K, nhóm đo khoảng 2,25 mili giây giao nhau giữa copy ảnh phải và các kernel tiền xử lý ảnh trái. Đây là overlap của hai thao tác cụ thể. Trong bảng benchmark cả bốn cặp 4K, tổng H2D giảm từ 14,57 xuống 5,40 mili giây.
>
> V5 xử lý cấp phát lặp lại giữa các lượt benchmark. Nhóm giữ buffer panorama ở host và device, đồng thời tái sử dụng vùng làm việc cho Detection. Buffer tăng dung lượng khi cần thêm chỗ. Ở 4K, riêng phần ngoài các khoảng đo giảm từ 48,94 xuống 16,20 mili giây. Bài học của hai phiên bản này là cách lên lịch copy và cách quản lý buffer đều ảnh hưởng đến thời gian người dùng chờ kết quả.

### 22:45–24:10 · V6 và prefix-sum compaction

**Trên màn hình** — Chiếu ví dụ `cờ [1, 0, 1, 1] → offset [0, 1, 1, 2] → chỉ số inlier [0, 2, 3]`. Trỏ vào ba bước trong mã V6.

> Trước V6, một thread vừa thu inlier, vừa fit lại, vừa chấm mô hình sau refit. V6 song song hóa phần chiếu lại theo match. Mỗi thread đặt một cờ cho match của mình. Exclusive prefix-sum đếm số cờ bật đứng trước mỗi vị trí. Vì vậy, ba match hợp lệ trong ví dụ sẽ ghi lần lượt vào ô 0, ô 1 và ô 2, giữ nguyên thứ tự mà DLT nhận ở V5.
>
> Sau khi fit lại, V6 chấm song song lần nữa và giữ danh sách đã gom để dùng ngay nếu mô hình mới được chọn. Code dùng CUB DeviceScan để tính prefix-sum. Số lượng giả thuyết, ngưỡng sai số và bộ giải DLT vẫn theo V5. Trong trace 4K đã chiếu, tổng hai lượt scan chỉ khoảng tám micro giây. Phần refit DLT còn khoảng bốn mili giây, nên chi phí chính trong đoạn hậu xử lý đã chuyển sang bước fit.

### 24:10–25:00 · Kết luận

**Trên màn hình** — Chiếu lại panorama, ba mức thời gian end-to-end của V6 và nêu hướng thử tiếp theo.

> Qua bảy phiên bản, nhóm giữ được kết quả ảnh ghép của bản tham chiếu và giảm end-to-end xuống khoảng 32, 43 và 96 mili giây lần lượt ở 720p, 1080p và 4K. Bài học lớn nhất là phải đo toàn pipeline bên cạnh kernel được tối ưu. Trong V6, gom inlier và chấm lại nhanh hơn rõ rệt, nhưng mức tăng tốc end-to-end thay đổi theo độ phân giải và các stage còn lại.
>
> Nếu tiếp tục, nhóm sẽ ưu tiên đo và tối ưu Warp and Blending cho 4K. Với 720p và 1080p, nhóm sẽ đo sâu hơn kernel fit và chấm giả thuyết trong Homography. Em cảm ơn thầy cô đã theo dõi.

## Phụ lục · Ô Colab dùng khi demo

Chèn một ô tạm sau ô biên dịch của [notebook benchmark](Stitch_All_Versions_5_Runs.ipynb). Ô này dùng đường dẫn và hàm notebook đã thiết lập, chạy trực tiếp V0 và V6 trên cùng cặp ảnh và hiển thị kết quả. Dùng bảng benchmark đầy đủ ở phần sau của video.

```python
from hashlib import sha256

key = ("1920x1080", 1)
for side, image_path in zip(("Trái A", "Phải B"), cases[key]):
    print(side, image_path.name)
    with Image.open(image_path) as image:
        image.thumbnail((540, 304))
        display(image.copy())

demo_results = {}
for version in (0, 6):
    panorama = run_dir / f"demo_v{version}.png"
    metrics = run_dir / f"demo_v{version}.json"
    args = stitch_args(key, version, panorama, metrics)
    print(" ".join(map(str, args)))
    result = run_checked(args, env=run_env, timeout=180)
    print(result.stdout)
    data = read_metrics(metrics, key, version)
    demo_results[version] = (data, sha256(panorama.read_bytes()).hexdigest())
    print({"match": data["matches"], "inlier": data["inliers"],
           "sai_so_inlier_px": data["inlier_error_px"], "canvas": data["panorama_size"]})
    with Image.open(panorama) as image:
        image.thumbnail((960, 540))
        display(image.copy())

cpu, cpu_hash = demo_results[0]
cuda, cuda_hash = demo_results[6]
print("Danh sách inlier khớp", cpu["inlier_indices"] == cuda["inlier_indices"])
print("PNG trùng byte", cpu_hash == cuda_hash)
```

**Khi nộp video** — Theo mục 5.1 của đề bài, đặt video ở chế độ **Unlisted** trên YouTube và đưa liên kết vào notebook report và README.

**Số liệu dùng khi chiếu** — Bảng chính lấy từ `timings_by_resolution.csv`, `timings_by_run.csv` và `validation.csv`. Số đo kernel và overlap lấy từ các trace `nsight/image1_3840x2160_v*.nsys-rep` trong [ZIP benchmark Tesla T4](C:/Users/ASUS/Downloads/stitch_all_20261213_062339_610176_results.zip).
