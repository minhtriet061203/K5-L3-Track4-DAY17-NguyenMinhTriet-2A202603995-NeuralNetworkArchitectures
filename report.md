# Báo cáo Day 17 · Neural Network Architectures

**Họ tên:** Nguyễn Minh Triết · **MSSV:** 2A202603995 · K5 L3 · Track 4

Thiết lập chung: MNIST, `n_train = 55000`, 2 epoch, CPU. Accuracy tính theo %, cột "± " là độ lệch chuẩn qua 3 seed (0, 1, 2).

## 1. MLP và CNN: số tham số và độ chính xác

| Model | Config | Params | val_acc (3 seed) | test_acc (TB) |
|---|---|---|---|---|
| raw_mlp | default | 50,890 | 95.23 ± 0.41 | 95.83 |
| cnn | w8-flatten | 9,098 | 98.09 ± 0.12 | 98.47 |

CNN cao hơn MLP khoảng **2.9 điểm** `val_acc` dù chỉ dùng ít hơn khoảng **5.6 lần** số tham số. Lý do là **dùng chung kernel (weight sharing)**: `conv2d` dùng `unfold` cắt ảnh thành các ô 3×3, rồi nhân **cùng một** kernel với mọi ô. Một bộ 9 trọng số học được nét cong hay nét thẳng có thể dùng lại ở mọi vị trí. MLP thì phải học một trọng số riêng cho từng cặp (pixel, neuron ẩn): 784 × 64 trọng số chỉ riêng ở lớp đầu. Ngoài ra độ lệch chuẩn của CNN nhỏ hơn (0.12 so với 0.41), tức kết quả ổn định hơn giữa các seed.

## 2. Xáo pixel (shuffle test, seed 0)

| Model | val_acc gốc | val_acc xáo | Chênh | test gốc → xáo |
|---|---|---|---|---|
| raw_mlp | 94.82 | 95.28 | +0.46 | 95.52 → 95.86 |
| cnn w8-flatten | 98.18 | 94.56 | **−3.62** | 98.48 → 94.92 |

Ở **MLP**, chênh lệch +0.46 điểm nằm trong khoảng nhiễu giữa các seed (±0.41). Kết quả gần như không đổi vì MLP coi 784 pixel là 784 đầu vào độc lập. Hoán vị cố định chỉ đổi thứ tự các cột của `W1`, và model học lại được y như cũ. MLP **không dùng thông tin vị trí tương đối** giữa các pixel.

**CNN** giảm 3.6 điểm. Kernel 3×3 giả định rằng các pixel nằm cạnh nhau thì liên quan đến nhau, ví dụ cùng thuộc một nét bút. Khi xáo pixel, mỗi ô 3×3 chỉ còn là 9 pixel ngẫu nhiên, nên giả định này bị phá vỡ. CNN mạnh chính nhờ **cấu trúc lân cận** của ảnh, và mất lợi thế khi cấu trúc đó không còn. Sau khi xáo, CNN (94.56) còn thua MLP (95.28).

## 3. Các thay đổi ở seed 0 (Bước 3)

Mốc so sánh là CNN gốc ở seed 0 với `val_acc` = 98.18. Ngưỡng giữ lại là `val_acc` ≥ **97.68** (giảm tối đa 0.5 điểm).

| Thay đổi | val_acc | Đạt ngưỡng | val_shift4 | params | p95_ms | train_s |
|---|---|---|---|---|---|---|
| CNN gốc `w8-flatten` | 98.18 | – | 61.40 | 9,098 | 0.660 | 42.7 |
| `--augment 2` | 98.02 | ✅ | **90.94** | 9,098 | 0.606 | 34.6 |
| `--bn` | 98.16 | ✅ | 64.16 | 9,146 | 0.857 | 37.9 |
| `--head gap` | 66.14 | ❌ | 64.86 | 1,418 | 0.781 | 33.1 |
| `lstm` (kiến trúc khác) | 96.98 | ❌ | 49.82 | 24,714 | 0.469 | 11.6 |

- **augment 2**: dịch ngẫu nhiên mỗi ảnh train trong khoảng ±2 px, có thêm chi phí là phần dịch ảnh. `val_shift4` tăng gần **30 điểm** trong khi `val_acc` chỉ giảm 0.16 điểm. Số tham số và độ trễ không đổi. Model được thấy chữ số lệch ngay lúc train nên học được đặc trưng ít phụ thuộc vị trí.
- **BatchNorm**: giữ nguyên `val_acc`, `val_shift4` chỉ tăng 2.8 điểm, còn p95 chậm hơn (0.86 ms). BN giúp quá trình tối ưu ổn định nhưng không dạy model chịu được dịch.
- **GAP head**: lấy trung bình mỗi bản đồ đặc trưng thay cho flatten, nên số tham số giảm từ 9,098 xuống 1,418. Model ít nhạy với vị trí (`val_shift4` ≈ `val_acc`), nhưng chỉ còn 16 đặc trưng vào lớp phân loại nên với 2 epoch model **underfit** nặng (66%).
- **LSTM** (so với CNN gốc): đọc ảnh như chuỗi 28 hàng. Train nhanh nhất (11.6 s so với 42.7 s) và p95 thấp hơn (0.47 ms so với 0.66 ms), nhưng dùng gấp 2.7 lần số tham số, `val_acc` thấp hơn 1.2 điểm và **chịu dịch kém hơn** (49.8% so với 61.4%). Khi dịch ngang, nội dung của mọi bước trong chuỗi đều đổi, và LSTM không có cơ chế dùng chung trọng số theo chiều ngang như conv. Đánh đổi ở đây là tốc độ train so với độ chính xác và khả năng chịu dịch.

## 4. Cấu hình đề xuất

**Chọn: `cnn`, config `w8-flatten-aug2`** (`--augment 2`).

**Lý do chọn:** chỉ có 2 cấu hình đạt ngưỡng `val_acc` là aug2 và BN. Trong hai cấu hình đó, aug2 có `val_shift4` cao nhất (90.94 so với 64.16). Việc chọn chỉ dựa trên tập val, **không dùng test**.

Kết quả qua 3 seed:

| Config | val_acc | val_shift4 | test_acc | test shift2 | test shift4 | p95_ms | train_s |
|---|---|---|---|---|---|---|---|
| CNN gốc `w8-flatten` | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 | 62.82 ± 1.45 | 0.668 | 42.6 |
| **CNN `w8-flatten-aug2`** | 97.91 ± 0.10 | **90.11 ± 0.74** | 98.50 ± 0.08 | 97.73 | **91.05 ± 0.60** | 0.666 | 35.3 |

Trên tập test, cấu hình chọn tăng `shift4_acc` từ **62.8% lên 91.1%** (+28 điểm), còn `test_acc` trên ảnh gốc gần như không đổi (98.50 so với 98.47). Mức chênh này nhỏ hơn độ lệch chuẩn nên chưa thể nói bên nào hơn. Trên val, aug2 thấp hơn 0.18 điểm, cũng xấp xỉ mức nhiễu. Như vậy lợi ích khi chữ số bị lệch là rất rõ, còn cái giá phải trả về độ chính xác trên ảnh chuẩn là không đáng kể.

**Rủi ro còn lại:** augmentation chỉ mô phỏng **dịch ngang và dọc ±2 px**. Ảnh thực tế, ví dụ chữ viết tay chụp bằng điện thoại, còn có xoay, đổi tỉ lệ, nét dày mỏng khác nhau, nền không đen tuyệt đối và nhiễu. Model chưa được kiểm tra với những thay đổi này, và độ chính xác ở dịch 4 px vẫn thấp hơn ảnh gốc khoảng 7 điểm. Trước khi triển khai cần đánh giá trên dữ liệu thực, và có thể bổ sung augmentation xoay hoặc tỉ lệ, hoặc train thêm epoch.

## 5. Bonus · Diffusion (DDPM + U-Net tí hon)

TinyUNet có **349,633** tham số, train 3 epoch trên CPU (`train_s` = 1355.3 s), T = 200. Mỗi lượt sinh 64 ảnh bằng sampler DDIM (η = 1).

| Số lần gọi mạng | Thời gian sinh 64 ảnh (s) | ms / lần gọi | Ảnh |
|---|---|---|---|
| 200 | 52.64 | 263.2 | `samples_200.png` |
| 20 | 5.46 | 272.8 | `samples_20.png` |
| 5 | 1.46 | 291.2 | `samples_5.png` |

**Thời gian sinh ảnh tỉ lệ thuận với số lần gọi mạng.** Chi phí mỗi lần gọi gần như cố định, khoảng 0.26–0.29 s cho một batch 64 ảnh. Giảm từ 200 xuống 20 lần gọi thì nhanh hơn khoảng 9.6 lần, xuống 5 lần gọi thì nhanh hơn khoảng 36 lần.

Đổi lại, chất lượng ảnh giảm. Với 200 bước, mỗi bước chỉ khử một lượng nhiễu nhỏ nên chữ số rõ nét nhất. Với 20 bước, DDIM nhảy qua 10 bước huấn luyện mỗi lần nhưng vẫn ra chữ số đọc được. Với 5 bước, mỗi bước nhảy quá xa so với những gì mạng đã học, nên ảnh mờ và nhiều nét bị méo hoặc khó đọc. Đây là đánh đổi chính của diffusion: **chất lượng ảnh so với số lần gọi mạng (độ trễ)**.