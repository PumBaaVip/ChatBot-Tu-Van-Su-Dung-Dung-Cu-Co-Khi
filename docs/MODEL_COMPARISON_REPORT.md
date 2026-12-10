# BÁO CÁO ĐÁNH GIÁ VÀ SO SÁNH 15 MÔ HÌNH – MECH AI (GIAI ĐOẠN 5)

- **Thời gian tạo báo cáo (UTC)**: `2026-11-14T16:26:16.389133+00:00`
- **Tổng số lượt thực nghiệm hoàn tất và đánh giá trên Test set độc lập**: **15**
- **Nguyên tắc đánh giá**: Chỉ sử dụng checkpoint `best_model.pt` đã hoàn tất 100%; mọi chỉ số Accuracy, Precision, Recall, F1-score, Confusion Matrix và Inference Time đều được đo trực tiếp trên tập `Test` riêng biệt.

---

## 1. Bảng tổng hợp toàn bộ các lượt thực nghiệm

| Dataset | Kiến trúc | Số lớp | Test Samples | Epochs | Best Val Acc (%) | Test Acc (%) | Precision Macro (%) | Recall Macro (%) | F1-Macro (%) | F1-Weighted (%) | Train Time (s) | Infer (ms/ảnh) | Checkpoint (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dataset_1` | `resnet50` | 24 | 760 | 15 | 98.83 | 99.08 | 99.11 | 99.08 | 99.09 | 99.08 | 319.4 | 40.01 | 270.0 |
| `dataset_1` | `mobilenet_v2` | 24 | 760 | 15 | 95.33 | 96.97 | 97.06 | 96.97 | 96.98 | 96.97 | 311.6 | 11.87 | 26.2 |
| `dataset_1` | `efficientnet_b0` | 24 | 760 | 15 | 97.67 | 98.16 | 98.28 | 98.16 | 98.17 | 98.16 | 400.5 | 13.99 | 46.7 |
| `dataset_1` | `densenet121` | 24 | 760 | 15 | 98.18 | 98.95 | 98.96 | 98.95 | 98.95 | 98.95 | 321.6 | 37.95 | 80.7 |
| `dataset_1` | `vgg16` | 24 | 760 | 15 | 97.67 | 97.24 | 97.40 | 97.17 | 97.21 | 97.23 | 538.1 | 103.41 | 1537.7 |
| `dataset_2` | `resnet50` | 8 | 1107 | 8 | 90.51 | 88.62 | 88.57 | 92.25 | 90.17 | 88.59 | 9254.9 | 40.11 | 269.6 |
| `dataset_2` | `mobilenet_v2` | 8 | 1107 | 14 | 87.08 | 85.28 | 85.34 | 89.18 | 87.07 | 85.23 | 370.3 | 11.87 | 25.9 |
| `dataset_2` | `efficientnet_b0` | 8 | 1107 | 12 | 89.34 | 88.35 | 90.12 | 91.40 | 90.66 | 88.30 | 431.2 | 14.14 | 46.4 |
| `dataset_2` | `densenet121` | 8 | 1107 | 8 | 87.99 | 86.63 | 86.79 | 89.53 | 87.95 | 86.59 | 228.7 | 37.98 | 80.6 |
| `dataset_2` | `vgg16` | 8 | 1107 | 14 | 86.99 | 83.83 | 84.74 | 86.95 | 85.41 | 83.78 | 702.8 | 102.96 | 1536.9 |
| `dataset_3` | `resnet50` | 16 | 3812 | 15 | 99.32 | 98.95 | 99.09 | 99.09 | 99.09 | 98.95 | 1205.2 | 40.27 | 269.8 |
| `dataset_3` | `mobilenet_v2` | 16 | 3812 | 15 | 98.75 | 98.14 | 98.15 | 98.46 | 98.29 | 98.14 | 1071.0 | 12.13 | 26.1 |
| `dataset_3` | `efficientnet_b0` | 16 | 3812 | 15 | 99.45 | 99.03 | 98.88 | 99.13 | 99.00 | 99.03 | 1542.5 | 14.11 | 46.6 |
| `dataset_3` | `densenet121` | 16 | 3812 | 15 | 99.40 | 99.06 | 99.45 | 99.06 | 99.25 | 99.05 | 1440.6 | 38.18 | 80.6 |
| `dataset_3` | `vgg16` | 16 | 3812 | 15 | 98.82 | 98.29 | 97.80 | 98.16 | 97.95 | 98.30 | 2545.2 | 102.33 | 1537.3 |

---

## 2. So sánh chi tiết 5 kiến trúc trong từng Dataset

### 2.1. `dataset_1` (24 lớp, 760 ảnh Test)

- **Đặc trưng dữ liệu**: Hardware Tools Complete v2 (Mendeley CC BY 4.0) – 24 lớp dụng cụ cầm tay/cơ khí từ nhãn Object Detection (COCO bounding boxes), phân bố cân đối giữa các lớp.
- **Mô hình đạt hiệu năng cao nhất trên `dataset_1`**: **`resnet50`** (Test Accuracy = **99.08%**, F1-Macro = **99.09%**, Inference = **40.01 ms/ảnh**).
- Biểu đồ Loss & So sánh: `results/charts/dataset_1_loss_curves.png`, `results/charts/dataset_1_model_comparison.png`.

| Hạng | Kiến trúc | Test Acc (%) | F1-Macro (%) | F1-Weighted (%) | Chênh lệch Val-Test (đ.p.) | Infer (ms/ảnh) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `resnet50` | 99.08 | 99.09 | 99.08 | 0.25 | 40.01 |
| 2 | `densenet121` | 98.95 | 98.95 | 98.95 | 0.76 | 37.95 |
| 3 | `efficientnet_b0` | 98.16 | 98.17 | 98.16 | 0.49 | 13.99 |
| 4 | `vgg16` | 97.24 | 97.21 | 97.23 | 0.43 | 103.41 |
| 5 | `mobilenet_v2` | 96.97 | 96.98 | 96.97 | 1.64 | 11.87 |

### 2.2. `dataset_2` (8 lớp, 1107 ảnh Test)

- **Đặc trưng dữ liệu**: Mechanical Tools Classification (Kaggle) – 8 lớp dụng cụ/đồ vật cơ khí nền thực tế (gồm Gasoline Can, Hammer, Pebbels, Rope, Screw Driver, Toolbox, Wrench, pliers), có chênh lệch số lượng mẫu giữa các lớp.
- **Mô hình đạt hiệu năng cao nhất trên `dataset_2`**: **`efficientnet_b0`** (Test Accuracy = **88.35%**, F1-Macro = **90.66%**, Inference = **14.14 ms/ảnh**).
- Biểu đồ Loss & So sánh: `results/charts/dataset_2_loss_curves.png`, `results/charts/dataset_2_model_comparison.png`.

| Hạng | Kiến trúc | Test Acc (%) | F1-Macro (%) | F1-Weighted (%) | Chênh lệch Val-Test (đ.p.) | Infer (ms/ảnh) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `efficientnet_b0` | 88.35 | 90.66 | 88.30 | 0.99 | 14.14 |
| 2 | `resnet50` | 88.62 | 90.17 | 88.59 | 1.90 | 40.11 |
| 3 | `densenet121` | 86.63 | 87.95 | 86.59 | 1.36 | 37.98 |
| 4 | `mobilenet_v2` | 85.28 | 87.07 | 85.23 | 1.81 | 11.87 |
| 5 | `vgg16` | 83.83 | 85.41 | 83.78 | 3.16 | 102.96 |

### 2.3. `dataset_3` (16 lớp, 3812 ảnh Test)

- **Đặc trưng dữ liệu**: Tool Safety Dataset (Hugging Face, MIT) – 16 lớp dụng cụ cắt từ bounding boxes (đã loại lớp Hand), quy mô lớn nhất (~25.4k mẫu) và mất cân bằng lớp rõ rệt.
- **Mô hình đạt hiệu năng cao nhất trên `dataset_3`**: **`densenet121`** (Test Accuracy = **99.06%**, F1-Macro = **99.25%**, Inference = **38.18 ms/ảnh**).
- Biểu đồ Loss & So sánh: `results/charts/dataset_3_loss_curves.png`, `results/charts/dataset_3_model_comparison.png`.

| Hạng | Kiến trúc | Test Acc (%) | F1-Macro (%) | F1-Weighted (%) | Chênh lệch Val-Test (đ.p.) | Infer (ms/ảnh) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `densenet121` | 99.06 | 99.25 | 99.05 | 0.34 | 38.18 |
| 2 | `resnet50` | 98.95 | 99.09 | 98.95 | 0.37 | 40.27 |
| 3 | `efficientnet_b0` | 99.03 | 99.00 | 99.03 | 0.42 | 14.11 |
| 4 | `mobilenet_v2` | 98.14 | 98.29 | 98.14 | 0.61 | 12.13 |
| 5 | `vgg16` | 98.29 | 97.95 | 98.30 | 0.53 | 102.33 |

---

## 3. Lý giải sự khác biệt giữa 3 Dataset (Không so sánh Accuracy chéo như cùng một bài kiểm tra)

Không thể lấy giá trị Accuracy giữa `dataset_1`, `dataset_2` và `dataset_3` để kết luận dataset nào "tốt hơn" hay đánh đồng độ khó vì 3 bộ dữ liệu khác nhau về bản chất bài toán phân loại:

1. **Số lượng lớp và xác suất đoán ngẫu nhiên khác nhau**: `dataset_2` chỉ có **8 lớp**, `dataset_3` có **16 lớp**, còn `dataset_1` có **24 lớp** (trong đó nhiều loại kìm, tua-vít, cờ-lê có hình dạng rất gần nhau như *Cutting Pliers / Needle-Nose Pliers / Regular Pliers*, hay *Flathead / Phillips Screwdriver*).
2. **Nguồn gốc ảnh & bối cảnh nền**: `dataset_1` và `dataset_3` sử dụng vùng cắt bounding-box trực tiếp quanh dụng cụ (ít nhiễu nền hơn nhưng có thể gặp vật thể kích thước nhỏ/bị che khuất một phần), trong khi `dataset_2` là ảnh toàn cảnh thu thập đa nguồn ngoài thực tế (bao gồm cả nền phức tạp và lớp nhiễu `Pebbels`).
3. **Quy mô và mức độ mất cân bằng lớp**: `dataset_3` có tới ~17.8k ảnh Train nhưng phân bố rất lệch (từ vài chục mẫu ở lớp hiếm đến hàng nghìn mẫu ở `Screwdriver`), khiến **F1-Macro** phản ánh trung thực năng lực nhận diện các lớp ít dữ liệu hơn so với Accuracy tổng thể.

---

## 4. Lựa chọn mô hình phù hợp nhất cho ứng dụng Chatbot MECH AI

Xếp hạng kiến trúc tổng hợp dựa trên cân bằng 4 tiêu chí: **hiệu năng phân loại (F1-Macro & Accuracy)**, **tốc độ suy luận (ms/ảnh)**, **độ ổn định (chênh lệch Validation–Test)** và **tài nguyên lưu trữ/RAM (`checkpoint_size_mb`)**:

| Hạng | Kiến trúc | Điểm tổng hợp | Infer TB (ms/ảnh) | Kích thước Checkpoint TB (MB) |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `efficientnet_b0` | 0.8959 | 14.08 | 46.56 |
| 2 | `mobilenet_v2` | 0.8841 | 11.96 | 26.05 |
| 3 | `resnet50` | 0.8633 | 40.13 | 269.84 |
| 4 | `densenet121` | 0.8605 | 38.04 | 80.65 |
| 5 | `vgg16` | 0.7597 | 102.90 | 1537.28 |

- **Kiến trúc đề xuất triển khai**: **`efficientnet_b0`**.
- **Lưu ý triển khai cho Chatbot**: Vì 3 dataset có tập nhãn độc lập (8, 16 và 24 lớp), ở Giai đoạn 6–8 khi tích hợp vào ứng dụng Streamlit/Chatbot có thể ưu tiên dùng mô hình tốt nhất của **`dataset_1`** (24 lớp dụng cụ cơ khí chi tiết nhất, phù hợp nhận diện từng loại cờ-lê, kìm, tua-vít, búa) hoặc bộ suy luận chọn dataset phù hợp với tập dụng cụ mục tiêu; đồng thời cân nhắc chi phí VRAM/CPU của kiến trúc được chọn.

---

## 5. Danh sách biểu đồ và ma trận nhầm lẫn đã xuất

- Tổng số Confusion Matrix PNG: **15** (lưu tại `results/confusion_matrix/`).
- Tổng số biểu đồ Loss & Comparison PNG: **7** (lưu tại `results/charts/`).
