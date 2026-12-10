# BÁO CÁO TIỀN XỬ LÝ DỮ LIỆU (DATA_PREPROCESSING_REPORT)

**Dự án:** MECH AI – Intelligent Mechanical Tools Assistant  
**Giai đoạn:** Giai đoạn 3 – Tiền xử lý độc lập 3 bộ dữ liệu

---

## 1. Quy trình tiền xử lý chuẩn hóa cho từng bộ dữ liệu

Mỗi bộ dữ liệu (`dataset_1`, `dataset_2`, `dataset_3`) được xử lý **hoàn toàn độc lập**, không gộp mẫu và không sửa đổi dữ liệu gốc trong `data/raw/`.

1. **Kiểm tra & làm sạch ảnh (`src/preprocessing/validator.py`)**:
   - Kiểm tra phần mở rộng hợp lệ (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), loại bỏ tệp 0 byte, tệp không giải mã được hoặc có cạnh nhỏ hơn `32 px`.
   - Khử trùng lặp 2 tầng trước khi chia tập:
     - **SHA-256**: Loại bỏ ảnh trùng lặp tuyệt đối từng byte.
     - **dHash (Perceptual Difference Hash)**: Loại bỏ ảnh gần giống nhau về mặt trực quan để tránh rò rỉ dữ liệu giữa `train`, `val`, `test`.
2. **Chuyển đổi dữ liệu Object Detection → Image Classification (khi cần)**:
   - Với dataset có chú thích COCO (`dataset_1`, `dataset_3`): thực hiện **chia `train / val / test` theo ảnh gốc trước**, sau đó mới cắt (crop) từng bounding box kèm lề `10%` (loại bỏ box `< 32x32 px`). Điều này đảm bảo các đối tượng cắt ra từ cùng một ảnh gốc **không bao giờ** xuất hiện ở hai tập khác nhau.
3. **Chuẩn hóa không gian màu & kích thước (`src/preprocessing/transforms.py`)**:
   - Sửa hướng xoay theo thẻ EXIF (`ImageOps.exif_transpose`), chuyển toàn bộ ảnh sang **RGB**, chuẩn hóa kích thước **`224x224`** bằng nội suy `BICUBIC`.
4. **Chuẩn hóa Tensor theo từng kiến trúc & pretrained weights**:
   - Cả 5 kiến trúc (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16`) trong PyTorch/torchvision pretrained ImageNet dùng chuẩn **RGB**, đưa về `[0, 1]` và chuẩn hóa với `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)` (`EfficientNetB0` dùng nội suy `bicubic`, 4 kiến trúc còn lại dùng `bilinear`).
5. **Data Augmentation (CHỈ áp dụng cho tập Train)**:
   - `RandomResizedCrop(224x224, scale=(0.82, 1.0))`
   - `RandomHorizontalFlip(p=0.5)`
   - `RandomRotation(degrees=15)`
   - `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03)`
   - Tập `Validation` và `Test` **chỉ dùng** `Resize(224x224) + ToTensor + Normalize`, tuyệt đối không augmentation.
6. **Chiến lược chia dữ liệu (70% Train / 15% Validation / 15% Test)**:
   - Thực hiện chia phân tầng (stratified) theo từng lớp trên danh sách **ảnh nguồn đã khử trùng lặp**, dùng `random_seed = 42`.
   - Với `dataset_1` (`Hardware Tools Complete Dataset v2`): bản gốc `ML_Hardware_Tools_Raw_COCO/` có 4,633 ảnh chia theo tỷ lệ ~56.5% / 21.7% / 21.8% (2,616 / 1,004 / 1,013) và đã được xác minh `0` ảnh trùng lặp SHA-256 giữa các tập. Để thống nhất thực nghiệm theo yêu cầu `70% / 15% / 15%`, pipeline gộp danh sách ảnh nguồn gốc đã làm sạch (không đụng tới bản Augmented), rồi chia lại stratified theo ảnh nguồn theo tỷ lệ `70% / 15% / 15%` với `seed = 42` và lưu `split_manifest.csv` để tái lập 100%.
   - Nếu một lớp có số ảnh nguồn quá nhỏ (`< 7`), thuật toán tự động điều chỉnh giữ tối thiểu mẫu ở `train/val/test` và ghi chú minh bạch trong `preprocessing_stats.json`.
7. **Tạo Class Mapping riêng & lưu tái lập**:
   - Mỗi dataset lưu riêng `models/<dataset>/class_mapping.json`, `data/splits/<dataset>/split_manifest.csv` và `preprocessing_stats.json`.

---

## 2. Số liệu thực tế theo từng bộ dữ liệu

*(Bảng dưới đây chỉ ghi nhận số liệu đã chạy kiểm chứng thực tế; các tập chưa đủ điều kiện chạy được đánh dấu rõ ràng, không suy đoán số liệu).*

| Dataset | Trạng thái hiện tại | Ảnh nguồn gốc hợp lệ | Mẫu/Box bị loại (`< 32 px` hoặc lỗi) | Ảnh trùng lặp đã loại | Tổng mẫu sau xử lý (224x224 RGB) | Train (~70%) | Validation (~15%) | Test (~15%) | Số lớp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dataset_1** (`Hardware Tools Complete`) | **Đã hoàn tất tiền xử lý thực tế** | 4,592 / 4,633 ảnh nguồn | 93 boxes `< 32 px` | 0 | **5,173** | **3,642** (70.4%) | **771** (14.9%) | **760** (14.7%) | 24 |
| **dataset_2** (`Mechanical Tools Classification`) | **Đã hoàn tất tiền xử lý thực tế** | 7,371 / 7,527 ảnh nguồn | 0 | 156 (`SHA-256` & `dHash 256-bit`) | **7,371** | **5,157** (70.0%) | **1,107** (15.0%) | **1,107** (15.0%) | 8 |
| **dataset_3** (`Tool Safety Dataset` - Parquet) | **Đã hoàn tất tiền xử lý thực tế** | 7,423 / 7,458 ảnh nguồn | 2,487 boxes `< 32 px` *(đã lọc bỏ `Hand`)* | 3 | **25,438** | **17,797** (70.0%) | **3,829** (15.0%) | **3,812** (15.0%) | 16 |

### Ghi chú kiểm chứng thực tế cả 3 dataset:
- **Dataset 1**: Đã xác minh **0 ảnh nguồn trùng chéo** giữa `train / val / test` (`Overlap = 0`). `41` ảnh nguồn chỉ có box `< 32 px` và `93` boxes nhỏ `< 32 px` đã được lọc. Biểu đồ: `results/charts/dataset_1_*.png`, mapping: `models/dataset_1/class_mapping.json`.
- **Dataset 2**: Sử dụng thư mục chuẩn `Mechanical Tools Image dataset/` (`7,527` ảnh gốc, tránh gộp trùng `train_data`/`train_data_V2`/`validation_data_V2`). Đã loại `156` ảnh trùng lặp nội bộ trước khi chia `70/15/15` → `7,371` ảnh (`5,157 / 1,107 / 1,107`). Lưu ý: tập gốc gồm 8 lớp (`Gasoline Can`, `Hammer`, `Pebbels`, `Rope`, `Screw Driver`, `Toolbox`, `Wrench`, `pliers`), giữ nguyên toàn bộ nhãn chuẩn của benchmark và lưu `class_mapping.json` riêng. Biểu đồ: `results/charts/dataset_2_*.png`.
- **Dataset 3**: Trích xuất trực tiếp từ 5 tệp `.parquet` (`7,458` ảnh nguồn), loại bỏ nhãn không phải dụng cụ (`Hand`), loại `3` ảnh nguồn trùng lặp và `2,487` bounding boxes `< 32 px`, chia `70/15/15` **theo ảnh nguồn trước khi crop** (`Overlap = 0` giữa `train/val/test`), thu được `25,438` mẫu `224x224 RGB` (`17,797 / 3,829 / 3,812`) thuộc `16` lớp dụng cụ. Biểu đồ: `results/charts/dataset_3_*.png`, mapping: `models/dataset_3/class_mapping.json`.
