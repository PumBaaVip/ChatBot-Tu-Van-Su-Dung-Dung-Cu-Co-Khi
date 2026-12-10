# BÁO CÁO NGHIÊN CỨU VÀ ĐỀ XUẤT 3 BỘ DỮ LIỆU (DATASET_REPORT)

**Dự án:** MECH AI – Intelligent Mechanical Tools Assistant  
**Mục tiêu:** Lựa chọn 3 bộ dữ liệu hình ảnh **độc lập hoàn toàn** (không gộp chung) để huấn luyện và đánh giá 5 kiến trúc Deep Learning (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16`) — tổng cộng 15 lượt thực nghiệm.

---

## 1. Bảng so sánh tổng hợp 3 bộ dữ liệu chính thức

| Tiêu chí | Dataset 1 (**Dataset chính**) | Dataset 2 | Dataset 3 |
| :--- | :--- | :--- | :--- |
| **Tên bộ dữ liệu** | **Hardware Tools Complete Dataset** (v2) | **Mechanical Tools Classification Dataset** | **Tool Safety Dataset** |
| **Nguồn lưu trữ** | Mendeley Data | Kaggle | Hugging Face Datasets |
| **Đường dẫn chính thức** | https://data.mendeley.com/datasets/gmjkzdxhc6/2 (DOI: `10.17632/gmjkzdxhc6.2`) | https://www.kaggle.com/datasets/salmaneunus/mechanical-tools-dataset | https://huggingface.co/datasets/akameswa/tool-safety-dataset |
| **Tác giả / Đơn vị** | Mark Protik Mondol et al. | Salman Ibne Eunus | `akameswa` (ảnh nền từ Roboflow Universe `objectdetection-w4liy/object_detection_2-j9tgq`) |
| **Giấy phép (License)** | **CC BY 4.0** | **Data files © Original Authors** *(theo metadata Kaggle)* | **MIT** |
| **Loại nhãn gốc** | Object Detection (COCO JSON Bounding Boxes) | Image Classification (thư mục theo lớp + tệp CSV nhãn) | Object Detection (Parquet chứa ảnh gốc + bounding box `[x1, y1, x2, y2]` theo lớp) |
| **Số lượng ảnh công bố** | `4,633` ảnh gốc (`ML_Hardware_Tools_Raw_COCO/`, xác minh thực tế `5,266` instances) và `12,481` ảnh tăng cường *(không dùng bản tăng cường)* | Dung lượng nén ~`651 MB` (`683,185,368 bytes`); số ảnh & lớp sẽ xác minh trực tiếp bằng script sau khi tải vào `data/raw/dataset_2/` | `7,458` ảnh (`7,188` train + `270` valid, ~`1.74 GiB` Parquet) |
| **Số lượng lớp & Nhãn chính** | **24 lớp** cân bằng (`217–224` instances/lớp): `Adjustable Wrench`, `Allen Key`, `Allen Key Set`, `Bolt`, `Brush`, `Claw Hammer`, `Cutting Pliers`, `Flathead Screwdriver`, `Hand Saw`, `Knife`, `Nail`, `Needle-Nose Pliers`, `Non Adjustable Wrench`, `Nut`, `PTFE Thread Seal Tape`, `Phillips Screwdriver`, `Regular Pliers`, `Scissors`, `Screw`, `Steel Ruler`, `Tape Measure`, `Utility Cutter`, `Vernier Calipers`, `Voltage Tester` | Các lớp công cụ & vật tư xưởng (`hammer`, `wrench`, `pliers`, `screwdriver`, `ropes`, `toolbox`, `gasoline can`, ...) — thống kê chính xác sau khi tải | **16 lớp dụng cụ** (`Wrench`, `Adjustable spanner`, `Screwdriver`, `Hammer`, `Ratchet`, `Gas wrench`, `Needle-nose pliers`, `Pliers`, `Cutting pliers`, `Tape measure`, `Utility knife`, `Calipers`, `Backsaw`, `Drill`, `Handsaw`, `Gun`) + trường `Hand` *(thống kê thực tế bằng script sau trích xuất)* |
| **Cách dùng cho Image Classification** | **Chuyển đổi hợp lệ** (chia theo ảnh nguồn trước, sau đó crop bounding box từ `Raw_COCO`) | **Trực tiếp** (tổ chức theo thư mục lớp) | **Chuyển đổi hợp lệ** (chia theo ảnh nguồn trước, sau đó crop bounding box, lọc bỏ nhãn không phải dụng cụ `Hand` nếu có) |
| **Vai trò trong đồ án** | **Dataset chính** triển khai vào ứng dụng MECH AI | Dataset đối chứng 1 (nhãn phân loại trực tiếp theo thư mục) | Dataset đối chứng 2 (nhiều dụng cụ cầm tay/điện cầm tay như `Drill`, `Ratchet`, `Backsaw`, `Calipers` + tri thức an toàn kèm theo) |

*(Ghi chú cập nhật: Đường dẫn cũ `linkedai/tools-linkedai` đã bị loại bỏ do trả về `HTTP 404 Not Found` trên Kaggle; `akameswa/tool-safety-dataset` là phương án đề xuất thay thế đã xác minh `HTTP 200`, đang chờ xác nhận trước khi tải).*

---

## 2. Phân tích chi tiết & Lý do chọn Dataset chính

### 2.1. Dataset 1: Hardware Tools Complete Dataset (Mendeley Data) — **Dataset Chính**
- **Ưu điểm:**
  - Có **DOI học thuật chính thức** (`10.17632/gmjkzdxhc6.2`) và giấy phép **CC BY 4.0**.
  - Chụp từ nhiều thiết bị di động trong môi trường xưởng thật, bao phủ **24 lớp** dụng cụ và chi tiết lắp xiết cân bằng tốt.
- **Chống Data Leakage:**
  - Chỉ sử dụng `ML_Hardware_Tools_Raw_COCO/` (`4,633` ảnh gốc), loại bỏ hoàn toàn gói `Augmented`.
  - Thực hiện chia `train / val / test` trên **ảnh gốc** trước khi crop từng bounding box (đã thực hiện xong ở Giai đoạn 3 phần Dataset 1 với `5,173` mẫu `224x224 RGB`, `0` trùng lặp chéo).

### 2.2. Dataset 2: Mechanical Tools Classification Dataset (Kaggle)
- **Ưu điểm:**
  - Là bộ dữ liệu **Image Classification thuần túy** theo thư mục lớp, đưa thẳng vào pipeline tiền xử lý mà không cần crop bounding box.
- **Lưu ý:** Cần tự tải từ Kaggle vào `data/raw/dataset_2/` và chạy `scripts/inspect_datasets.py` để xác minh số lượng ảnh thực tế từng lớp, loại bỏ ảnh lỗi/trùng lặp và các lớp không phải dụng cụ nếu cần.

### 2.3. Dataset 3: Tool Safety Dataset (Hugging Face - `akameswa/tool-safety-dataset`)
- **Ưu điểm:**
  - Giấy phép **`MIT`** minh bạch, tải trực tiếp qua HTTPS từ Hugging Face (`data/train-*.parquet`, `data/valid-*.parquet`) không phụ thuộc tài khoản Kaggle.
  - Bổ sung nhiều loại dụng cụ cơ khí chuyên sâu chưa có ở Dataset 1 như `Drill` (máy khoan), `Ratchet` (cần siết lực/tự động), `Backsaw` (cưa lọng/cưa lưng), `Gas wrench`, kèm metadata an toàn/PPE tham khảo cho kho tri thức RAG.
- **Cách chuyển đổi hợp lệ sang Image Classification:**
  - Trích xuất ảnh gốc từ cột `image` và chuẩn hóa các bounding box `[x1, y1, x2, y2]` sang chuẩn COCO `[x, y, width, height]` (`_annotations.coco.json`).
  - Thực hiện chia `train / val / test` theo **ảnh nguồn** trước khi crop từng bounding box, đảm bảo tuyệt đối không có data leakage giữa các tập.

---

## 3. Quy tắc xử lý nhãn & Class Mapping riêng biệt

1. **Không gộp 3 bộ dữ liệu:** Mỗi bộ dữ liệu được lưu độc lập tại `data/raw/dataset_1/`, `data/raw/dataset_2/`, `data/raw/dataset_3/`.
2. **Class Mapping riêng:** Mỗi dataset có `models/<dataset>/class_mapping.json` riêng (`class_index <-> raw_label_name <-> vietnamese_display_name`).

---

## 4. Hướng dẫn tự tải Dataset 2 từ Kaggle (bảo mật token cá nhân)

Bạn tự cấu hình Kaggle trên máy cá nhân (không chia sẻ nội dung `kaggle.json` hay API token ra ngoài) theo một trong hai cách:

### Cách 1: Tải thủ công qua trình duyệt
1. Đăng nhập Kaggle trên trình duyệt.
2. Tải **Dataset 2** tại https://www.kaggle.com/datasets/salmaneunus/mechanical-tools-dataset và giải nén toàn bộ nội dung vào `C:\DoAn2_CHATBOT\data\raw\dataset_2\`.

### Cách 2: Tải bằng Kaggle CLI trên máy cá nhân
1. Trên Kaggle vào **Settings → API → Create New Token** để tải tệp `kaggle.json` và đặt vào `C:\Users\<TenNguoiDung>\.kaggle\kaggle.json`.
2. Cài `kaggle` vào `.venv` và chạy:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install kaggle
   python scripts/download_datasets.py --dataset dataset_2
   python scripts/inspect_datasets.py
   ```
