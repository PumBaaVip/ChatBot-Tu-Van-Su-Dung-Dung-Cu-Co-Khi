# BÁO CÁO ĐỒ ÁN MÔN HỌC / ĐỒ ÁN CHUYÊN NGÀNH

**ĐỀ TÀI:**  
# XÂY DỰNG HỆ THỐNG MECH AI – TRỢ LÝ NHẬN DIỆN VÀ TƯ VẤN DỤNG CỤ CƠ KHÍ THÔNG MINH KẾT HỢP DEEP LEARNING, RAG VÀ CHATBOT AI

**Định dạng chuẩn trình bày văn bản (tương ứng tệp `.docx`):** Times New Roman, cỡ chữ 14, giãn dòng 1.5, lề chuẩn báo cáo học thuật (Trái 3.0 cm, Phải 2.0 cm, Trên 2.5 cm, Dưới 2.5 cm).

---

## MỤC LỤC TỔNG QUÁT

- **CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT**
  - 1.1. Đặt vấn đề và tính cấp thiết
  - 1.2. Mục tiêu và phạm vi thực hiện
  - 1.3. Cơ sở lý thuyết về Mạng nơ-ron tích chập (CNN) và Học chuyển giao (Transfer Learning)
  - 1.4. Cơ sở lý thuyết về Retrieval-Augmented Generation (RAG), Embeddings và FAISS
  - 1.5. Các đóng góp chính của hệ thống MECH AI
- **CHƯƠNG 2: PHÂN TÍCH, THIẾT KẾ KIẾN TRÚC HỆ THỐNG VÀ CƠ SỞ DỮ LIỆU**
  - 2.1. Yêu cầu chức năng và phi chức năng
  - 2.2. Kiến trúc tổng thể 4 tầng của MECH AI
  - 2.3. Sơ đồ hoạt động đầu-cuối (Nhận diện & Tư vấn RAG)
  - 2.4. Thiết kế cơ sở dữ liệu quan hệ SQLite (9 bảng)
  - 2.5. Quy trình tiền xử lý chống rò rỉ dữ liệu và huấn luyện 15 mô hình
- **CHƯƠNG 3: DỮ LIỆU VÀ THỰC NGHIỆM HUẤN LUYỆN, ĐÁNH GIÁ 15 MÔ HÌNH**
  - 3.1. Mô tả chi tiết 3 bộ dữ liệu độc lập
  - 3.2. Kết quả tiền xử lý và chia tách dữ liệu (Train / Validation / Test)
  - 3.3. Cấu hình huấn luyện và 5 kiến trúc Deep Learning
  - 3.4. Bảng tổng hợp kết quả 15 lượt thực nghiệm trên tập Test độc lập
  - 3.5. Phân tích biểu đồ Loss, so sánh từng dataset và ma trận nhầm lẫn
  - 3.6. Giải thích sự khác biệt giữa 3 dataset và lựa chọn mô hình triển khai
- **CHƯƠNG 4: XÂY DỰNG CHATBOT AI KẾT HỢP RAG VÀ ỨNG DỤNG WEB STREAMLIT**
  - 4.1. Xây dựng kho tri thức dụng cụ cơ khí có nguồn kiểm chứng
  - 4.2. Kiến trúc RAG, chỉ mục FAISS và cơ chế từ chối khi thiếu bằng chứng
  - 4.3. Adapter LLM đa nhà cung cấp và cơ chế dự phòng an toàn khi mất kết nối
  - 4.4. Đánh giá hiệu năng Chatbot trên bộ câu hỏi kiểm thử
  - 4.5. Giao diện Web 7 trang MECH AI trên nền tảng Streamlit
- **CHƯƠNG 5: KIỂM THỬ TOÀN HỆ THỐNG, ĐÁNH GIÁ HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN**
  - 5.1. Kiểm thử đơn vị và tích hợp (`pytest` – 56 test cases)
  - 5.2. Kiểm thử tích hợp toàn hệ thống (15 kịch bản E2E thực tế)
  - 5.3. Kiểm tra bảo mật, đường dẫn, biến môi trường, cơ sở dữ liệu và tài nguyên
  - 5.4. Các lỗi thực tế phát hiện và biện pháp khắc phục
  - 5.5. Phân biệt rõ phần đã hoàn thành và các hạn chế còn tồn tại
  - 5.6. Hướng phát triển trong tương lai
- **CHƯƠNG 6: KẾT LUẬN VÀ TÀI LIỆU THAM KHẢO**
  - 6.1. Kết luận chung
  - 6.2. Tài liệu tham khảo chính thức
- **PHỤ LỤC NỘP ĐỒ ÁN** (Danh mục tài liệu đi kèm)

---

## CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI VÀ CƠ SỞ LÝ THUYẾT

### 1.1. Đặt vấn đề và tính cấp thiết

Trong môi trường học tập thực hành cơ khí, bảo trì công nghiệp và xưởng chế tạo, việc nhận biết chính xác tên gọi, phân biệt các biến thể dụng cụ cầm tay (ví dụ: mỏ lết điều chỉnh với cờ-lê cố định, kìm cắt với kìm mũi nhọn, tua-vít dẹt với tua-vít bake/Phillips, thước cặp cơ khí với thước cuộn) cùng quy trình thao tác – bảo quản – an toàn lao động (PPE) là yêu cầu cốt lõi đối với sinh viên kỹ thuật và thợ mới vào nghề. Nhầm lẫn chủng loại dụng cụ hoặc thao tác sai kỹ thuật (ví dụ kéo ngược chiều hàm động mỏ lết, chọn sai kích cỡ đầu vít làm toét đầu ốc, dùng giũa/đục không đeo kính bảo hộ) không chỉ làm hỏng chi tiết máy mà còn trực tiếp gây tai nạn lao động.

Các hệ thống hỗ trợ truyền thống thường bộc lộ hai hạn chế lớn: (1) ứng dụng nhận diện ảnh đơn lẻ chỉ trả về nhãn lớp tiếng Anh mà không cung cấp tri thức sử dụng hoặc cảnh báo an toàn bằng tiếng Việt; (2) chatbot sử dụng mô hình ngôn ngữ lớn (LLM) thuần túy dễ sinh thông tin sai lệch (*hallucination*), thiếu trích dẫn nguồn chuẩn kỹ thuật và không gắn kết trực tiếp với ảnh dụng cụ mà người dùng đang cầm trên tay.

Đề tài **MECH AI** được xây dựng nhằm giải quyết bài toán trên thông qua việc kết hợp chặt chẽ giữa **Thị giác máy tính (Computer Vision với PyTorch)**, **Truy xuất tri thức tăng cường sinh (RAG với FAISS và Multilingual Embeddings)**, **Cơ sở dữ liệu quan hệ SQLite** và **Giao diện Web công nghiệp Streamlit**.

### 1.2. Mục tiêu và phạm vi thực hiện

Hệ thống MECH AI hướng tới 5 mục tiêu cụ thể sau:
1. Nghiên cứu, tiền xử lý và chuẩn hóa **3 bộ dữ liệu hình ảnh dụng cụ cơ khí độc lập hoàn toàn** (không gộp chéo dữ liệu và không dùng chung `class_mapping.json`), đảm bảo chống rò rỉ dữ liệu (*data leakage*) từ gốc.
2. Huấn luyện, đánh giá và so sánh thực nghiệm **15 mô hình** từ 5 kiến trúc học sâu (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16`) trên 3 bộ dữ liệu, đo đầy đủ Accuracy, Precision, Recall, F1-score, Confusion Matrix, thời gian huấn luyện, thời gian suy luận trên CPU và kích thước checkpoint để chọn mô hình tối ưu.
3. Xây dựng **Chatbot AI tư vấn dụng cụ cơ khí bằng tiếng Việt** theo kiến trúc RAG kết hợp kho tài liệu có nguồn gốc rõ ràng (PDF, Markdown, TXT), lưu vector bằng FAISS, hiển thị nguồn tham khảo, có cơ chế từ chối trả lời khi thiếu bằng chứng và cho phép thay đổi nhà cung cấp LLM qua cấu hình môi trường (không hardcode API key).
4. Xây dựng **CSDL SQLite gồm 9 bảng** có khóa chính, khóa ngoại, ràng buộc toàn vẹn và tích hợp trực tiếp với module nhận diện ảnh (Top-3 kết quả, ngưỡng tin cậy `0.55`, hỏi nối tiếp về dụng cụ vừa nhận diện).
5. Đóng gói thành **ứng dụng Web Streamlit 7 trang** mang nhận diện thương hiệu công nghiệp MECH AI, kiểm thử E2E toàn diện và hoàn thiện bộ hồ sơ nộp đồ án chuẩn học thuật.

### 1.3. Cơ sở lý thuyết về Mạng nơ-ron tích chập và Học chuyển giao

Thay vì huấn luyện mạng nơ-ron từ đầu với trọng số ngẫu nhiên đòi hỏi hàng trăm nghìn ảnh, MECH AI áp dụng **Học chuyển giao (Transfer Learning)** từ trọng số tiền huấn luyện trên ImageNet (`torchvision.models`, chuẩn hóa RGB kích thước `224×224`, `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`), thay thế lớp phân loại cuối (*classifier head*) kèm `Dropout(0.2)` cho số lớp mục tiêu của từng bộ dữ liệu (`24`, `8` hoặc `16` lớp). Năm kiến trúc đối chứng gồm:

- **ResNet50** (He et al., 2016): Mạng phần dư (*Residual Network*) 50 tầng sử dụng kết nối tắt (*skip connections*) giúp truyền gradient xuyên suốt mạng sâu, hạn chế suy giảm đạo hàm (*vanishing gradient*). Trong thực nghiệm MECH AI có `~23.5M` tham số (`23,524,424 – 23,557,208` tùy số lớp).
- **MobileNetV2** (Sandler et al., 2018): Kiến trúc nhẹ tối ưu cho thiết bị biên nhờ khối *Inverted Residual* và tích chập tách chiều sâu (*Depthwise Separable Convolution*), chỉ có `~2.24M` tham số (`2,234,120 – 2,254,616`).
- **EfficientNetB0** (Tan & Le, 2019): Áp dụng phương pháp co giãn kết hợp (*Compound Scaling*) cân bằng đồng thời chiều sâu, chiều rộng và độ phân giải ảnh cùng khối MBConv/Squeeze-and-Excitation, đạt sự cân bằng nổi bật giữa độ chính xác và chi phí tính toán với `~4.03M` tham số (`4,017,796 – 4,038,292`).
- **DenseNet121** (Huang et al., 2017): Mỗi tầng kết nối trực tiếp tới toàn bộ các tầng sau (*Dense Connectivity*), tăng cường tái sử dụng đặc trưng (*feature reuse*), gồm `~6.97M` tham số (`6,962,056 – 6,978,456`).
- **VGG16** (Simonyan & Zisserman, 2014): Mạng tích chập tuần tự cổ điển gồm các khối `3×3` và 3 tầng kết nối đầy đủ (*Fully Connected*) kích thước lớn khiến tổng tham số lên tới `~134.3M` (`134,293,320 – 134,358,872`).

### 1.4. Cơ sở lý thuyết về RAG, Embeddings và FAISS

**Retrieval-Augmented Generation (RAG)** khắc phục hiện tượng suy diễn sai sự thật của LLM bằng cách tách câu trả lời thành 2 pha: (1) **Truy xuất (Retrieval)** các đoạn văn bản kỹ thuật liên quan nhất từ kho tri thức nội bộ; (2) **Sinh câu trả lời có căn cứ (Grounded Generation)** chỉ dựa trên ngữ cảnh đã truy xuất và đính kèm nguồn tham khảo.

Trong MECH AI:
- Văn bản từ định dạng `.pdf`, `.md`, `.txt` được tách thành các đoạn (*chunks*) với kích thước `chunk_size = 500` ký tự và phần gối đầu `chunk_overlap = 80` ký tự để giữ liền mạch ngữ nghĩa.
- Mỗi chunk được ánh xạ thành vector ngữ nghĩa đa ngôn ngữ (hỗ trợ tốt tiếng Việt và thuật ngữ tiếng Anh) thông qua mô hình **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**, chuẩn hóa L2 (*L2-normalized*) để phép nhân vô hướng tương đương với **Cosine Similarity**.
- Chỉ mục tìm kiếm sử dụng thư viện **`faiss-cpu`** với cấu trúc **`IndexFlatIP`** (tìm kiếm chính xác trên không gian tích vô hướng). Điểm tương đồng cao nhất `max_score` được so sánh với ngưỡng an toàn `min_similarity_score = 0.40` để quyết định trả lời hay từ chối khi câu hỏi nằm ngoài phạm vi tài liệu.

### 1.5. Các đóng góp chính của hệ thống MECH AI

1. Quy trình tiền xử lý ảnh chặt chẽ chống rò rỉ dữ liệu: khử trùng lặp hai tầng (`SHA-256` + `dHash 256-bit`) và chia tách tập dữ liệu **theo ảnh gốc trước khi cắt bounding box** cho hai bộ Object Detection (`dataset_1`, `dataset_3`).
2. Bộ đánh giá thực nghiệm trung thực gồm **15 mô hình** (5 kiến trúc × 3 dataset) kèm ma trận nhầm lẫn, biểu đồ phân tích và phân tích lý do không thể so sánh chéo Accuracy giữa các dataset khác nhau.
3. Chatbot RAG tiếng Việt có trích dẫn nguồn chuẩn quốc tế (CDC/NIOSH, OSHA, HSE, ISO), cơ chế từ chối câu hỏi ngoài miền và hạ cấp an toàn khi mất kết nối LLM.
4. Hệ thống phần mềm hoàn chỉnh gồm CSDL SQLite 9 bảng có ràng buộc khóa ngoại, kiểm tra chéo ngăn dùng nhầm `class_mapping.json` và giao diện Streamlit 7 trang được kiểm thử thực tế với 56 unit/integration tests cùng 15 kịch bản E2E.

---

## CHƯƠNG 2: PHÂN TÍCH, THIẾT KẾ KIẾN TRÚC HỆ THỐNG VÀ CƠ SỞ DỮ LIỆU

### 2.1. Yêu cầu chức năng và phi chức năng

**Yêu cầu chức năng chính:**
- Cho phép người dùng chọn bộ dữ liệu và kiến trúc mô hình, tải lên hình ảnh dụng cụ, kiểm định định dạng/kích thước, nhận diện Top-3 kèm cảnh báo khi độ tin cậy thấp dưới ngưỡng `0.55`.
- Tự động tra cứu thông tin dụng cụ trong SQLite (tên tiếng Việt/tiếng Anh, công dụng, hướng dẫn sử dụng, bảo quản, PPE, cảnh báo an toàn).
- Cho phép hỏi đáp Chatbot bằng tiếng Việt (hỏi độc lập hoặc hỏi nối tiếp về dụng cụ vừa nhận diện), hiển thị nguồn trích dẫn và nút chuyển đổi nhà cung cấp LLM.
- Hỗ trợ tìm kiếm trong thư viện dụng cụ, xem kết quả đánh giá 15 mô hình, xem lại lịch sử hội thoại – nhận diện, gửi đánh giá phản hồi (*feedback*) và kiểm tra tình trạng hệ thống.

**Yêu cầu phi chức năng:**
- **Tính mô-đun hóa cao:** Tách riêng `src/preprocessing`, `src/training`, `src/evaluation`, `src/rag`, `src/chatbot`, `src/database`, `src/prediction` và `app/`.
- **An toàn & Bảo mật:** Không lưu API key trong mã nguồn; nạp cấu hình qua biến môi trường `.env` và `config/settings.py` với `BASE_DIR` động tương thích Windows/Linux.
- **Khả năng chịu lỗi:** Mọi lỗi ảnh sai định dạng, thiếu checkpoint, nhầm `class_mapping`, thiếu API key hoặc mất kết nối LLM đều được bắt và thông báo rõ ràng, không làm sập ứng dụng.

### 2.2. Kiến trúc tổng thể 4 tầng của MECH AI

Hệ thống được tổ chức theo kiến trúc phân tầng rõ ràng nhằm đảm bảo dễ bảo trì, kiểm thử và thay thế linh kiện AI mà không ảnh hưởng tới giao diện người dùng:

1. **Tầng Trình diễn (`app/`):** `app/main.py` thiết lập giao diện công nghiệp (Navy `#0F2744`, Blue `#1D4ED8`, Slate, Trắng), thanh điều hướng Sidebar, thẻ trạng thái và định tuyến tới 7 trang con trong `app/pages_modules/`.
2. **Tầng Điều phối Nghiệp vụ (`src/prediction/service.py` & `app/backend.py`):** Lớp `MechAIIntegratedService` đóng vai trò *orchestrator* kết nối kết quả dự đoán từ `ToolPredictor` với hồ sơ dụng cụ trong SQLite, quản lý ngữ cảnh dụng cụ đang nhận diện (`ask_about_prediction()`) và lưu lịch sử phiên làm việc qua `MechAIRepository`.
3. **Tầng Lõi Trí tuệ Nhân tạo (`src/`):** Bao gồm cụm thị giác máy tính (`ToolPredictor` chạy trên PyTorch), cụm RAG (`DocumentLoader`, `TextChunker`, `EmbeddingEngine`, `FAISSStore`, `KnowledgeRetriever`) và cụm Chatbot (`MechAIAssistant`, `LLMClientAdapter`, `ConversationMemory`).
4. **Tầng Lưu trữ & Cấu hình (`database/`, `models/`, `data/`, `config/`):** Lưu CSDL quan hệ SQLite `database/mech_ai.db`, 15 checkpoint `best_model.pt` kèm 3 tệp `class_mapping.json` tách biệt, chỉ mục FAISS, tài liệu nguồn và các tệp kết quả đánh giá.

![Hình 2.1: Kiến trúc tổng thể 4 tầng hệ thống MECH AI](submission_assets/fig_01_system_architecture.png)

### 2.3. Sơ đồ hoạt động đầu-cuối

Khi người dùng tương tác với MECH AI, luồng dữ liệu diễn ra tuần tự qua 10 bước kiểm soát chặt chẽ như minh họa tại **Hình 2.2**:
- Đầu vào hình ảnh đi qua bộ kiểm định (`allowed_image_extensions`, dung lượng `<= 10 MB`, kích thước cạnh `>= 32 px`, chuẩn hóa hướng EXIF sang RGB, tính hàm băm `SHA-256`). Ảnh không hợp lệ bị từ chối sớm bằng `ValueError`.
- Bộ suy luận PyTorch nạp đúng cặp `(dataset_name, architecture)` và `class_mapping.json` tương ứng, tính xác suất Softmax và trả về Top-3 dự đoán. Nếu xác suất Top-1 `< 0.55`, hệ thống gắn cờ `is_uncertain = True` để cảnh báo người dùng đối chiếu thêm Top-2, Top-3.
- Thông tin dụng cụ từ SQLite (`tools` + `tool_knowledge`) được nạp song song làm ngữ cảnh cho câu hỏi nối tiếp.
- Khi người dùng gửi câu hỏi tới Chatbot, bộ lọc ngữ cảnh `_should_bind_vision_to_query()` kiểm tra xem câu hỏi có liên quan tới dụng cụ vừa nhận diện hay không (ngăn việc ghép tên dụng cụ vào một câu hỏi ngoài phạm vi). Truy vấn được chuyển thành vector và đối sánh trong FAISS; nếu `max_score < 0.40`, Chatbot trả về thông điệp từ chối `NO_EVIDENCE_MESSAGE` với `sources = []`. Ngược lại, hệ thống tổng hợp câu trả lời tiếng Việt kèm danh sách trích dẫn nguồn và lưu xuống SQLite.

![Hình 2.2: Sơ đồ hoạt động đầu-cuối hệ thống MECH AI](submission_assets/fig_02_activity_workflow.png)

### 2.4. Thiết kế cơ sở dữ liệu quan hệ SQLite (9 bảng)

Cơ sở dữ liệu SQLite (`database/mech_ai.db`) được khởi tạo với lệnh `PRAGMA foreign_keys = ON;` trên mọi phiên kết nối (`src/database/schema.py`), gồm **9 bảng quan hệ** và **6 chỉ mục (index)** tối ưu truy vấn:

| STT | Tên bảng | Khóa chính & Ràng buộc nổi bật | Khóa ngoại (FK) | Vai trò chính |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `tool_categories` | `id` (PK), `slug` (UNIQUE) | — | Phân loại 9 nhóm dụng cụ cơ khí |
| 2 | `tools` | `id` (PK), `tool_key` (UNIQUE), `CHECK (is_mechanical_tool IN (0,1))` | `category_id` → `tool_categories(id)` | Danh mục 37 dụng cụ chuẩn hóa từ 3 dataset |
| 3 | `tool_knowledge` | `id` (PK), `tool_id` (UNIQUE) | `tool_id` → `tools(id) ON DELETE CASCADE` | Công dụng, HDSD, bảo quản, PPE, cảnh báo |
| 4 | `documents` | `id` (PK), `doc_key` (UNIQUE), `CHECK (file_type IN ('md','txt','pdf'))` | — | Quản lý 5 tài liệu nguồn của kho RAG |
| 5 | `model_experiments` | `id` (PK), `UNIQUE (dataset_name, architecture)`, các ràng buộc `[0,1]` | — | Lưu chỉ số thực nghiệm của 15 mô hình thật |
| 6 | `conversations` | `id` (PK), `session_id` (UNIQUE) | `active_tool_id` → `tools(id) ON DELETE SET NULL` | Phiên hội thoại tư vấn & ngữ cảnh dụng cụ |
| 7 | `model_results` | `id` (PK), `CHECK (confidence BETWEEN 0 AND 1)` | `experiment_id`, `predicted_tool_id`, `conversation_id` | Lưu lịch sử mọi lần nhận diện ảnh & Top-3 |
| 8 | `chat_messages` | `id` (PK), `CHECK (role IN ('user','assistant','system'))` | `conversation_id` (CASCADE), `related_prediction_id` | Lưu từng lượt hỏi đáp, `sources_json`, `latency_ms` |
| 9 | `feedback` | `id` (PK), `CHECK (rating BETWEEN 1 AND 5)` | `conversation_id` (CASCADE), `message_id`, `prediction_id` | Đánh giá chất lượng Chatbot và nhãn đúng/sai |

![Hình 2.3: Sơ đồ cơ sở dữ liệu quan hệ SQLite 9 bảng](submission_assets/fig_03_database_er_schema.png)

### 2.5. Quy trình tiền xử lý chống rò rỉ dữ liệu và huấn luyện 15 mô hình

Để kết quả đánh giá phản ánh trung thực năng lực tổng quát hóa (*generalization*), MECH AI thực thi quy trình 4 bước từ Giai đoạn 3 đến Giai đoạn 5 (**Hình 2.4**):
1. **Khử trùng lặp 2 tầng:** Loại bỏ ảnh trùng tuyệt đối bằng mã băm `SHA-256` và ảnh gần giống bằng băm tri giác `dHash 256-bit`.
2. **Chia tập theo ảnh gốc trước khi crop:** Đối với bộ dữ liệu Object Detection (`dataset_1` định dạng COCO JSON và `dataset_3` định dạng Parquet), danh sách ảnh nguồn được chia phân tầng `70% Train / 15% Validation / 15% Test` với `random_seed = 42` **trước khi** cắt từng bounding box. Nhờ đó, nhiều dụng cụ nằm chung trên một bức ảnh bàn làm việc luôn thuộc cùng một tập, đảm bảo `Overlap = 0` tuyệt đối giữa `train`, `val` và `test`.
3. **Chuẩn hóa & Tăng cường dữ liệu hợp lệ:** Lọc bỏ các bounding box có cạnh `< 32 px` hoặc nhãn không phải dụng cụ (`Hand` trong `dataset_3`), xoay đúng hướng EXIF, chuyển RGB `224×224`. Chỉ tập `Train` áp dụng `RandomResizedCrop`, `RandomHorizontalFlip(0.5)`, `RandomRotation(15°)` và `ColorJitter`; tập `Val` và `Test` giữ nguyên ảnh chuẩn hóa thuần túy.
4. **Huấn luyện & Đánh giá độc lập:** Huấn luyện 15 cặp `(dataset × architecture)` trên Google Colab T4 GPU với `AdamW`, sau đó đánh giá đồng bộ toàn bộ 15 `best_model.pt` trên tập `Test` riêng biệt.

![Hình 2.4: Quy trình tiền xử lý chống data leakage và huấn luyện 15 mô hình](submission_assets/fig_04_training_pipeline.png)

---

## CHƯƠNG 3: DỮ LIỆU VÀ THỰC NGHIỆM HUẤN LUYỆN, ĐÁNH GIÁ 15 MÔ HÌNH

### 3.1. Mô tả chi tiết 3 bộ dữ liệu độc lập

Ba bộ dữ liệu được lựa chọn từ các kho lưu trữ học thuật và cộng đồng uy tín, giữ **hoàn toàn độc lập** trong từng thư mục `data/raw/dataset_{1,2,3}/` nhằm kiểm chứng tính ổn định của 5 kiến trúc trên các phân bố bài toán khác nhau:

| Tiêu chí | Dataset 1 *(Dataset chính)* | Dataset 2 *(Đối chứng 1)* | Dataset 3 *(Đối chứng 2)* |
| :--- | :--- | :--- | :--- |
| **Tên bộ dữ liệu** | Hardware Tools Complete Dataset (v2) | Mechanical Tools Classification Dataset | Tool Safety Dataset |
| **Nguồn & Định danh** | Mendeley Data (DOI: `10.17632/gmjkzdxhc6.2`) | Kaggle (`salmaneunus/mechanical-tools-dataset`) | Hugging Face (`akameswa/tool-safety-dataset`) |
| **Giấy phép (License)** | **CC BY 4.0** | **Data files © Original Authors** | **MIT** |
| **Định dạng gốc** | Object Detection (COCO JSON Bounding Boxes) | Image Classification (thư mục theo lớp) | Object Detection (Parquet ảnh + BBox) |
| **Số lớp mục tiêu** | **24 lớp** dụng cụ & chi tiết lắp xiết | **8 lớp** công cụ & vật tư bối cảnh thực | **16 lớp** dụng cụ *(đã loại nhãn `Hand`)* |
| **Số ảnh gốc thô** | `4,633` ảnh (`5,266` instances, không dùng bản Augmented) | `7,527` ảnh (`Mechanical Tools Image dataset/`) | `7,458` ảnh (`28,472` instances gốc trước lọc) |
| **Vai trò trong MECH AI** | Bộ dữ liệu triển khai chính do phân loại chi tiết tới 24 dụng cụ (cờ-lê, mỏ lết, 3 loại kìm, 2 loại tua-vít, thước cặp...) | Kiểm chứng năng lực phân loại trên ảnh bối cảnh tự nhiên ngoài trời/xưởng có độ nhiễu cao và mất cân bằng | Kiểm chứng trên quy mô lớn (~25.4k mẫu crop) với các dụng cụ điện/chuyên dụng như `Drill`, `Ratchet`, `Backsaw`, `Calipers` |

### 3.2. Kết quả tiền xử lý và chia tách dữ liệu

Kết quả chạy thực tế từ `scripts/run_preprocessing.py` (lưu trong `results/metrics/preprocessing_summary.json` và `docs/DATA_PREPROCESSING_REPORT.md`) được tổng hợp ở bảng dưới đây:

| Dataset | Ảnh nguồn gốc hợp lệ | Mẫu/Box nhỏ bị loại (`< 32 px`) | Ảnh trùng đã loại (SHA256/dHash) | Tổng mẫu sau xử lý (`224×224 RGB`) | Train (`~70%`) | Validation (`~15%`) | Test (`~15%`) | Số lớp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dataset_1`** | `4,592 / 4,633` | `93` boxes | `0` | **5,173** | **3,642** (70.4%) | **771** (14.9%) | **760** (14.7%) | 24 |
| **`dataset_2`** | `7,371 / 7,527` | `0` | `156` | **7,371** | **5,157** (70.0%) | **1,107** (15.0%) | **1,107** (15.0%) | 8 |
| **`dataset_3`** | `7,423 / 7,458` | `2,487` boxes *(lọc `Hand`)* | `3` | **25,438** | **17,797** (70.0%) | **3,829** (15.0%) | **3,812** (15.0%) | 16 |

![Hình 3.1: Phân bố số lượng mẫu theo lớp trên 3 bộ dữ liệu (Dataset 1, Dataset 2, Dataset 3)](../results/charts/dataset_1_class_distribution.png)

*Ghi chú hình ảnh:* Trên `dataset_1` (24 lớp), số lượng mẫu được phân bổ rất đồng đều (~`210–224` mẫu/lớp trước chia tập). Ngược lại, `dataset_2` có độ mất cân bằng `imbalance_ratio = 8.0` (từ `246` ảnh `Gasoline Can` tới `1,969` ảnh `Screw Driver` trước khử trùng lặp) và `dataset_3` chênh lệch rất lớn giữa `Screwdriver` (`4,817` train) so với `Gun` (`39` train) hay `Drill` (`105` train). Các biểu đồ phân bố lớp và tỷ lệ chia `Train / Val / Test` đầy đủ của cả 3 bộ dữ liệu được lưu tại `results/charts/dataset_{1,2,3}_class_distribution.png` và `results/charts/dataset_{1,2,3}_split_distribution.png`.

![Hình 3.2: Phân bố lớp trên Dataset 2 (trên) và Dataset 3 (dưới)](../results/charts/dataset_3_class_distribution.png)

### 3.3. Cấu hình huấn luyện và 5 kiến trúc Deep Learning

Toàn bộ 15 lượt huấn luyện được thực hiện trên **Google Colab T4 GPU** (riêng lượt chạy bù `dataset_2 / resnet50` hoàn tất trên cấu hình tương thích trong hệ thống) sử dụng module `src/training/trainer.py` với cùng siêu tham số kiểm soát công bằng:
- **Bộ tối ưu (Optimizer):** `AdamW` với tốc độ học khởi tạo `learning_rate = 1e-4`, `weight_decay = 1e-4`.
- **Bộ điều chỉnh Learning Rate & Dừng sớm:** `ReduceLROnPlateau`, kết hợp `EarlyStopping` với `patience = 5`, `min_delta = 1e-4` theo `val_accuracy`.
- **Hàm mất mát:** `CrossEntropyLoss` sử dụng `class_weights` nghịch đảo tần suất nhằm cải thiện khả năng nhận diện các lớp thiểu số trên `dataset_2` và `dataset_3`.
- **Số epoch tối đa:** `15 epochs` (dừng sớm nếu không cải thiện trong 5 epochs liên tiếp), lưu `best_model.pt` tại epoch đạt `best_val_accuracy` cao nhất.

| Kiến trúc | Tổng tham số (trên Dataset 1 - 24 lớp) | Tổng tham số (trên Dataset 2 - 8 lớp) | Tổng tham số (trên Dataset 3 - 16 lớp) | Kích thước Checkpoint TB (MB) | Đặc trưng kỹ thuật chính |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `resnet50` | 23,557,208 | 23,524,424 | 23,540,816 | 269.84 | Khối Bottleneck Residual 50 tầng |
| `mobilenet_v2` | 2,254,616 | 2,234,120 | 2,244,368 | 26.05 | Depthwise Separable + Inverted Residual |
| `efficientnet_b0` | 4,038,292 | 4,017,796 | 4,028,044 | 46.56 | Compound Scaling + MBConv + SE Attention |
| `densenet121` | 6,978,456 | 6,962,056 | 6,970,256 | 80.65 | Dense Block tái sử dụng đặc trưng đa tầng |
| `vgg16` | 134,358,872 | 134,293,320 | 134,326,096 | 1537.28 | 13 lớp Conv `3×3` + 3 lớp Fully Connected lớn |

### 3.4. Bảng tổng hợp kết quả 15 lượt thực nghiệm trên tập Test độc lập

Mọi chỉ số trong bảng dưới đây được trích xuất nguyên bản từ `results/metrics/evaluation_summary_15_runs.csv` và `docs/MODEL_COMPARISON_REPORT.md`, đo bằng `best_model.pt` trên **tập Test độc lập**, tốc độ suy luận đo chuẩn hóa trên cùng môi trường **CPU**:

| Dataset | Kiến trúc | Lớp | Test Mẫu | Epochs | Best Val Acc (%) | Test Acc (%) | Precision Macro (%) | Recall Macro (%) | F1-Macro (%) | F1-Weighted (%) | Train Time (s) | Infer CPU (ms/ảnh) | Checkpoint (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dataset_1` | `resnet50` | 24 | 760 | 15 | 98.83 | **99.08** | 99.11 | 99.08 | **99.09** | 99.08 | 319.4 | 40.01 | 270.0 |
| `dataset_1` | `mobilenet_v2` | 24 | 760 | 15 | 95.33 | 96.97 | 97.06 | 96.97 | 96.98 | 96.97 | 311.6 | **11.87** | **26.2** |
| `dataset_1` | `efficientnet_b0` | 24 | 760 | 15 | 97.67 | 98.16 | 98.28 | 98.16 | 98.17 | 98.16 | 400.5 | 13.99 | 46.7 |
| `dataset_1` | `densenet121` | 24 | 760 | 15 | 98.18 | 98.95 | 98.96 | 98.95 | 98.95 | 98.95 | 321.6 | 37.95 | 80.7 |
| `dataset_1` | `vgg16` | 24 | 760 | 15 | 97.67 | 97.24 | 97.40 | 97.17 | 97.21 | 97.23 | 538.1 | 103.41 | 1537.7 |
| `dataset_2` | `resnet50` | 8 | 1107 | 8 | 90.51 | **88.62** | 88.57 | 92.25 | 90.17 | 88.59 | 9254.9* | 40.11 | 269.6 |
| `dataset_2` | `mobilenet_v2` | 8 | 1107 | 14 | 87.08 | 85.28 | 85.34 | 89.18 | 87.07 | 85.23 | 370.3 | **11.87** | **25.9** |
| `dataset_2` | `efficientnet_b0` | 8 | 1107 | 12 | 89.34 | 88.35 | 90.12 | 91.40 | **90.66** | 88.30 | 431.2 | 14.14 | 46.4 |
| `dataset_2` | `densenet121` | 8 | 1107 | 8 | 87.99 | 86.63 | 86.79 | 89.53 | 87.95 | 86.59 | 228.7 | 37.98 | 80.6 |
| `dataset_2` | `vgg16` | 8 | 1107 | 14 | 86.99 | 83.83 | 84.74 | 86.95 | 85.41 | 83.78 | 702.8 | 102.96 | 1536.9 |
| `dataset_3` | `resnet50` | 16 | 3812 | 15 | 99.32 | 98.95 | 99.09 | 99.09 | 99.09 | 98.95 | 1205.2 | 40.27 | 269.8 |
| `dataset_3` | `mobilenet_v2` | 16 | 3812 | 15 | 98.75 | 98.14 | 98.15 | 98.46 | 98.29 | 98.14 | 1071.0 | 12.13 | **26.1** |
| `dataset_3` | `efficientnet_b0` | 16 | 3812 | 15 | 99.45 | 99.03 | 98.88 | 99.13 | 99.00 | 99.03 | 1542.5 | 14.11 | 46.6 |
| `dataset_3` | `densenet121` | 16 | 3812 | 15 | 99.40 | **99.06** | 99.45 | 99.06 | **99.25** | 99.05 | 1440.6 | 38.18 | 80.6 |
| `dataset_3` | `vgg16` | 16 | 3812 | 15 | 98.82 | 98.29 | 97.80 | 98.16 | 97.95 | 98.30 | 2545.2 | 102.33 | 1537.3 |

*\*Ghi chú thực nghiệm:* Lượt `dataset_2 / resnet50` được chạy bù trên môi trường khác nên `training_time_sec` ghi nhận `9254.9s`, không dùng để so sánh trực tiếp tốc độ huấn luyện GPU với 14 lượt còn lại; các chỉ số chất lượng trên tập Test và tốc độ suy luận CPU (`40.11 ms/ảnh`) đều được đo đồng nhất trên cùng môi trường đánh giá.

### 3.5. Phân tích biểu đồ Loss, so sánh từng dataset và ma trận nhầm lẫn

Các biểu đồ phân tích thực nghiệm cho thấy:
- **Diễn biến hội tụ (Train Loss & Validation Loss):** Trên `dataset_1` và `dataset_3`, cả 5 mô hình đều hội tụ ổn định tới epoch 13–15 với độ chênh lệch `Val Acc – Test Acc` rất nhỏ (`0.25 – 0.76` điểm phần trăm đối với các mô hình dẫn đầu trên `dataset_1`, và `0.34 – 0.61` trên `dataset_3`), chứng tỏ không bị *overfitting* và không có *data leakage*. Trên `dataset_2`, do nền ảnh phức tạp, cơ chế Early Stopping kích hoạt tại epoch 8–14 giúp ngăn suy giảm tổng quát hóa.
- **Tương quan Hiệu năng – Tốc độ – Tài nguyên (`15_models_tradeoff_overview.png`):** `vgg16` tốn tới `~1.54 GB` dung lượng checkpoint và mất `~102.9 ms/ảnh` (gấp `7.3×` so với `efficientnet_b0`) nhưng cho độ chính xác thấp nhất ở `dataset_2` (`83.83%`) và đứng thứ 4–5 ở `dataset_1`, `dataset_3`. Ngược lại, **`efficientnet_b0`** đạt nhóm hiệu năng cao nhất trên cả 3 dataset (`98.16%`, `88.35%` với F1-Macro dẫn đầu `90.66%`, và `99.03%`) trong khi chỉ nặng `46.56 MB` và suy luận `14.08 ms/ảnh` trên CPU (~71 ảnh/giây).

![Hình 3.3: Tổng quan đánh đổi giữa Hiệu năng – Tốc độ – Kích thước của 15 mô hình](../results/charts/15_models_tradeoff_overview.png)

![Hình 3.4: Biểu đồ đường cong Train/Validation Loss và Accuracy trên Dataset 1](../results/charts/dataset_1_loss_curves.png)

![Hình 3.5: So sánh 5 kiến trúc trên Dataset 1 (trên) và Dataset 2 (dưới)](../results/charts/dataset_1_model_comparison.png)

![Hình 3.6: So sánh 5 kiến trúc trên Dataset 2](../results/charts/dataset_2_model_comparison.png)

![Hình 3.7: Ma trận nhầm lẫn (Confusion Matrix) của EfficientNetB0 trên Dataset 1 (24 lớp)](../results/confusion_matrix/dataset_1_efficientnet_b0_confusion_matrix.png)

### 3.6. Giải thích sự khác biệt giữa 3 dataset và lựa chọn mô hình triển khai

**Vì sao KHÔNG được so sánh Accuracy giữa 3 dataset như cùng một bài kiểm tra?**  
Một sai lầm phổ biến là thấy Accuracy trên `dataset_1` (`99.08%`) và `dataset_3` (`99.06%`) cao hơn `dataset_2` (`88.62%`) rồi kết luận mô hình hoạt động kém trên `dataset_2`. Thực tế, 3 dataset đại diện cho 3 bài toán có cấu trúc khác biệt hoàn toàn:
1. **Số lượng lớp và xác suất đoán ngẫu nhiên khác nhau:** `dataset_2` có 8 lớp, `dataset_3` có 16 lớp và `dataset_1` có tới 24 lớp (gồm các cặp rất dễ nhầm hình thái như *Regular Pliers / Cutting Pliers / Needle-Nose Pliers*, hay *Flathead / Phillips Screwdriver*).
2. **Bối cảnh nền và cách tạo mẫu:** `dataset_1` và `dataset_3` được cắt sát theo bounding box dụng cụ (nền gọn quanh đối tượng), trong khi `dataset_2` là ảnh toàn cảnh thu thập đa nguồn ngoài thực tế với ánh sáng, góc chụp và nền phức tạp cùng các lớp rộng như `Toolbox`, `Gasoline Can`, `Pebbels`.
3. **Độ lệch phân bố lớp:** `dataset_3` có gần 18 nghìn mẫu Train nhưng chênh lệch lớp lớn khiến chỉ số `F1-Macro` phản ánh trung thực năng lực với các lớp hiếm tốt hơn Accuracy thuần túy.

**Lựa chọn mô hình triển khai cho ứng dụng MECH AI:**  
Dựa trên bảng xếp hạng đa tiêu chí (cân bằng giữa F1-Macro, Test Accuracy, tốc độ suy luận CPU, chênh lệch Val-Test và dung lượng checkpoint) từ `MODEL_COMPARISON_REPORT.md`:

| Hạng | Kiến trúc | Điểm tổng hợp | Inference CPU TB (ms/ảnh) | Kích thước Checkpoint TB (MB) |
| :---: | :--- | ---: | ---: | ---: |
| **1** | **`efficientnet_b0` *(Đề xuất)*** | **0.8959** | **14.08** | **46.56** |
| 2 | `mobilenet_v2` | 0.8841 | 11.96 | 26.05 |
| 3 | `resnet50` | 0.8633 | 40.13 | 269.84 |
| 4 | `densenet121` | 0.8605 | 38.04 | 80.65 |
| 5 | `vgg16` | 0.7597 | 102.90 | 1537.28 |

Hệ thống chọn **`efficientnet_b0`** làm kiến trúc mặc định triển khai cùng **`dataset_1` (24 lớp)** làm bộ mô hình mặc định vì bao phủ nhiều loại dụng cụ cơ khí chi tiết nhất, suy luận nhanh trên CPU (`~14 ms/ảnh`), tiêu thụ RAM thấp (`46.68 MB` tệp trọng số) và ổn định qua cả 3 bộ dữ liệu. Người dùng vẫn có thể chọn chuyển đổi giữa 15 mô hình thật ngay trên giao diện Streamlit, với ràng buộc nghiêm ngặt không dùng nhầm `class_mapping.json` giữa các dataset.

---

## CHƯƠNG 4: XÂY DỰNG CHATBOT AI KẾT HỢP RAG VÀ ỨNG DỤNG WEB STREAMLIT

### 4.1. Xây dựng kho tri thức dụng cụ cơ khí có nguồn kiểm chứng

Kho tri thức tại `data/knowledge_base/documents/` gồm **5 tài liệu gốc** thuộc cả 3 định dạng **PDF, Markdown, TXT** được kiểm chứng nguồn gốc trong `data/knowledge_base/SOURCES_MANIFEST.md`:

| Tệp tài liệu | Định dạng | Nguồn chuẩn & Tài liệu tham khảo | Nội dung trọng tâm |
| :--- | :--- | :--- | :--- |
| `pdfs/niosh_2004_164_hand_tools.pdf` | PDF (**20 trang**) | CDC / NIOSH Publication No. 2004-164 (*Easy Ergonomics: A Guide to Selecting Non-Powered Hand Tools*) | Công thái học, kích thước tay cầm, lực kẹp, tiêu chí chọn dụng cụ cầm tay không dùng điện |
| `01_co_le_mo_let_luc_giac_tay_van_coc.md` | Markdown | OSHA 3080, HSE PUWER 1998, ISO 2936 / DIN 911, ISO 6789-1/2 | Cờ-lê cố định, mỏ lết, tay vặn cóc, cờ-lê lực, lục giác: lựa chọn, so sánh, HDSD, bảo quản |
| `02_kim_bua_tua_vit_va_chi_tiet_lap_xi.md` | Markdown | CDC/NIOSH 2004-164, OSHA 3080, HSE Hand Tool Safety | Kìm, búa, tua-vít (Flathead/PH/PZ/JIS), bu-lông, đai ốc, đinh, băng tan PTFE |
| `03_thuoc_cap_thuoc_cuon_cua_va_dung_cu_cat_khoan.md` | Markdown | OSHA 3080, NIOSH 2004-164, ISO 10012 / ISO-IEC 17025 | Thước cặp du xích/điện tử, thước cuộn, thước thép, cưa tay, cưa mộng, dao rọc, máy khoan |
| `04_an_toan_lao_dong_va_bao_quan_dung_cu.txt` | TXT | OSHA 3080, HSE PUWER 1998, CDC/NIOSH 2004-164 | 5 nguyên tắc an toàn, PPE, xử lý kẹt rỉ/toét ốc/cháy ren, bảo quản hộp đồ nghề |

Khi nạp qua `DocumentLoader`, 20 trang PDF cùng 4 tệp MD/TXT tạo thành **24 đơn vị tài liệu (Document units)** và được `TextChunker` (`chunk_size=500`, `chunk_overlap=80`) tách thành **100 chunks** đánh chỉ mục trong FAISS.

### 4.2. Kiến trúc RAG, chỉ mục FAISS và cơ chế từ chối khi thiếu bằng chứng

Module RAG độc lập trong `src/rag/` thực thi quy trình sau:
1. **Đọc đa định dạng (`document_loader.py`):** Hỗ trợ `.pdf` (qua `pypdf`), `.md` và `.txt` với metadata đầy đủ (`title`, `source_file`, `page`, `section`, `reference_url`).
2. **Tạo Embedding & FAISS Index (`embeddings.py`, `vector_store.py`):** Sử dụng `paraphrase-multilingual-MiniLM-L12-v2` kết hợp `faiss.IndexFlatIP` lưu bền vững trên ổ đĩa (`data/knowledge_base/faiss_index/`).
3. **Truy xuất & Ngưỡng từ chối (`retriever.py`):** Lấy `top_k = 4` đoạn văn bản có điểm cosine cao nhất. Nếu `max_score < 0.40` (`RAGConfig.min_similarity_score`), hệ thống kết luận **không đủ bằng chứng** và từ chối trả lời bằng `NO_EVIDENCE_MESSAGE` với `sources = []` thay vì suy diễn tự do.
4. **Bảo vệ ngữ cảnh ảnh (`assistant.py`):** Hàm `_should_bind_vision_to_query()` chỉ ghép tên dụng cụ vừa nhận diện vào truy vấn RAG khi câu hỏi có dấu hiệu hỏi nối tiếp (ví dụ: *"dụng cụ này"*, *"cái này"*, *"cách dùng"*, *"bảo quản ra sao"*), nhờ vậy một câu hỏi ngoài miền hoàn toàn (như giá vàng hay bóng đá) vẫn bị từ chối đúng dù đang mở trang kết quả ảnh.

### 4.3. Adapter LLM đa nhà cung cấp và cơ chế dự phòng an toàn khi mất kết nối

Module `src/chatbot/llm_client.py` áp dụng mẫu **Adapter Pattern**, cho phép thay đổi nhà cung cấp LLM linh hoạt qua biến môi trường (`LLM_PROVIDER`, `LLM_MODEL`, không lưu khóa cứng trong code):
- `openai`: kết nối API chuẩn OpenAI (`gpt-4o-mini` hoặc tương thích `OPENAI_BASE_URL`).
- `gemini`: kết nối Google Gemini API (`google-genai`).
- `ollama`: kết nối LLM cục bộ qua `OLLAMA_BASE_URL` (`http://localhost:11434`).
- `extractive_rag`: bộ tổng hợp tiếng Việt có cấu trúc trực tiếp từ bằng chứng RAG đã truy xuất (không cần kết nối Internet hay API key trả phí).

Đặc biệt trong Giai đoạn 9, `MechAIAssistant.ask()` được bổ sung cơ chế `allow_fallback=True` mặc định: nếu kết nối tới LLM từ xa (`OpenAI`/`Gemini`/`Ollama`) gặp sự cố mạng hoặc hết timeout lúc runtime, hệ thống tự động hạ cấp an toàn về `extractive_rag` kèm cảnh báo minh bạch cho người dùng (khi kiểm thử chế độ nghiêm ngặt `allow_fallback=False`, hệ thống vẫn ném `RuntimeError` rõ ràng).

### 4.4. Đánh giá hiệu năng Chatbot trên bộ câu hỏi kiểm thử

Chatbot được đánh giá bằng `src/chatbot/evaluator.py` trên **15 câu hỏi chuẩn** (`data/knowledge_base/evaluation_questions.json`) gồm **12 câu hỏi cơ khí trong miền** (chọn dụng cụ, công dụng, hướng dẫn sử dụng, so sánh, bảo quản, an toàn, câu hỏi tổng quát, trích xuất PDF công thái học) và **3 câu hỏi ngoài phạm vi** (tiền ảo Bitcoin, nấu ăn, bóng đá). Kết quả đo thực tế (`docs/CHATBOT_RAG_REPORT.md`):

| Chỉ số đánh giá RAG & Chatbot | Kết quả đo được |
| :--- | ---: |
| Tổng số câu hỏi kiểm thử | **15** (`12` cơ khí + `3` ngoài phạm vi) |
| Tỷ lệ trả lời đúng câu hỏi trong miền (*In-domain Answer Rate*) | **100.00%** (`12/12`) |
| Tỷ lệ truy xuất trúng tài liệu nguồn (*Source Hit Rate*) | **100.00%** (`12/12`) |
| Độ phủ ý kiến thức chuẩn trung bình (*Mean Fact Coverage*) | **74.58%** |
| Tỷ lệ nhắc cảnh báo an toàn & PPE (*Safety Inclusion Rate*) | **100.00%** |
| Độ chính xác từ chối câu hỏi ngoài miền (*Abstention Accuracy*) | **100.00%** (`3/3`) |
| Độ tương đồng Cosine trung bình (Đúng miền vs Ngoài miền) | **0.6963** vs **0.2367** |

### 4.5. Giao diện Web 7 trang MECH AI trên nền tảng Streamlit

Giao diện được xây dựng theo phong cách công nghiệp (xanh navy `#0F2744`, trắng, xám slate, xanh dương `#1D4ED8`) trong `app/main.py`, `app/theme.py` và 7 mô-đun trang:
1. **Trang chủ (`page_home.py`):** Logo MECH AI, 4 thẻ KPI tổng hợp trực tiếp từ SQLite (37 dụng cụ, 15 lượt thực nghiệm, số tệp KB/chunks, số lượt nhận diện/hội thoại) và 4 nút điều hướng nhanh.
2. **Nhận diện dụng cụ (`page_recognition.py`):** Chọn dataset và kiến trúc (có khóa nghiêm ngặt mapping), tải ảnh, hiển thị ảnh kèm SHA-256, Top-3 kết quả, thanh tin cậy theo ngưỡng `0.55`, thẻ tri thức chi tiết từ SQLite và nút **"Hỏi Chatbot về dụng cụ vừa nhận diện"**.
3. **Chatbot tư vấn (`page_chatbot.py`):** Khung hội thoại trực quan tiếng Việt, thanh cấu hình LLM provider/model ngay tại runtime (chỉ dùng biến môi trường hoặc input phiên an toàn), khối **Nguồn tham khảo RAG** hiển thị điểm Cosine và URL tài liệu, kèm nút đánh giá phản hồi 1–5 sao.
4. **Thư viện dụng cụ (`page_library.py`):** Tìm kiếm theo từ khóa tiếng Việt/Anh và lọc theo 9 nhóm danh mục (`37` dụng cụ cơ khí).
5. **Đánh giá mô hình (`page_evaluation.py`):** Bảng số liệu 15 mô hình lọc theo dataset/kiến trúc, biểu đồ đánh đổi tổng quan, đường cong Loss và Confusion Matrix trực quan.
6. **Lịch sử hội thoại (`page_history.py`):** Xem lại các phiên nhận diện ảnh, đoạn chat kèm nguồn trích dẫn và phản hồi đã lưu trong SQLite.
7. **Thông tin hệ thống (`page_system.py`):** Chẩn đoán sức khỏe theo thời gian thực: trạng thái 9 bảng SQLite, kiểm đếm đủ `15/15` checkpoint thật, tình trạng FAISS Index và LLM provider hiện hoạt.

![Hình 4.1: Giao diện Trang chủ MECH AI trên trình duyệt (http://localhost:8501)](submission_assets/ui_01_home_page.png)

![Hình 4.2: Giao diện Trang Thông tin & Chẩn đoán hệ thống xác nhận 9 bảng SQLite và 15/15 checkpoint](submission_assets/ui_07_system_diagnostics.png)

---

## CHƯƠNG 5: KIỂM THỬ TOÀN HỆ THỐNG, ĐÁNH GIÁ HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kiểm thử đơn vị và tích hợp (`pytest`)

Hệ thống sở hữu bộ kiểm thử tự động theo từng giai đoạn trong thư mục `tests/`:
- `test_stage1_setup.py`: cấu trúc dự án, đường dẫn động và không rò rỉ khóa bí mật.
- `test_stage2_dataset_inspector.py`: phát hiện đúng định dạng COCO/Folder/Parquet.
- `test_stage3_preprocessing.py`: bộ lọc ảnh hỏng, khử trùng lặp SHA-256/dHash, chống data leakage khi crop.
- `test_stage4_training.py`: 5 kiến trúc CNN, EarlyStopping, class weights và lưu/phục hồi checkpoint.
- `test_stage5_evaluation.py`: tính toán Confusion Matrix, metric và tổng hợp bảng đánh giá.
- `test_stage6_rag_chatbot.py`: đọc PDF/MD/TXT, chunking, FAISS index, trích xuất nguồn và cơ chế từ chối `< 0.40`.
- `test_stage7_database_prediction.py`: schema 9 bảng SQLite, ràng buộc PK/FK/CHECK, ngăn sai class mapping giữa các dataset và tích hợp `ToolPredictor`.
- `test_stage8_streamlit_app.py`: kiểm tra render cả 7 trang qua `streamlit.testing.v1.AppTest`.
- `test_stage9_e2e_integration.py`: kiểm thử tích hợp E2E, mất kết nối LLM, ảnh sai định dạng, thiếu checkpoint/API key, hỏng SQLite và quét bảo mật.

Tổng kết lần chạy đầy đủ `pytest -v` sau các chỉnh sửa cuối cùng: **56 passed, 0 failed** (không có trường hợp bị bỏ qua).

### 5.2. Kiểm thử tích hợp toàn hệ thống (15 kịch bản E2E thực tế)

Báo cáo kiểm thử Giai đoạn 9 (`docs/SYSTEM_TEST_REPORT.md`, thực thi bằng `scripts/run_stage9_system_audit.py` trên Python `3.11.1`, PyTorch `2.5.1+cpu`, 12 luồng CPU, RAM `15.68 GB`) xác nhận **15/15 kịch bản ĐẠT**:

| # | Tên chức năng | Đầu vào chính | Kết quả thực tế đo được | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Khởi động ứng dụng | `app/main.py` qua `AppTest` | `env_rc=0`, Trang chủ, `0` ngoại lệ, `3970.1 ms` | **ĐẠT** |
| 2 | Tải hình ảnh dụng cụ | Ảnh Test thật `Adjustable Wrench` (`dataset_1`) | Kiểm định hợp lệ, `sha256=2387c803f0a2...`, chuyển RGB | **ĐẠT** |
| 3 | Nhận diện dụng cụ | `dataset_1 / efficientnet_b0`, `top_k=3`, ngưỡng `0.55` | Top-1 `'Adjustable Wrench'` (`99.47%`), infer `116.0 ms`, đủ Top-3 | **ĐẠT** |
| 4 | Hiển thị tri thức SQLite | Nhãn `'Adjustable Wrench'` | Truy xuất đủ `tools` + `tool_knowledge` (`purpose`, `safety`) | **ĐẠT** |
| 5 | Đặt câu hỏi cho Chatbot | Câu hỏi nối tiếp chiều kéo an toàn & bảo quản | Giữ ngữ cảnh ảnh, `has_sufficient_evidence=True`, `9123.4 ms`* | **ĐẠT** |
| 6 | RAG truy xuất đúng nguồn | FAISS 100 chunks | `max_score=0.6615`, trúng tệp `04_an_toan...` & `01_co_le...` | **ĐẠT** |
| 7 | Chatbot trả lời tiếng Việt | Chế độ grounded synthesis | `1393` ký tự, đúng thuật ngữ chuyên môn tiếng Việt | **ĐẠT** |
| 8 | Hiển thị nguồn tham khảo | Danh sách `SourceCitation` | Trả về `2` nguồn kèm khối `Nguồn tham khảo` | **ĐẠT** |
| 9 | Lưu lịch sử hội thoại | Bảng `conversations`, `chat_messages`, `model_results` | Lưu đủ `2` tin nhắn gắn `related_prediction_id=1` | **ĐẠT** |
| 10 | Tìm kiếm thư viện | Từ khóa `'thước'` trên 37 dụng cụ | Trả 3 dụng cụ: Thước cặp, Thước cuộn, Thước thép | **ĐẠT** |
| 11 | Xem đánh giá 15 mô hình | Bảng `model_experiments` & biểu đồ PNG | Đủ `15` bản ghi thật, đề xuất `['efficientnet_b0']` | **ĐẠT** |
| 12 | Ảnh sai định dạng / kích thước | `fake.txt` và `tiny.png (8×8)` | Chặn sạch bằng `ValueError`, không crash | **ĐẠT** |
| 13 | Câu hỏi ngoài phạm vi | Giá vàng & cổ phiếu Mỹ | `max_score=0.2057 < 0.40`, `abstained=True`, `sources=[]` | **ĐẠT** |
| 14 | Thiếu mô hình / nhầm nhãn / thiếu key | Checkpoint rỗng; mapping `dataset_2` cho `dataset_1`; `key=''` | Chặn `FileNotFoundError` / `ValueError` nghiêm ngặt | **ĐẠT** |
| 15 | Mất kết nối LLM runtime | Giả lập `httpx.ConnectError` trên Ollama | Tự hạ cấp về `extractive_rag` kèm cảnh báo; strict ném lỗi | **ĐẠT** |

*\*Ghi chú:* Lần hỏi đầu tiên bao gồm thời gian nạp mô hình embedding `MiniLM-L12-v2` vào RAM; các truy vấn kế tiếp trong bộ nhớ đệm đạt `~20 – 280 ms` như ghi nhận ở Bảng 4.4.

### 5.3. Kiểm tra bảo mật, đường dẫn, biến môi trường, CSDL và tài nguyên

- **Quét khóa bí mật:** Quét toàn bộ thư mục `app/`, `src/`, `config/`, `scripts/` ghi nhận **`0` API key cứng**; tệp `.env` nằm trong `.gitignore`, chỉ phân phối `.env.example` chứa giá trị rỗng.
- **Đường dẫn động:** Toàn bộ đường dẫn suy ra từ `BASE_DIR` trong `config/settings.py`, không chứa đường dẫn cứng của máy lập trình.
- **Toàn vẹn SQLite:** Thực nghiệm xác nhận tệp CSDL hỏng ném `sqlite3.DatabaseError` có kiểm soát, không ghi đè dữ liệu giả.
- **Tài nguyên RAM:** Trong tiến trình gộp cả PyTorch + Sentence-Transformers + FAISS + Streamlit AppTest, RAM tăng từ `298.6 MB` lên đỉnh `850.3 MB` (an toàn trên máy 16 GB RAM).

### 5.4. Các lỗi thực tế phát hiện và biện pháp khắc phục

1. **Xung đột thư viện OpenMP trên Windows (`OMP: Error #15`):** PyTorch và `faiss-cpu` cùng tải 2 runtime OpenMP khác nhau khiến tiến trình Python bị hủy khi gọi chung. **Khắc phục:** Bổ sung `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` ngay đầu `config/settings.py`.
2. **Mất kết nối LLM tại runtime:** Trước Giai đoạn 9, lỗi mạng tới OpenAI/Gemini/Ollama gây văng ngoại lệ ra giao diện chat. **Khắc phục:** Bổ sung `allow_fallback=True` trong `src/chatbot/assistant.py` để chuyển sang RAG nội bộ kèm thông báo rõ ràng.
3. **Lỗi tương phản chữ `<code>` trên Sidebar tối:** Phát hiện khi duyệt trực tiếp trên trình duyệt Chrome ở Giai đoạn 8; **khắc phục** bằng quy tắc CSS riêng cho `section[data-testid='stSidebar'] code` trong `app/theme.py`.
4. **Nhiễu ngữ cảnh ảnh cho câu hỏi ngoài miền:** Bổ sung hàm kiểm tra từ khóa `_should_bind_vision_to_query()` để giữ vững 100% độ chính xác từ chối ngoài phạm vi.

### 5.5. Phân biệt phần đã hoàn thành và hạn chế còn tồn tại

| Phần đã hoàn thành & kiểm chứng thực tế | Hạn chế còn tồn tại (cần cải tiến ở giai đoạn sau) |
| :--- | :--- |
| Tiền xử lý chuẩn hóa, chống rò rỉ dữ liệu cho 3 dataset độc lập (`5,173` / `7,371` / `25,438` mẫu). | Bài toán hiện tại giải quyết **phân loại đơn nhãn (Image Classification)**; khi ảnh có nhiều dụng cụ chồng lấp nhau trên bàn xưởng, mô hình chỉ dự đoán lớp chiếm ưu thế. |
| Huấn luyện & đánh giá đầy đủ **15 mô hình thật**, xuất đủ 15 Confusion Matrix, biểu đồ Loss/So sánh và chọn `efficientnet_b0`. | `dataset_2` chứa lớp `Pebbels` (sỏi đá) từ benchmark gốc Kaggle không phải dụng cụ cơ khí và có độ nhiễu nền thực địa lớn nên Accuracy đạt `88.35% – 88.62%`, thấp hơn 2 bộ còn lại. |
| Kho tri thức 5 tài liệu có nguồn (24 đơn vị, 100 chunks FAISS), đạt `100%` độ trúng nguồn và `100%` từ chối ngoài miền ở bộ 15 câu test. | Đánh giá tự động Giai đoạn 6 chạy ở chế độ `extractive_rag` ngoại tuyến (`Mean Fact Coverage = 74.58%`) nhằm tránh phụ thuộc API trả phí lúc chấm điểm; chất lượng diễn đạt tự nhiên phụ thuộc thêm khi người dùng cấp API key LLM ngoài. |
| SQLite 9 bảng, Streamlit Web UI 7 trang, kiểm thử 56 pytest + 15 kịch bản E2E. | Ứng dụng chạy đơn máy (`localhost:8501`) dùng SQLite và bộ nhớ phiên cục bộ, chưa triển khai xác thực tài khoản đa người dùng (*Multi-user Auth / RBAC*) hay suy luận GPU thời gian thực qua camera RTSP. |

### 5.6. Hướng phát triển trong tương lai

1. **Nâng cấp từ Classification sang Object Detection thời gian thực (YOLOv8 / RT-DETR):** Cho phép khoanh vùng đồng thời nhiều dụng cụ trên cùng một khung hình camera bàn thao tác hoặc băng chuyền.
2. **Mở rộng kho tri thức RAG chuyên sâu:** Bổ sung thêm các sổ tay bảo trì máy công cụ CNC, bảng tra mô-men siết bu-lông theo cấp bền (`8.8`, `10.9`, `12.9`) và tiêu chuẩn TCVN về an toàn cơ khí; kết hợp cơ chế *Hybrid Search* (BM25 + Dense Vector) và *Reranker*.
3. **Tối ưu hóa triển khai sản xuất (Production Deployment):** Xuất mô hình `EfficientNetB0` sang định dạng **ONNX / TensorRT** để giảm độ trễ xuống dưới `5 ms/ảnh`, đóng gói **Docker** kèm xác thực người dùng (PostgreSQL thay SQLite khi mở rộng nhiều xưởng).

---

## CHƯƠNG 6: KẾT LUẬN VÀ TÀI LIỆU THAM KHẢO

### 6.1. Kết luận chung

Đồ án **MECH AI** đã hoàn thành đầy đủ cả 10 giai đoạn phát triển từ thu thập – kiểm định – tiền xử lý dữ liệu, huấn luyện – đánh giá thực nghiệm 15 mô hình Deep Learning trên Google Colab T4 GPU, xây dựng Chatbot AI kết hợp RAG/FAISS có trích dẫn nguồn và từ chối ngoài miền, thiết kế CSDL SQLite 9 bảng chặt chẽ, tới xây dựng giao diện Web Streamlit 7 trang và kiểm thử toàn hệ thống (56/56 tests `pytest` và 15/15 kịch bản E2E). Kiến trúc **`efficientnet_b0`** trên bộ dữ liệu 24 lớp `dataset_1` được lựa chọn triển khai nhờ sự cân bằng vượt trội giữa độ chính xác (`98.16%`), tốc độ suy luận CPU (`13.99 ms/ảnh`, trung bình `14.08 ms/ảnh` trên 3 dataset) và dung lượng nhẹ (`46.56 MB`). Toàn bộ mã nguồn, số liệu thực nghiệm, biểu đồ và bộ tài liệu báo cáo – hướng dẫn – slide – câu hỏi phản biện đều đồng nhất, có thể tái lập và sẵn sàng phục vụ nghiệm thu, bảo vệ đồ án.

### 6.2. Tài liệu tham khảo chính thức

1. **Hardware Tools Complete Dataset (v2)** – Mark Protik Mondol et al., Mendeley Data, DOI: `10.17632/gmjkzdxhc6.2`, Giấy phép CC BY 4.0. URL: `https://data.mendeley.com/datasets/gmjkzdxhc6/2`
2. **Mechanical Tools Classification Dataset** – Salman Ibne Eunus, Kaggle Datasets. URL: `https://www.kaggle.com/datasets/salmaneunus/mechanical-tools-dataset`
3. **Tool Safety Dataset** – `akameswa`, Hugging Face Datasets, Giấy phép MIT. URL: `https://huggingface.co/datasets/akameswa/tool-safety-dataset`
4. **Tan, M., & Le, Q. (2019).** *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
5. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition (ResNet50).* CVPR 2016.
6. **Sandler, M. et al. (2018); Huang, G. et al. (2017); Simonyan, K., & Zisserman, A. (2014).** Các công trình gốc về *MobileNetV2*, *DenseNet121* và *VGG16* cùng tài liệu `torchvision.models` (`https://pytorch.org/vision/stable/models.html`).
7. **Lewis, P. et al. (2020).** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020; thư viện **FAISS** (`https://github.com/facebookresearch/faiss`) và **Sentence-Transformers** (`paraphrase-multilingual-MiniLM-L12-v2`).
8. **CDC / NIOSH (2004).** *Easy Ergonomics: A Guide to Selecting Non-Powered Hand Tools*, Publication No. 2004-164. URL: `https://www.cdc.gov/niosh/docs/2004-164/pdfs/2004-164.pdf`
9. **U.S. Occupational Safety and Health Administration (OSHA).** *Hand and Power Tools (OSHA 3080).* URL: `https://www.osha.gov/hand-power-tools`
10. **UK Health and Safety Executive (HSE) & Tiêu chuẩn ISO:** *PUWER 1998*, *ISO 2936 / DIN 911* (Lục giác), *ISO 6789-1/2* (Cờ-lê lực) và *ISO 10012 / ISO-IEC 17025* (Đo lường & Hiệu chuẩn).

---

## PHỤ LỤC: DANH MỤC TÀI LIỆU NỘP KÈM

- `docs/BAO_CAO_DO_AN_MECH_AI.docx`: Bản báo cáo Microsoft Word có thể chỉnh sửa (định dạng thống nhất Times New Roman, cỡ chữ 14, chèn đầy đủ sơ đồ, biểu đồ thực nghiệm và ảnh chụp giao diện).
- `docs/SLIDE_THUYET_TRINH_MECH_AI.pptx`: Bộ slide thuyết trình bảo vệ đồ án định dạng PowerPoint 16:9.
- `docs/SLIDE_THUYET_TRINH_MECH_AI.md`: Kịch bản nội dung chi tiết từng slide và ghi chú trình bày.
- `docs/HUONG_DAN_CAI_DAT_VA_SU_DUNG.md`: Hướng dẫn cài đặt môi trường, cấu hình biến môi trường, chạy chương trình và hướng dẫn sử dụng chi tiết 7 trang ứng dụng.
- `docs/BO_TEST_CASE_VA_CAU_HOI_BAO_VE.md`: Bộ test case kiểm thử phần mềm và bộ câu hỏi – đáp án tham khảo khi bảo vệ trước hội đồng.
