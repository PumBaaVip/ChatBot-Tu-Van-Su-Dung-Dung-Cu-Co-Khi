# BỘ TEST CASE KIỂM THỬ & CÂU HỎI PHẢN BIỆN BẢO VỆ ĐỒ ÁN – MECH AI

---

## PHẦN A: TỔNG HỢP BỘ TEST CASE KIỂM THỬ HỆ THỐNG

### A.1. Tóm tắt bộ Unit Test & Integration Test tự động (`pytest`)

Lệnh thực thi: `.\.venv\Scripts\python.exe -m pytest -v`  
Kết quả xác minh sau chỉnh sửa cuối cùng: **56 passed, 0 failed** trên 9 bộ tệp kiểm thử:

| Tệp kiểm thử | Giai đoạn | Phạm vi kiểm chứng chính |
| :--- | :---: | :--- |
| `tests/test_stage1_setup.py` | Stage 1 | Cấu trúc thư mục, cấu hình động `BASE_DIR`, đảm bảo không hardcode secret trong mã nguồn |
| `tests/test_stage2_dataset_inspector.py` | Stage 2 | Đọc chính xác metadata 3 định dạng COCO JSON, Folder Classification và Parquet |
| `tests/test_stage3_preprocessing.py` | Stage 3 | Loại ảnh lỗi/nhỏ `< 32 px`, khử trùng SHA-256 & dHash, bảo toàn `Overlap = 0` khi crop BBox |
| `tests/test_stage4_training.py` | Stage 4 | Khởi tạo đủ 5 kiến trúc CNN, `EarlyStopping`, `class_weights`, lưu/nạp checkpoint `best_model.pt` |
| `tests/test_stage5_evaluation.py` | Stage 5 | Tính Accuracy/Precision/Recall/F1, sinh Confusion Matrix, xuất CSV/JSON & xếp hạng mô hình |
| `tests/test_stage6_rag_chatbot.py` | Stage 6 | Đọc PDF/MD/TXT, chunking `500/80`, truy xuất FAISS, trích nguồn và từ chối ngoài miền `< 0.40` |
| `tests/test_stage7_database_prediction.py` | Stage 7 | Toàn vẹn 9 bảng SQLite PK/FK/CHECK, ngăn sai lệch `class_mapping` giữa 3 dataset, lưu lịch sử |
| `tests/test_stage8_streamlit_app.py` | Stage 8 | Kiểm tra render không ngoại lệ toàn bộ 7 trang Streamlit qua `AppTest` |
| `tests/test_stage9_e2e_integration.py` | Stage 9 | Kiểm thử tích hợp E2E, fallback mất kết nối LLM, hỏng SQLite, ảnh sai định dạng, thiếu API key |

### A.2. Bộ 15 Test Case Tích hợp Đầu-Cuối (E2E System Test Cases)

Nguồn dữ liệu đo thực tế từ `scripts/run_stage9_system_audit.py` và `docs/SYSTEM_TEST_REPORT.md`:

| Mã TC | Tên kịch bản | Dữ liệu đầu vào | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `TC-01` | Khởi động ứng dụng | Chạy `main.check_environment()` & `AppTest(app/main.py)` | Thoát mã 0, Trang chủ hiển thị không ngoại lệ | `env_rc=0`, Trang chủ, `0` ngoại lệ, `3970.1 ms` | **ĐẠT** |
| `TC-02` | Tải ảnh dụng cụ hợp lệ | Ảnh Test thật `Adjustable Wrench` (`dataset_1`) | Kiểm định đuôi, kích thước `>=32px`, SHA-256 & chuyển RGB | Đọc hợp lệ, `sha256=2387c803f0a2...`, chuyển RGB | **ĐẠT** |
| `TC-03` | Nhận diện dụng cụ PyTorch | `dataset_1 / efficientnet_b0`, `top_k=3`, ngưỡng `0.55` | Top-1 = `Adjustable Wrench`, `conf >= 0.55`, đủ Top-3 | Top-1 `'Adjustable Wrench'`, `99.47%`, `116.0 ms`, Top-3 | **ĐẠT** |
| `TC-04` | Tra cứu tri thức SQLite | Nhãn `'Adjustable Wrench'` -> `tools` & `tool_knowledge` | Đủ công dụng, hướng dẫn, bảo quản, PPE, cảnh báo | `tool_key='adjustable_wrench'`, đủ trường kiến thức | **ĐẠT** |
| `TC-05` | Hỏi nối tiếp về ảnh | *"Dụng cụ này đặt chiều kéo như thế nào cho an toàn và bảo quản ra sao?"* | Giữ ngữ cảnh ảnh và tìm thấy bằng chứng liên quan | `has_sufficient_evidence=True`, `latency=9123.4 ms` | **ĐẠT** |
| `TC-06` | Truy xuất RAG FAISS | Tìm kiếm trên `100` chunks vector `MiniLM-L12-v2` | Truy xuất trúng tài liệu mỏ lết/an toàn với `score >= 0.40` | `max_score=0.6615`, trúng `04_an_toan...` & `01_co_le...` | **ĐẠT** |
| `TC-07` | Trả lời tiếng Việt đúng chuyên môn | Chế độ grounded Vietnamese synthesis | Trả lời tiếng Việt mạch lạc, nhắc PPE & an toàn | `1393` ký tự tiếng Việt chuẩn chuyên ngành | **ĐẠT** |
| `TC-08` | Hiển thị nguồn tham khảo | Kiểm tra `SourceCitation` & khối trích dẫn | Đính kèm tên tệp nguồn, mục và URL chuẩn | `2` nguồn trích dẫn kèm khối `Nguồn tham khảo` | **ĐẠT** |
| `TC-09` | Lưu lịch sử SQLite | Bảng `conversations`, `chat_messages`, `model_results` | Lưu đủ 2 tin nhắn liên kết `related_prediction_id` | `chat_messages=2`, `model_results=1`, `FK=1` | **ĐẠT** |
| `TC-10` | Tìm kiếm thư viện dụng cụ | Từ khóa `'thước'` trên 37 dụng cụ SQLite | Trả về các dụng cụ đo lường khớp từ khóa | 3 kết quả: Thước cặp, Thước cuộn, Thước thép | **ĐẠT** |
| `TC-11` | Xem kết quả 15 mô hình | Truy vấn `model_experiments` & kiểm tra biểu đồ PNG | Đủ 15 lượt thực nghiệm, gắn cờ đề xuất `efficientnet_b0` | `rows=15`, `recommended=['efficientnet_b0']` | **ĐẠT** |
| `TC-12` | Xử lý ảnh sai định dạng / kích thước | Tệp `fake.txt` và `tiny.png` (`8×8 px`) | Từ chối an toàn bằng `ValueError`, không sập UI | `caught_ext=True`, `caught_tiny=True` | **ĐẠT** |
| `TC-13` | Xử lý câu hỏi ngoài phạm vi | *"Hôm nay giá vàng và cổ phiếu công nghệ Mỹ biến động thế nào?"* | Từ chối bằng `NO_EVIDENCE_MESSAGE`, `sources=[]` | `max_score=0.2057`, `abstained=True`, `sources=[]` | **ĐẠT** |
| `TC-14` | Thiếu mô hình / nhầm nhãn / thiếu API key | Thư mục rỗng; dùng mapping `dataset_2` cho `dataset_1`; `openai_api_key=''` | Chặn bằng `FileNotFoundError` / `ValueError` | `missing_ckpt=True`, `cross_mapping=True`, `missing_key=True` | **ĐẠT** |
| `TC-15` | Mất kết nối LLM tại runtime | Giả lập `httpx.ConnectError` trên `OllamaLLMClient` | `allow_fallback=True` chuyển sang RAG nội bộ; `False` ném lỗi | `used_fallback=True` (`extractive_rag`), `strict_raised=True` | **ĐẠT** |

---

## PHẦN B: BỘ CÂU HỎI VÀ ĐÁP ÁN THAM KHẢO KHI BẢO VỆ ĐỒ ÁN

### Câu 1: Vì sao đồ án sử dụng tới 3 bộ dữ liệu khác nhau mà không gộp chung thành một tập lớn để huấn luyện?
**Đáp án tham khảo:**  
Thứ nhất, 3 bộ dữ liệu có cấu trúc nhãn khác nhau (24 lớp ở `dataset_1`, 8 lớp ở `dataset_2` có cả `Pebbels` và `Toolbox`, 16 lớp ở `dataset_3`). Nếu gộp gượng ép sẽ gây xung đột ngữ nghĩa nhãn (nhiều lớp trùng tên nhưng phạm vi định nghĩa khác nhau). Thứ hai, việc giữ độc lập 3 bộ dữ liệu cho phép thực nghiệm công bằng 5 kiến trúc trên 3 bài toán khác nhau (ảnh crop cân bằng, ảnh bối cảnh tự nhiên có nhiễu, ảnh crop quy mô lớn mất cân bằng), qua đó chứng minh năng lực tổng quát hóa thực sự của kiến trúc được chọn. Hệ thống khóa chặt `class_mapping.json` riêng cho từng dataset để tuyệt đối không dùng nhầm nhãn.

### Câu 2: Làm sao nhóm đảm bảo không xảy ra rò rỉ dữ liệu (Data Leakage) khi chuyển đổi Dataset 1 (COCO) và Dataset 3 (Parquet) sang bài toán phân loại ảnh?
**Đáp án tham khảo:**  
Nếu cắt tất cả bounding box trước rồi mới chia `train / val / test`, hai dụng cụ nằm trên cùng một tấm ảnh bàn làm việc có thể rơi vào cả tập `train` và tập `test` với cùng ánh sáng và nền, làm Accuracy tăng ảo. Do đó, pipeline trong `src/preprocessing/` thực hiện hai lớp bảo vệ: (1) khử trùng lặp hai tầng trước chia tập bằng `SHA-256` (trùng byte) và `dHash 256-bit` (gần giống trực quan, loại được `156` ảnh trùng trong `dataset_2` và `3` ảnh trong `dataset_3`); (2) **chia phân tầng 70/15/15 theo danh sách ảnh nguồn gốc TRƯỚC khi crop bounding box**, sau đó mới cắt box kèm lọc box `< 32 px`. Biểu đồ và log kiểm chứng cho thấy `Overlap = 0` giữa 3 tập.

### Câu 3: Tại sao trên Dataset 1 mô hình `ResNet50` đạt Test Accuracy 99.08% cao hơn `EfficientNetB0` (98.16%), nhưng hệ thống lại chọn `EfficientNetB0` làm mô hình triển khai mặc định?
**Đáp án tham khảo:**  
Trong ứng dụng thực tế không chỉ nhìn riêng Accuracy mà cần cân bằng giữa độ chính xác, tốc độ suy luận CPU và tài nguyên lưu trữ. So với `ResNet50` (trung bình `40.13 ms/ảnh`, checkpoint `269.84 MB`), **`EfficientNetB0` nhanh gấp `~2.85 lần` trên CPU (`14.08 ms/ảnh`) và nhẹ gấp `~5.8 lần` (`46.56 MB`)**, trong khi độ chính xác trên `dataset_1` chỉ kém `0.92` điểm phần trăm (`98.16%` vs `99.08%`), đồng thời trên `dataset_2` lại đạt **F1-Macro cao nhất (`90.66%`)** và trên `dataset_3` đạt `99.03%`. Tính theo bảng điểm đa tiêu chí, `EfficientNetB0` dẫn đầu toàn cục với `0.8959` điểm.

### Câu 4: Giải thích vì sao Accuracy trên Dataset 2 (~88.6%) thấp hơn Dataset 1 (~99.1%) và Dataset 3 (~99.1%)? Có thể kết luận mô hình trên Dataset 2 kém không?
**Đáp án tham khảo:**  
Không thể lấy Accuracy của 3 dataset so trực tiếp như cùng một bài kiểm tra vì bản chất dữ liệu khác nhau: `dataset_1` và `dataset_3` sử dụng vùng cắt bounding-box quanh đối tượng nên ít nhiễu nền, còn `dataset_2` là ảnh toàn cảnh thu thập đa nguồn ngoài thực tế (nền lộn xộn, nhiều góc chụp khác nhau, độ mất cân bằng `imbalance_ratio = 8.0` và có cả lớp `Pebbels` - sỏi đá). Việc giữ nguyên nhãn benchmark gốc của Kaggle và đạt `F1-Macro 90.66%` (`EfficientNetB0`) với độ chênh lệch Val-Test nhỏ (`0.99` điểm phần trăm) chứng tỏ mô hình hội tụ thực chất mà không bị overfit.

### Câu 5: Cơ chế chống bịa thông tin (Hallucination) của Chatbot MECH AI hoạt động như thế nào?
**Đáp án tham khảo:**  
Chatbot kiểm soát qua 3 lớp: (1) Mọi câu hỏi đều đi qua RAG FAISS (`paraphrase-multilingual-MiniLM-L12-v2`, `IndexFlatIP`); (2) Nếu điểm tương đồng Cosine cao nhất `max_score < 0.40`, hệ thống từ chối trả lời ngay bằng thông điệp chuẩn `NO_EVIDENCE_MESSAGE` kèm `sources=[]` mà không gọi LLM bịa đáp án; (3) Khi người dùng đang xem kết quả nhận diện ảnh nhưng hỏi câu ngoài miền (ví dụ giá vàng, bóng đá), hàm `_should_bind_vision_to_query()` không tự động ghép tên dụng cụ vào truy vấn, nhờ đó đạt **100% Abstention Accuracy** trên bộ câu hỏi kiểm thử.

### Câu 6: Nếu không có khóa API của OpenAI/Gemini hoặc mạng Internet bị ngắt giữa chừng thì Chatbot có dừng hoạt động không?
**Đáp án tham khảo:**  
Không. Thứ nhất, hệ thống hỗ trợ sẵn chế độ **`extractive_rag`** chạy hoàn toàn nội bộ không cần API key. Thứ hai, từ Giai đoạn 9, hàm `MechAIAssistant.ask()` trang bị cơ chế `allow_fallback=True` bọc quanh lời gọi LLM từ xa (`OpenAI`, `Gemini`, `Ollama`): nếu xảy ra lỗi mạng hoặc timeout tại runtime, Chatbot tự động chuyển sang bộ tổng hợp `extractive_rag` từ tài liệu đã truy xuất và hiển thị cảnh báo rõ ràng trên giao diện thay vì văng lỗi ứng dụng.

### Câu 7: Vì sao cần xử lý ngưỡng tin cậy 0.55 và Top-3 trong mô-đun nhận diện ảnh?
**Đáp án tham khảo:**  
Nhiều dụng cụ cơ khí có hình dáng rất giống nhau khi góc chụp khuất (ví dụ kìm bằng `Regular Pliers` với kìm mũi nhọn `Needle-Nose Pliers`, hoặc cờ-lê vòng miệng với mỏ lết). Khi ảnh mờ, thiếu sáng hoặc nằm ngoài phân bố tập học, xác suất dự đoán Top-1 có thể thấp. Việc đặt ngưỡng `0.55` giúp hệ thống chủ động gắn cờ `is_uncertain = 1` cảnh báo người dùng kiểm tra lại, đồng thời hiển thị **Top-3 ứng viên** để người dùng đối chiếu nhãn chính xác trước khi đọc hướng dẫn an toàn.

### Câu 8: Sự cố kỹ thuật khó nhất trong quá trình tích hợp đa mô-đun trên Windows là gì và nhóm đã giải quyết ra sao?
**Đáp án tham khảo:**  
Khi gọi suy luận PyTorch và truy xuất FAISS trong cùng một tiến trình Streamlit trên Windows, tiến trình bị thoát đột ngột do **xung đột OpenMP (`OMP: Error #15`)** giữa `libiomp5md.dll` của PyTorch và thư viện OpenMP đi kèm `faiss-cpu`. Giải pháp triệt để là đặt `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` ngay đầu tệp cấu hình trung tâm `config/settings.py` để biến môi trường được thiết lập trước khi bất kỳ mô-đun nào nạp PyTorch hay FAISS.

### Câu 9: Cơ sở dữ liệu SQLite lưu trữ những gì và làm sao đảm bảo tính toàn vẹn dữ liệu?
**Đáp án tham khảo:**  
CSDL SQLite gồm **9 bảng**: `tool_categories`, `tools`, `tool_knowledge`, `documents`, `model_experiments`, `conversations`, `model_results`, `chat_messages` và `feedback`. Mọi kết nối đều bật bắt buộc `PRAGMA foreign_keys = ON;`, kết hợp đầy đủ khóa chính, khóa ngoại (`ON DELETE CASCADE / RESTRICT / SET NULL`), ràng buộc `CHECK` (xác suất `[0,1]`, rating `1..5`, role hợp lệ, định dạng tài liệu) và `UNIQUE` (chống trùng cặp `(dataset_name, architecture)`).

### Câu 10: Nhóm nhìn nhận đâu là hạn chế lớn nhất hiện nay của đồ án và hướng nâng cấp tiếp theo là gì?
**Đáp án tham khảo:**  
Hạn chế lớn nhất là mô hình thị giác hiện đang thực hiện **phân loại đơn nhãn (Image Classification)** — tức mỗi khung ảnh chỉ nhận diện một dụng cụ chính chứ chưa khoanh vùng đồng thời nhiều dụng cụ trên cùng một bức ảnh hỗn hợp. Ngoài ra bộ kiểm thử RAG định lượng đang chạy ở chế độ `extractive_rag` nội bộ (`Mean Fact Coverage = 74.58%`) và chưa có xác thực đa người dùng. Hướng phát triển tiếp theo là nâng cấp lõi thị giác sang Object Detection thời gian thực (**YOLOv8 / RT-DETR**), mở rộng Hybrid Search + Reranker cho RAG, xuất ONNX/TensorRT và đóng gói Docker phục vụ triển khai thực tế tại xưởng.
