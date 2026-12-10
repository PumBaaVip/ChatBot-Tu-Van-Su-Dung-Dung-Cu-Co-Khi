# KỊCH BẢN SLIDE THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN – MECH AI

*(Tương ứng bộ slide PowerPoint chỉnh sửa tại `docs/SLIDE_THUYET_TRINH_MECH_AI.pptx` – Tổng cộng 14 slide, thời lượng trình bày đề xuất ~10–12 phút)*

---

## Slide 1: Trang bìa
- **Tiêu đề:** MECH AI – HỆ THỐNG NHẬN DIỆN VÀ TƯ VẤN DỤNG CỤ CƠ KHÍ THÔNG MINH
- **Phụ đề:** Kết hợp Học sâu (Transfer Learning CNN), RAG (FAISS + Embeddings), CSDL SQLite và Web Streamlit
- **Ghi chú trình bày (~30s):** Giới thiệu đề tài, động lực kết hợp Thị giác máy tính + RAG cho môi trường xưởng/đào tạo cơ khí.

## Slide 2: Đặt vấn đề & Mục tiêu đồ án
- **Vấn đề thực tế:** Sinh viên và thợ mới dễ nhầm lẫn biến thể dụng cụ cầm tay (mỏ lết/cờ-lê, 3 loại kìm, đầu vít), thiếu hướng dẫn thao tác và cảnh báo PPE kịp thời; Chatbot LLM thuần dễ suy diễn sai thiếu trích dẫn.
- **5 Mục tiêu:** (1) Tiền xử lý 3 dataset độc lập chống data leakage; (2) Huấn luyện & đánh giá 15 mô hình (5 CNN × 3 dataset); (3) Chatbot RAG tiếng Việt có trích nguồn & từ chối ngoài miền; (4) CSDL SQLite 9 bảng tích hợp Top-3 + hỏi nối tiếp; (5) Web Streamlit 7 trang + kiểm thử toàn hệ thống.

## Slide 3: Kiến trúc tổng thể 4 tầng hệ thống MECH AI
- **Nội dung:** Phân tách rõ Presentation (`app/`), Application Service (`MechAIIntegratedService`), AI Engine (`ToolPredictor` PyTorch + `FAISS/MiniLM` + `LLM Adapter`), và Persistence (`mech_ai.db`, 15 checkpoint, 3 `class_mapping.json`).
- **Hình ảnh đính kèm:** `docs/submission_assets/fig_01_system_architecture.png`.

## Slide 4: Luồng hoạt động đầu-cuối (Nhận diện & Tư vấn RAG)
- **Nội dung:** Kiểm định ảnh (`<=10MB`, `>=32px`, EXIF, SHA-256) → PyTorch Top-3 + Ngưỡng tin cậy `0.55` → Gắn `tool_knowledge` SQLite → Truy vấn RAG FAISS (ngưỡng bằng chứng `>= 0.40`, lọc ngữ cảnh ngoài miền) → LLM / Fallback an toàn + Lưu SQLite.
- **Hình ảnh đính kèm:** `docs/submission_assets/fig_02_activity_workflow.png`.

## Slide 5: Thiết kế Cơ sở dữ liệu quan hệ SQLite (9 bảng)
- **Nội dung:** `tool_categories (9)`, `tools (37)`, `tool_knowledge (37)`, `documents (5)`, `model_experiments (15)`, `conversations`, `model_results`, `chat_messages`, `feedback`. Áp dụng `PRAGMA foreign_keys = ON`, `CHECK` và `UNIQUE`.
- **Hình ảnh đính kèm:** `docs/submission_assets/fig_03_database_er_schema.png`.

## Slide 6: 3 Bộ dữ liệu độc lập & Quy trình chống Data Leakage
- **Nội dung:**
  - `dataset_1` (Mendeley CC BY 4.0, 24 lớp): `4,592` ảnh gốc → `5,173` mẫu (`3,642 / 771 / 760`).
  - `dataset_2` (Kaggle, 8 lớp bối cảnh thật): `7,527` ảnh → loại `156` trùng lặp → `7,371` mẫu (`5,157 / 1,107 / 1,107`).
  - `dataset_3` (Hugging Face MIT, 16 lớp): `7,423` ảnh → lọc `Hand` & `<32px` → `25,438` mẫu (`17,797 / 3,829 / 3,812`).
- **Điểm nhấn kỹ thuật:** Khử trùng `SHA-256 + dHash` và **chia tập theo ảnh nguồn trước khi crop BBox (`Overlap = 0`)**.
- **Hình ảnh đính kèm:** `docs/submission_assets/fig_04_training_pipeline.png`.

## Slide 7: Kết quả thực nghiệm 15 mô hình trên tập Test độc lập
- **Nội dung bảng tóm tắt theo từng dataset:**
  - `dataset_1` (24 lớp, 760 Test): Dẫn đầu `ResNet50` (**99.08%**), `DenseNet121` (98.95%), `EfficientNetB0` (**98.16%**).
  - `dataset_2` (8 lớp, 1107 Test): Dẫn đầu F1-Macro `EfficientNetB0` (**90.66%**, Acc 88.35%), `ResNet50` (88.62% Acc / 90.17% F1).
  - `dataset_3` (16 lớp, 3812 Test): `DenseNet121` (**99.06%**), `EfficientNetB0` (**99.03%**), `ResNet50` (98.95%).
- **Lưu ý phương pháp luận:** Không so Accuracy chéo 3 dataset như cùng một bài kiểm tra do khác số lớp, bối cảnh nền và phân bố mẫu.

## Slide 8: Biểu đồ Đánh đổi Hiệu năng – Tốc độ – Tài nguyên & Lựa chọn mô hình
- **Nội dung:** Lý do chọn **`efficientnet_b0`** (Điểm tổng hợp **0.8959**): Inference CPU **`14.08 ms/ảnh`** (nhanh gần 3× ResNet50 và 7.3× VGG16), dung lượng **`46.56 MB`**, ổn định qua cả 3 dataset.
- **Hình ảnh đính kèm:** `results/charts/15_models_tradeoff_overview.png` và `results/confusion_matrix/dataset_1_efficientnet_b0_confusion_matrix.png`.

## Slide 9: Hệ thống Chatbot AI kết hợp RAG & Đánh giá định lượng
- **Nội dung:** Kho tri thức `5` nguồn gốc (CDC/NIOSH 2004-164 20 trang, OSHA 3080, HSE PUWER 1998, ISO 2936/6789/10012) → `24` đơn vị tài liệu → `100` chunks FAISS (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Kết quả đánh giá trên 15 câu hỏi (`extractive_rag`):** In-domain Answer `100%`, Source Hit `100%`, Safety Inclusion `100%`, Abstention Accuracy `100%` (`Cosine 0.6963 vs 0.2367`), Fact Coverage `74.58%`. Hỗ trợ đổi OpenAI/Gemini/Ollama qua cấu hình & tự hạ cấp an toàn khi mất mạng.

## Slide 10: Giao diện Web công nghiệp Streamlit 7 trang
- **Nội dung:** Phong cách Navy/White/Slate/Blue; 7 trang đầy đủ chức năng kết nối thực tế tới PyTorch, RAG và SQLite; hỗ trợ hỏi nối tiếp ngay từ kết quả ảnh nhận diện.
- **Hình ảnh đính kèm:** `docs/submission_assets/ui_01_home_page.png` và `docs/submission_assets/ui_07_system_diagnostics.png`.

## Slide 11: Kiểm thử toàn hệ thống & Bảo mật (Giai đoạn 9)
- **Nội dung:** `pytest -v`: **56 passed, 0 failed**; kiểm toán E2E: **15/15 kịch bản ĐẠT**; 0 API key cứng trong mã nguồn; khắc phục thực tế xung đột OpenMP Windows (`KMP_DUPLICATE_LIB_OK`), fallback mất kết nối LLM, chặn sai `class_mapping` giữa các dataset; RAM đỉnh `850.3 MB`.

## Slide 12: Phần đã hoàn thành vs Hạn chế tồn tại
- **Đã hoàn thành:** Trọn vẹn pipeline dữ liệu – huấn luyện 15 mô hình – RAG/Chatbot – SQLite 9 bảng – Web UI 7 trang – kiểm thử E2E.
- **Hạn chế trung thực:** Phân loại đơn nhãn (chưa detect nhiều vật thể cùng lúc); `dataset_2` có nhiễu nền & lớp `Pebbels` (Acc ~88.4%); bộ test RAG định lượng chạy chế độ `extractive_rag` cục bộ; ứng dụng đơn máy chưa có Auth đa người dùng.

## Slide 13: Hướng phát triển tương lai
- Nâng cấp lên **Object Detection (YOLOv8 / RT-DETR)** cho nhiều dụng cụ đồng thời.
- Bổ sung Hybrid Search (BM25 + Dense) + Reranker và sổ tay CNC / TCVN.
- Xuất **ONNX / TensorRT**, đóng gói **Docker** + PostgreSQL + Multi-user Auth.

## Slide 14: Tổng kết & Q&A
- Tóm tắt thông điệp cốt lõi: *MECH AI — Nhanh (`14 ms`), Nhẹ (`46.6 MB`), Trung thực (Grounded RAG + Nguồn trích dẫn) và Sẵn sàng mở rộng.*
- Trân trọng cảm ơn Hội đồng & Mời đặt câu hỏi phản biện.
