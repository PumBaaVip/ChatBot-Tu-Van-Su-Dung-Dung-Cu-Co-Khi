# Kiến trúc dự án Chatbot Cơ khí MECH AI (Pure ML)

## 1. Mục tiêu và phạm vi

MECH AI cho phép người dùng tải hình ảnh dụng cụ cơ khí hoặc đặt câu hỏi tiếng Việt trực tiếp trên giao diện web phong cách ChatGPT để nhận diện **hơn 30 loại dụng cụ cơ khí** (36 mục từ 3 bộ dữ liệu) và trò chuyện tư vấn nhiều lượt mà **không cần RAG, FAISS hay LLM API trả phí**.

5 nhóm ý định câu hỏi được phân loại bằng mô hình Machine Learning (`TF-IDF + LogisticRegression`):

| Nhãn | Nội dung | Ví dụ câu hỏi |
|---|---|---|
| `cong_dung` | Công dụng của dụng cụ | Mỏ lết dùng để làm gì? |
| `cach_chon` | Tiêu chí lựa chọn | Nên chọn cờ lê cố định hay mỏ lết? |
| `huong_dan` | Hướng dẫn thao tác đúng kỹ thuật | Cách sử dụng thước cặp đúng chuẩn? |
| `bao_quan` | Bảo quản và vệ sinh sau khi dùng | Bảo quản thước cặp và cờ lê thế nào? |
| `an_toan` | Lưu ý an toàn & PPE | Dùng máy khoan cầm tay cần lưu ý an toàn gì? |

## 2. Luồng xử lý chính

```text
streamlit_app.py nạp SQLite, Intent ML, kho tri thức và Model Router (15 CNN)
    ↓
frontend/chat_view.py nhận câu hỏi văn bản và/hoặc ảnh từ nút (+)
    ↓
ChatService.process_turn()
    ├── Có ảnh? → ModelRouter.route() chọn mô hình tốt nhất trong 15 checkpoint
    │               → gán active_tool_id vào phiên để hỏi đáp nối tiếp
    ├── ToolMatcher.find() tìm mã dụng cụ (hoặc dùng active_tool_id từ ảnh vừa gửi)
    ├── IntentPredictor.predict() dự đoán ý định bằng TF-IDF + LogisticRegression
    └── KnowledgeRepository lấy nội dung + nguồn từ data/tools.json & data/answers.json
    ↓
Lưu hội thoại + ảnh vào database/mech_ai.db và hiển thị lên giao diện ChatGPT-like
```

## 3. Luồng huấn luyện

- **Intent ML (`python -m training.train`):** Đọc `data/intents.csv`, chia stratified 75/25 đánh giá bằng `classification_report` & `confusion_matrix`, sau đó huấn luyện toàn bộ và lưu tại `models/intent_pipeline.joblib`.
- **Vision CNN (`models/dataset_{1,2,3}/`):** 15 mô hình (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16` × 3 dataset) được giữ nguyên vẹn checkpoint đã huấn luyện và tách riêng `class_mapping.json` từng dataset.
