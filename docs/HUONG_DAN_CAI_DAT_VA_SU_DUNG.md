# HƯỚNG DẪN CÀI ĐẶT, CHẠY CHƯƠNG TRÌNH VÀ SỬ DỤNG – MECH AI

Tài liệu này hướng dẫn chi tiết cách cài đặt môi trường, cấu hình bảo mật biến môi trường, khởi động ứng dụng Web Streamlit, chạy bộ kiểm thử và khai thác đầy đủ 7 chức năng của hệ thống **MECH AI**.

---

## PHẦN 1: HƯỚNG DẪN CÀI ĐẶT

### 1.1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (64-bit) hoặc Linux/macOS.
- **Python:** Khuyến nghị **Python 3.11** (kiểm chứng thực tế trên `Python 3.11.1`).
- **Bộ nhớ RAM:** Tối thiểu `8 GB` (khuyến nghị `16 GB`; quá trình chạy đồng thời PyTorch + MiniLM Embeddings + FAISS + Streamlit tiêu thụ khoảng `~850 MB` RAM tiến trình).
- **Dung lượng đĩa trống:** Tối thiểu `5 GB` cho mã nguồn, môi trường `.venv`, 15 checkpoint thật, FAISS Index và SQLite database.
- **GPU (tùy chọn):** Không bắt buộc khi suy luận ứng dụng (toàn bộ suy luận `EfficientNetB0` trên CPU đạt trung bình `14.08 ms/ảnh`). GPU (như Google Colab T4) chỉ cần khi huấn luyện lại mô hình.

### 1.2. Các bước cài đặt môi trường ảo và thư viện

Mở PowerShell tại thư mục gốc dự án (`C:\DoAn2_CHATBOT`) và thực hiện tuần tự:

```powershell
# 1. Tạo môi trường ảo Python 3.11
python -m venv .venv

# 2. Kích hoạt môi trường ảo (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Nâng cấp pip và cài đặt toàn bộ thư viện phụ thuộc
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 1.3. Cấu hình biến môi trường bảo mật (`.env`)

Hệ thống **không lưu API key trực tiếp trong mã nguồn**. Sao chép tệp mẫu `.env.example` sang `.env` tại thư mục gốc và điền thông số tùy theo nhà cung cấp LLM muốn dùng:

```powershell
Copy-Item .env.example .env
```

Các tùy chọn `LLM_PROVIDER` hỗ trợ trong `.env` (hoặc đổi trực tiếp trên thanh cấu hình của trang Chatbot):
- **`extractive_rag` (Mặc định ngoại tuyến an toàn):** Tổng hợp câu trả lời tiếng Việt có trích dẫn nguồn trực tiếp từ các chunks RAG FAISS, **không cần API key**, hoạt động ngay cả khi mất Internet.
- **`openai`:** Đặt `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini` và điền `OPENAI_API_KEY=...` (có thể tùy chỉnh `OPENAI_BASE_URL` nếu dùng proxy/endpoint tương thích OpenAI).
- **`gemini`:** Đặt `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash` và điền `GEMINI_API_KEY=...`.
- **`ollama` (LLM cục bộ):** Đặt `LLM_PROVIDER=ollama`, chọn model (như `qwen2.5:7b` hoặc `llama3.1`) và trỏ `OLLAMA_BASE_URL=http://localhost:11434`.

### 1.4. Kiểm tra hoặc tái tạo Cơ sở dữ liệu & Chỉ mục FAISS (nếu cần)

Nếu tệp `database/mech_ai.db` hoặc `data/knowledge_base/faiss_index/` chưa tồn tại, hệ thống sẽ tự khởi tạo khi chạy, hoặc có thể chủ động đồng bộ qua dòng lệnh:

```powershell
# Kiểm tra môi trường
.\.venv\Scripts\python.exe main.py

# Đồng bộ kho kiến thức FAISS (100 chunks từ 5 tài liệu gốc) & DB SQLite (9 bảng)
.\.venv\Scripts\python.exe -c "from src.rag import KnowledgeRetriever; KnowledgeRetriever().ensure_index(force_rebuild=True)"
.\.venv\Scripts\python.exe -c "from src.database import seed_initial_data; seed_initial_data()"
```

---

## PHẦN 2: HƯỚNG DẪN CHẠY CHƯƠNG TRÌNH VÀ KIỂM THỬ

### 2.1. Khởi chạy ứng dụng Web Streamlit MECH AI

Từ thư mục gốc `C:\DoAn2_CHATBOT`, chạy lệnh:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Sau vài giây, trình duyệt mặc định mở địa chỉ `http://localhost:8501`. Nhấn `Ctrl + C` tại cửa sổ terminal để dừng máy chủ khi kết thúc.

### 2.2. Chạy bộ kiểm thử tự động & kiểm toán hệ thống

```powershell
# Chạy toàn bộ 56 unit & integration tests (Giai đoạn 1 - 9)
.\.venv\Scripts\python.exe -m pytest -v

# Chạy kiểm thử tích hợp 15 kịch bản E2E & xuất báo cáo SYSTEM_TEST_REPORT.md
.\.venv\Scripts\python.exe scripts/run_stage9_system_audit.py

# Tái đánh giá RAG trên 15 câu hỏi chuẩn & xuất CHATBOT_RAG_REPORT.md
.\.venv\Scripts\python.exe -c "from src.chatbot.evaluator import run_chatbot_evaluation; run_chatbot_evaluation()"
```

---

## PHẦN 3: TÀI LIỆU HƯỚNG DẪN SỬ DỤNG 7 TRANG ỨNG DỤNG

### Trang 1: Trang chủ (`🏠 Trang chủ`)
- Hiển thị tổng quan kiến trúc MECH AI, **4 thẻ KPI** thống kê thời gian thực từ SQLite (`37` dụng cụ trong thư viện, `15` lượt thực nghiệm mô hình, `5` tài liệu / `100` chunks RAG, tổng lượt nhận diện và hội thoại đã lưu).
- Cung cấp **4 nút tác vụ nhanh** chuyển thẳng sang Nhận diện, Chatbot, Thư viện hoặc Đánh giá mô hình.

### Trang 2: Nhận diện dụng cụ (`🔍 Nhận diện dụng cụ`)
1. Chọn **Bộ dữ liệu** (`dataset_1` 24 lớp khuyến nghị, `dataset_2` 8 lớp hoặc `dataset_3` 16 lớp) và **Kiến trúc mô hình** (mặc định `efficientnet_b0`). Lưu ý: Hệ thống tự động khóa đúng tệp `class_mapping.json` của bộ dữ liệu đó để tránh sai nhãn.
2. Điều chỉnh **Ngưỡng tin cậy** (mặc định `0.55`).
3. Tải ảnh dụng cụ định dạng `.jpg`, `.jpeg`, `.png`, `.webp` hoặc `.bmp` (tối đa `10 MB`, cạnh tối thiểu `32 px`).
4. Nhấn **Nhận diện ngay** để xem: nhãn Top-1 tiếng Việt/tiếng Anh, độ tin cậy %, cảnh báo nếu dưới ngưỡng `0.55`, bảng xếp hạng **Top-3 ứng viên** và thẻ **Thông tin kỹ thuật & An toàn PPE** nạp từ SQLite.
5. Nhấn nút **"💬 Hỏi Chatbot về dụng cụ vừa nhận diện"** để chuyển ngay sang trang Chatbot với ngữ cảnh dụng cụ đang mở.

### Trang 3: Chatbot tư vấn (`💬 Chatbot tư vấn`)
1. Ở thanh cấu hình phía trên khung chat, chọn **Nhà cung cấp LLM** (`extractive_rag`, `openai`, `gemini`, `ollama`) và tên mô hình tương ứng. Nếu chọn OpenAI/Gemini mà chưa thiết lập trong `.env`, có thể nhập khóa API tạm thời cho phiên trình duyệt hiện tại.
2. Nhập câu hỏi tiếng Việt (ví dụ: *"Mỏ lết đặt chiều kéo thế nào cho an toàn?"*, *"So sánh tua-vít Phillips và Flathead?"*, *"Bảo quản thước cặp ra sao?"*). Nếu vừa chuyển từ trang Nhận diện sang, có thể hỏi nối tiếp (*"Dụng cụ này dùng thế nào và cần PPE gì?"*).
3. Chatbot trả lời bằng tiếng Việt kèm mục **📚 Nguồn tham khảo** (tên tệp, đoạn trích, độ tương đồng Cosine và URL tài liệu chuẩn). Với câu hỏi ngoài miền cơ khí, Chatbot chủ động từ chối trả lời để tránh sai lệch thông tin.
4. Có thể gửi **Đánh giá 1–5 sao** cho câu trả lời để lưu vào bảng `feedback` của SQLite.

### Trang 4: Thư viện dụng cụ (`📚 Thư viện dụng cụ`)
- Cho phép gõ từ khóa tìm kiếm (tiếng Việt hoặc tiếng Anh, ví dụ `"thước"`, `"kìm"`, `"wrench"`) và lọc theo 9 nhóm danh mục để xem công dụng, hướng dẫn thao tác, bảo quản và cảnh báo an toàn của cả `37` dụng cụ.

### Trang 5: Đánh giá mô hình (`📊 Đánh giá mô hình`)
- Trưng bày bảng số liệu thực nghiệm của toàn bộ **15 mô hình** (lọc theo dataset/kiến trúc), biểu đồ đánh đổi Hiệu năng – Tốc độ – Kích thước, biểu đồ Train/Val Loss và **Ma trận nhầm lẫn (Confusion Matrix)** cho từng cặp `(dataset, architecture)`.

### Trang 6: Lịch sử hội thoại (`🕘 Lịch sử hội thoại`)
- Tra cứu danh sách các phiên hội thoại đã lưu trong SQLite, xem chi tiết ảnh/dụng cụ đã nhận diện trong phiên (`model_results`), nội dung chat kèm nguồn trích dẫn (`chat_messages`) và các đánh giá phản hồi (`feedback`).

### Trang 7: Thông tin hệ thống (`⚙️ Thông tin hệ thống`)
- Kiểm tra nhanh tình trạng kỹ thuật: kết nối và số bản ghi của **9 bảng SQLite**, trạng thái đủ **15/15 checkpoint PyTorch**, tình trạng chỉ mục **FAISS Index** (`100` chunks) và nhà cung cấp **LLM** đang cấu hình.
