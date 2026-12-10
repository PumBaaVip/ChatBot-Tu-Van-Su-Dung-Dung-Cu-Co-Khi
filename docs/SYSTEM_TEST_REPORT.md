# BÁO CÁO KIỂM THỬ TÍCH HỢP TOÀN HỆ THỐNG – MECH AI (GIAI ĐOẠN 9)

- **Thời gian kiểm thử (UTC)**: `2026-11-15T03:17:32.974670+00:00`
- **Môi trường thực thi**: Python `3.11.1`, PyTorch `2.5.1+cpu`, CPU `12` luồng, RAM hệ thống `15.68 GB`
- **Tiêu thụ RAM tiến trình kiểm thử (RAG + PyTorch + Streamlit AppTest)**: `298.6 MB` → `850.3 MB`
- **Kết quả tổng hợp 15 kịch bản tích hợp**: **15/15 ĐẠT**

---

## 1. Bảng kết quả kiểm thử 15 kịch bản E2E thực tế

| # | Tên chức năng | Dữ liệu đầu vào | Kết quả mong đợi | Kết quả thực tế đo được | Trạng thái | Ghi chú / Khắc phục |
| ---: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | Khởi động ứng dụng MECH AI | Chạy main.check_environment() & khởi chạy app/main.py qua AppTest | Mã thoát 0, Trang chủ hiển thị sạch không ngoại lệ | env_rc=0, page='Trang chủ', exceptions=0, startup=3970.1 ms | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 2 | Tải hình ảnh dụng cụ | Ảnh Test thật: data\processed\dataset_1\test\Adjustable Wrench\5b62i3_jpg.rf.394491754a3757a35f1cc8cedc88a539_04145.jpg | Kiểm định kích thước/định dạng/SHA-256 & chuyển RGB hợp lệ | image='5b62i3_jpg.rf.394491754a3757a35f1cc8cedc88a539_04145.jpg', sha256=2387c803f0a2..., nạp RGB thành công | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 3 | Nhận diện dụng cụ (PyTorch) | Model dataset_1/efficientnet_b0 trên ảnh Adjustable Wrench, top_k=3, ngưỡng 0.55 | Top-1 = Adjustable Wrench, độ tin cậy >= 0.55, có Top-3 | Top-1='Adjustable Wrench' (Mỏ lết (Cờ lê điều chỉnh)), conf=99.47%, infer=116.0 ms, Top-3=3 | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 4 | Hiển thị thông tin dụng cụ từ SQLite | Tra cứu nhãn 'Adjustable Wrench' -> bảng tools + tool_knowledge | Truy xuất đủ công dụng, hướng dẫn, bảo quản, PPE, cảnh báo an toàn | tool_key='adjustable_wrench', có purpose=True, safety=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 5 | Đặt câu hỏi cho chatbot | Câu hỏi nối tiếp gắn ngữ cảnh ảnh: 'Dụng cụ này đặt chiều kéo như thế nào cho an toàn và bảo quản ra sao?' | Hệ thống tiếp nhận câu hỏi, giữ ngữ cảnh dụng cụ đang nhận diện | has_sufficient_evidence=True, latency=9123.4 ms | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 6 | RAG truy xuất đúng tài liệu | FAISS search trên 100 chunks (paraphrase-multilingual-MiniLM-L12-v2) | Truy xuất trúng '01_co_le_mo_let_luc_giac_tay_van_coc.md' với cosine >= 0.40 | max_score=0.6615, retrieved=['04_an_toan_lao_dong_va_bao_quan_dung_cu.txt', '01_co_le_mo_let_luc_giac_tay_van_coc.md'] | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 7 | Chatbot trả lời bằng tiếng Việt | Chế độ grounded Vietnamese synthesis | Trả lời tiếng Việt tự nhiên, đúng chuyên môn cơ khí & an toàn | Độ dài=1393 ký tự, chứa từ khóa chuyên môn tiếng Việt=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 8 | Hiển thị nguồn tham khảo | Kiểm tra danh sách SourceCitation và mục Nguồn tham khảo | Kèm danh sách tệp nguồn, mục, URL và điểm liên quan | Số nguồn=2, có block 'Nguồn tham khảo'=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 9 | Lưu lịch sử hội thoại & nhận diện | Kiểm tra SQLite tables: conversations, chat_messages, model_results | Lưu đủ 2 tin nhắn (user/assistant) gắn related_prediction_id và 1 model_results | chat_messages=2, model_results=1, related_prediction_id=1 | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 10 | Tìm kiếm trong thư viện dụng cụ | Từ khóa tìm kiếm: 'thước' trên 37 dụng cụ SQLite | Trả về các dụng cụ đo lường phù hợp (Thước cặp, Thước cuộn, Thước thép) | Tìm thấy 3 kết quả: ['Thước cặp (Thước kẹp du xích / điện tử)', 'Thước cuộn', 'Thước thép'] | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 11 | Xem kết quả đánh giá 15 mô hình | Truy vấn bảng model_experiments & biểu đồ PNG Stage 5 | Đủ 15 lượt thực nghiệm thật (5 kiến trúc × 3 dataset) và đủ biểu đồ PNG | rows=15, recommended=['efficientnet_b0'] | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 12 | Xử lý ảnh sai định dạng / kích thước | fake.txt (sai đuôi) và tiny.png (8x8px) | Từ chối an toàn bằng ValueError rõ ràng, không crash ứng dụng | caught_ext=True, caught_tiny=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 13 | Xử lý câu hỏi không liên quan | 'Hôm nay giá vàng và cổ phiếu công nghệ Mỹ biến động thế nào?' | Không bịa câu trả lời; trả về NO_EVIDENCE_MESSAGE và sources=[] | has_sufficient_evidence=False, max_score=0.2057, abstained=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 14 | Xử lý thiếu mô hình / nhầm nhãn / thiếu API key | Thư mục checkpoint rỗng; class_mapping của dataset_2 cho model dataset_1; openai_api_key='' | Chặn FileNotFoundError / ValueError tách biệt class_mapping & thiếu API key | missing_ckpt=True, cross_mapping_blocked=True, missing_key_blocked=True | **ĐẠT** | Hoạt động ổn định ngay lần kiểm thử đầu tiên |
| 15 | Xử lý mất kết nối LLM runtime | Giả lập httpx.ConnectError khi gọi OllamaLLMClient.generate | Chế độ mặc định (allow_fallback=True) hạ cấp an toàn về RAG nội bộ kèm cảnh báo; strict mode báo RuntimeError | used_fallback=True, fallback_provider='extractive_rag', sources=1, strict_raised=True | **ĐẠT** | Phát hiện và đã bổ sung cơ chế try/except + fallback an toàn trong `src/chatbot/assistant.py` ở Giai đoạn 9. |

---

## 2. Kiểm tra Bảo mật, Đường dẫn, Biến môi trường & Cơ sở dữ liệu

| Hạng mục kiểm tra | Kết quả thực tế | Trạng thái |
| :--- | :--- | :---: |
| Quét API key / secret cứng trong mã nguồn (`app/`, `src/`, `config/`, `scripts/`) | Phát hiện `0` khóa cứng (`[]`) | **ĐẠT** |
| Cấu hình `.gitignore` & `.env.example` | Đã loại trừ `.env`, `*.key`, `*.pem`, `database/*.db`, `models/**/*.pt` khỏi Git; `.env.example` chỉ chứa placeholder rỗng | **ĐẠT** |
| Quản lý đường dẫn động (`config/settings.py`) | Toàn bộ đường dẫn suy ra từ `BASE_DIR` (tương thích Windows/Linux), không hardcode đường dẫn máy cá nhân | **ĐẠT** |
| Kiểm tra 9 bảng SQLite thực tế (`C:\DoAn2_CHATBOT\database\mech_ai.db`) | Đầy đủ 9 bảng với FK/PK/CHECK/UNIQUE (`tools=37`, `tool_knowledge=37`, `model_experiments=15`) | **ĐẠT** |
| Xử lý tệp SQLite hỏng / lỗi cấu trúc | Hệ thống ném `sqlite3.DatabaseError` có kiểm soát (`caught=True`), không ghi đè dữ liệu giả | **ĐẠT** |

---

## 3. Lỗi phát hiện trong quá trình tích hợp & Cách khắc phục

1. **Xung đột OpenMP trên Windows giữa PyTorch và FAISS (`OMP: Error #15`)**: Khi chạy suy luận CNN trước rồi truy xuất FAISS trong cùng tiến trình, hai runtime OpenMP (`libiomp5md.dll` và `libomp140.x86_64.dll`) xung đột khiến tiến trình thoát đột ngột. **Khắc phục**: Bổ sung `os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')` ở đầu `config/settings.py` (được nạp trước cả PyTorch và FAISS).
2. **Mất kết nối LLM tại runtime (`src/chatbot/assistant.py`)**: Trước Giai đoạn 9, nếu có khóa API hoặc chọn Ollama nhưng mạng/server LLM bị ngắt lúc gọi `.generate()`, chatbot ném ngoại lệ chưa xử lý thay vì hạ cấp an toàn. **Khắc phục**: Bọc khối gọi `llm_client.generate` với chế độ `allow_fallback=True` mặc định để tự động chuyển về `ExtractiveGroundedLLMClient` kèm cảnh báo minh bạch cho người dùng (vẫn ném `RuntimeError` rõ ràng khi `allow_fallback=False`), đồng thời hiển thị nhãn dự phòng trên `app/pages_modules/page_chatbot.py`.
3. **Độ tương phản inline `<code>` trên Sidebar tối (`app/theme.py`)**: Phát hiện qua kiểm tra ảnh chụp trình duyệt thực tế (`http://localhost:8501`) rằng chữ sáng đè nền mặc định sáng của Streamlit làm mờ chỉ số trạng thái. **Khắc phục**: Ghi đè CSS cho `section[data-testid='stSidebar'] code` thành nền navy đậm kết hợp chữ xanh cyan `#7DD3FC` và kiểm chứng lại trên trình duyệt.
4. **Ngăn ngừa ngữ cảnh ảnh làm nhiễu truy vấn ngoài phạm vi (`src/chatbot/assistant.py`)**: Bổ sung `_should_bind_vision_to_query()` để chỉ ghép tên dụng cụ nhận diện vào câu truy vấn FAISS khi câu hỏi có dấu hiệu hỏi nối tiếp về dụng cụ đó, giữ vững tỷ lệ từ chối câu hỏi ngoài phạm vi 100%.
