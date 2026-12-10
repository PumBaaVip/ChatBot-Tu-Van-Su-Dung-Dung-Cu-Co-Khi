# Lộ trình phát triển dự án MECH AI

## 1. Cấu trúc gọn nhẹ theo chuẩn mô-đun & Pure ML (Đã hoàn thành)
- [x] Tái cấu trúc mã nguồn rõ ràng theo `frontend/`, `chatbot/`, `training/`, `data/`, `models/`, `database/`.
- [x] Loại bỏ hoàn toàn RAG/FAISS và OpenAI API khỏi ứng dụng.
- [x] Xây dựng mô hình ML phân loại 5 ý định tiếng Việt (`TF-IDF + LogisticRegression`) tại `training/` và lưu `models/intent_pipeline.joblib`.
- [x] Chuẩn hóa hơn 30 loại dụng cụ cơ khí (`data/tools.json`, `data/answers.json` phủ 36 mục từ 3 bộ dữ liệu).
- [x] Tích hợp `ModelRouter` tự động lựa chọn mô hình từ 15 checkpoint PyTorch CNN khi người dùng gửi ảnh.
- [x] Cho phép trò chuyện nhiều lượt nối tiếp về dụng cụ từ ảnh vừa nhận diện và lưu lịch sử bền vững vào SQLite.

## 2. Mở rộng dữ liệu & tối ưu tiếp theo
- [ ] Bổ sung thêm câu hỏi đa dạng vào `data/intents.csv` và chạy lại `python -m training.train` khi có thêm nhãn ý định mới.
- [ ] Nâng cấp nhận diện đa đối tượng (Object Detection) khi nhiều dụng cụ nằm chung trong một ảnh.
