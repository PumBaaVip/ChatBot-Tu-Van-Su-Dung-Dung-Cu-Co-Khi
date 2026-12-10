# MECH AI – Chatbot Tư vấn & Nhận diện Hơn 30 Dụng cụ Cơ khí (Pure ML)

Ứng dụng chatbot tiếng Việt nhận diện **hơn 30 loại dụng cụ cơ khí** từ hình ảnh và trò chuyện hỏi-đáp tự động theo ý định câu hỏi, sử dụng hoàn toàn **Machine Learning** (không dùng RAG, FAISS hay LLM API trả phí):

- **Thị giác máy tính (Vision ML):** 15 mô hình Deep Learning đã huấn luyện trên 3 bộ dữ liệu độc lập × 5 kiến trúc CNN (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16`) kết hợp **Model Router** tự động chọn mô hình phù hợp nhất.
- **Phân loại ý định ngôn ngữ (NLP ML):** Pipeline `TF-IDF + LogisticRegression` huấn luyện trên `data/intents.csv` dự đoán 5 nhóm ý định (`cong_dung`, `cach_chon`, `huong_dan`, `bao_quan`, `an_toan`).
- **Kho tri thức & Lịch sử:** `data/tools.json` (`36` mục / `35` dụng cụ cơ khí + thiết bị xưởng), `data/answers.json` và SQLite `database/mech_ai.db`.
- **Giao diện Web:** Streamlit tối giản theo phong cách ChatGPT (lịch sử hội thoại bên trái, khung chat giữa, thanh nhập duy nhất kèm nút `(+)` gửi nhiều ảnh ở dưới).

---

## Chạy ứng dụng trên Windows

Sau khi clone, tải các gói mô hình và dữ liệu phù hợp từ [GitHub Releases](https://github.com/PumBaaVip/ChatBot-Tu-Van-Su-Dung-Dung-Cu-Co-Khi/releases) rồi giải nén vào thư mục gốc repository. Các gói ZIP đã chứa đường dẫn tương đối như `models/` và `data/`. Dataset 2 có trang nguồn riêng trên [Kaggle](https://www.kaggle.com/datasets/salmaneunus/mechanical-tools-dataset).

Bản clone mới có thể khởi tạo danh mục dụng cụ và thông tin mô hình từ cơ sở dữ liệu mẫu. Chạy lệnh sau tại thư mục gốc dự án.

```powershell
if (!(Test-Path database/mech_ai.db)) {
    Copy-Item database/mech_ai.seed database/mech_ai.db
}
```

```powershell
cd C:\DoAn2_CHATBOT
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Nếu muốn huấn luyện lại mô hình ML phân loại ý định từ `data/intents.csv`:

```powershell
.\.venv\Scripts\python.exe -m training.train
```

Mở trình duyệt tại [http://localhost:8501](http://localhost:8501).

---

## Mục lục cấu trúc dự án (Sắp xếp theo chuẩn mô-đun gọn nhẹ)

### Giao diện và khởi chạy
| File | Chức năng |
|---|---|
| [`streamlit_app.py`](streamlit_app.py) | Điểm khởi chạy web Streamlit, nạp SQLite, Intent ML, Model Router và truyền vào giao diện chat. |
| [`frontend/auth_view.py`](frontend/auth_view.py) | Trang Đăng nhập / Đăng ký tài khoản và khôi phục lịch sử hội thoại theo từng tài khoản. |
| [`frontend/chat_view.py`](frontend/chat_view.py) | Thanh lịch sử bên trái (đăng nhập/thoát, tạo mới, mở lại, đổi tên, xóa), khung chat, nút `(+)` gửi ảnh kèm câu hỏi. |
| [`frontend/theme.py`](frontend/theme.py) | Giao diện CSS phong cách ChatGPT và SVG logo MECH AI. |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Cấu hình máy chủ & giới hạn upload Streamlit. |

### Lõi xử lý Chatbot & ML (`chatbot/`)
| File | Chức năng |
|---|---|
| [`chatbot/config.py`](chatbot/config.py) | Đường dẫn thư mục gốc, dữ liệu, `models/`, ngưỡng nhận diện và SQLite DB. |
| [`chatbot/service.py`](chatbot/service.py) | `ChatService`: điều phối nhận diện ảnh CNN + dự đoán ý định ML + bộ nhớ dụng cụ & lưu SQLite. |
| [`chatbot/model_router.py`](chatbot/model_router.py) | `ModelRouter`: tự động quét 15 checkpoint PyTorch và chọn mô hình tốt nhất khớp nhóm dữ liệu. |
| [`chatbot/vision_predictor.py`](chatbot/vision_predictor.py) | Nạp checkpoint PyTorch, kiểm định ảnh và khóa chặt `class_mapping.json` theo từng dataset. |
| [`chatbot/intent_predictor.py`](chatbot/intent_predictor.py) | Dự đoán nhãn ý định từ pipeline `models/intent_pipeline.joblib`. |
| [`chatbot/tool_matcher.py`](chatbot/tool_matcher.py) | Khớp hơn 35 tên dụng cụ và bí danh tiếng Việt/Anh trong câu hỏi. |
| [`chatbot/text_normalizer.py`](chatbot/text_normalizer.py) | Chuẩn hóa chữ thường, dấu tiếng Việt và dấu câu. |
| [`chatbot/knowledge_repository.py`](chatbot/knowledge_repository.py) | Tra cứu tri thức có nguồn từ `data/tools.json` và `data/answers.json`. |
| [`chatbot/database.py`](chatbot/database.py) | Lưu và khôi phục lịch sử hội thoại, ảnh tải lên và kết quả nhận diện bằng SQLite. |

### Huấn luyện mô hình (`training/`)
| File | Chức năng |
|---|---|
| [`training/train.py`](training/train.py) | Huấn luyện & đánh giá mô hình ML ý định (`TF-IDF + LogisticRegression`), xuất `models/intent_pipeline.joblib`. |
| [`training/dataset.py`](training/dataset.py) | Đọc và kiểm tra `data/intents.csv`. |
| [`training/pipeline.py`](training/pipeline.py) | Định nghĩa pipeline `TfidfVectorizer(char_wb)` + `LogisticRegression`. |
| [`training/evaluate.py`](training/evaluate.py) | In Classification Report, Macro-F1 và Confusion Matrix. |
| `training/vision/` | Các module tiền xử lý ảnh, 5 kiến trúc CNN (`ResNet50`, `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `VGG16`) và nhãn tiếng Việt. |

### Dữ liệu, mô hình và kết quả
| Thư mục / File | Chức năng |
|---|---|
| `data/tools.json`, `data/answers.json`, `data/intents.csv` | Danh mục hơn 35 dụng cụ, câu trả lời 5 ý định có nguồn và tập câu huấn luyện Intent ML. |
| `data/raw/`, `data/processed/`, `data/splits/` | 3 bộ dữ liệu hình ảnh (đặt tên thư mục tiếng Việt theo `data/processed/DANH_MUC_BO_DU_LIEU.md`) và manifest chia tập. |
| `models/intent_pipeline.joblib` | Pipeline phân loại ý định tiếng Việt sau khi huấn luyện. |
| `models/dataset_{1,2,3}/` | 15 checkpoint PyTorch đã huấn luyện hoàn chỉnh cùng `class_mapping.json` riêng từng dataset. |
| `database/mech_ai.db` | Cơ sở dữ liệu SQLite lưu toàn bộ lịch sử trò chuyện và ảnh nhận diện. |
| `results/`, `docs/`, `tests/` | Kết quả đánh giá 15 mô hình, báo cáo đồ án và bộ kiểm thử tự động `pytest`. |

Xem thêm [PROJECT.md](PROJECT.md) để nắm chi tiết luồng xử lý và [ROADMAP.md](ROADMAP.md) cho các mốc hoàn thành.
