# Đọc hoá đơn tiếng Việt với PaddleOCR

| Cách dùng | Dành cho | Chạy ở |
|---|---|---|
| **Web (Gradio)** | Người dùng muốn kéo thả ảnh và xem kết quả | http://127.0.0.1:7860 |
| **API (FastAPI)** | Chương trình khác gửi ảnh lên và nhận JSON | http://127.0.0.1:8000 |

---

## 1. Cần chuẩn bị
- [uv](https://docs.astral.sh/uv/getting-started/installation/), công cụ quản lý Python và thư viện:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

## 2. Cài đặt

```bash
git clone https://github.com/thienvule2707/Capstone-Deep-Learning.git
cd Capstone-Deep-Learning
uv sync
```

`uv sync` tạo môi trường ảo `.venv` và cài đúng phiên bản thư viện ghi trong `uv.lock` (PaddlePaddle, PaddleOCR, Gradio, FastAPI…). Mọi lệnh bên dưới đều chạy bằng `uv run …` nên không cần tự kích hoạt `.venv`.

## 3. Web demo (Gradio)

```bash
uv run python web/app.py
```

## 4. API (FastAPI)

```bash
uv run uvicorn api.api:app --port 8000
```
### Lỗi có thể gặp

| Mã | Khi nào |
|---|---|
| `400` | File gửi lên không phải ảnh, hoặc ảnh bị hỏng |
| `413` | Ảnh lớn hơn 10 MB |
| `422` | Thiếu trường `file` trong request |

API xử lý **mỗi lần một ảnh** (khoảng 3–9 giây/ảnh trên CPU). Nếu nhiều người gửi cùng lúc, các ảnh sẽ xếp hàng chờ.

## 5. Cấu trúc thư mục

```
├── receipt_ocr/           Code dùng chung cho notebook, web, API
│   ├── dataset.py         Tải, làm sạch, chia train/validation/test
│   ├── ocr.py             Tải model, cắt khung, đọc chữ, gom hàng
│   └── scoring.py         Chấm điểm detection và recognition
├── notebooks/
│   └── receipt_ocr.ipynb  Thử nghiệm và chấm điểm
├── web/app.py             Web demo Gradio
├── api/api.py             API FastAPI
├── tests/                 Test bằng pytest
├── data/bills/            Dữ liệu sau khi tải (tạo ở bước 3)
├── pyproject.toml         Danh sách thư viện
└── uv.lock                Phiên bản chính xác của từng thư viện
```