# Bắt Đầu
## 1.Cài Đặt Thư viện cần thiết
- python -m venv .venv
- .venv\Scripts\activate
- pip install -r requirements.txt
- ollama pull qwen2.5:3b (theo máy)
## 2.Chạy thử
- uvicorn main:app --host 0.0.0.0 --port 8000
