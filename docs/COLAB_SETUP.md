# VS Code + Google Colab Runtime Setup Guide

## 🎯 Mục tiêu
Chạy Ollama trên Colab GPU (miễn phí) và kết nối từ local app.

---

## 📋 Bước 1: Cài đặt VS Code Extension

1. Mở VS Code
2. Nhấn `Ctrl+Shift+X` (Extensions)
3. Tìm **"Google Colab"** 
4. Click **Install** (extension của Google)

![VS Code Colab Extension](https://kambale.dev/static/images/google-colab-extension.png)

---

## 📋 Bước 2: Mở Notebook

1. Mở file `notebookb746ff8b3a.ipynb` trong VS Code
2. Click **"Select Kernel"** (góc trên bên phải)
3. Chọn **"Select Another Kernel..."**
4. Chọn **"Colab"**
5. Đăng nhập Google Account
6. Chọn **"New Colab Server"** → **T4 GPU**

---

## 📋 Bước 3: Chạy Notebook

Chạy từng cell theo thứ tự:

### Cell 1: Kiểm tra GPU
```python
!nvidia-smi
```
→ Phải thấy Tesla T4 hoặc GPU tương tự

### Cell 2-3: Cài Ollama
```python
!curl -fsSL https://ollama.com/install.sh | sh
```

### Cell 4: Pull Models
```python
# VLM models for OCR extraction
!ollama pull qwen2.5vl:7b  # 7B params - better quality
!ollama pull minicpm-v

# Text-only model for normalization (important!)
!ollama pull qwen2.5:3b
```

### Cell 5: Setup ngrok
1. Đăng ký tại https://ngrok.com (miễn phí)
2. Lấy authtoken từ https://dashboard.ngrok.com/get-started/your-authtoken
3. Thay `YOUR_NGROK_AUTHTOKEN` trong notebook

### Cell 6: Expose URL
→ Bạn sẽ nhận được URL dạng: `https://xxxx.ngrok-free.app`

---

## 📋 Bước 4: Kết nối Local App

```bash
# Trên máy local
cd /home/dragons/Documents/Projects/OCR_AI

# Tạo file .env với URL từ ngrok
echo "OLLAMA_HOST=https://xxxx.ngrok-free.app" > .env

# Restart app
docker compose up -d app-service

# Test
curl http://localhost:8000/api/v1/health
```

---

## ⚠️ Lưu Ý Quan Trọng

1. **Giữ notebook chạy**: Cell "Keep Alive" phải đang chạy
2. **Session timeout**: Colab miễn phí ~12 giờ max
3. **Ngrok limit**: 40 connections/minute (free plan)
4. **GPU availability**: Đôi khi hết GPU miễn phí

---

## 🔧 Troubleshooting

### "GPU not available"
→ Thử disconnect và reconnect, chọn lại T4 GPU

### "Ngrok tunnel expired"
→ Restart cell expose ngrok

### "Connection refused"
→ Kiểm tra URL trong .env đúng chưa

---

## 📊 So Sánh Hiệu Năng

| Mode | Hardware | Speed |
|------|----------|-------|
| Local CPU | 32GB RAM | >5 min/page ❌ |
| Colab T4 | 16GB VRAM | 10-30 sec/page ✅ |
| RTX 3060 | 12GB VRAM | 5-15 sec/page ✅ |
