"""
OCR AI - Ngrok Setup for Colab
Copy these cells vào notebook của bạn

=== CELL 1: Cài đặt ngrok ===
!pip install pyngrok -q

=== CELL 2: Cấu hình ngrok authtoken ===
from pyngrok import ngrok

# Đăng ký miễn phí tại https://dashboard.ngrok.com/get-started/your-authtoken
NGROK_AUTHTOKEN = "YOUR_NGROK_AUTHTOKEN"  # ← Thay bằng token của bạn

ngrok.set_auth_token(NGROK_AUTHTOKEN)

=== CELL 3: Tạo tunnel ===
from pyngrok import ngrok

# Create tunnel to Ollama
public_url = ngrok.connect(11434)

print("="*50)
print("🎉 OLLAMA IS NOW ACCESSIBLE!")
print("="*50)
print(f"\\n📡 Public URL: {public_url.public_url}")
print(f"\\n📋 Copy this to your local .env file:")
print(f"\\n   OLLAMA_HOST={public_url.public_url}")
print("\\n" + "="*50)

=== CELL 4: Keep Alive (optional) ===
import time
from IPython.display import clear_output

print("🔄 Keeping session alive...")
print(f"📡 Ollama URL: {public_url.public_url}")
print("\\n⚠️ Đừng tắt notebook này khi đang sử dụng!")

counter = 0
while True:
    counter += 1
    clear_output(wait=True)
    print(f"🔄 Session alive: {counter} minutes")
    print(f"📡 Ollama URL: {public_url.public_url}")
    print("\\n⚠️ Đừng tắt notebook này khi đang sử dụng!")
    time.sleep(60)
"""

# Đây là script helper để test ngrok locally
if __name__ == "__main__":
    print("Script này chứa code mẫu cho Colab notebook.")
    print("Copy các CELL ở trên vào notebook của bạn.")
