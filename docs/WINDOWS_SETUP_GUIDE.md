# OCR AI — Windows セットアップ＆操作ガイド

# OCR AI — Hướng dẫn Cài đặt & Vận hành trên Windows

---

## 📋 目次 / Mục lục

1. [前提条件 / Yêu cầu hệ thống](#1-前提条件--yêu-cầu-hệ-thống)
2. [ソフトウェアのインストール / Cài đặt phần mềm](#2-ソフトウェアのインストール--cài-đặt-phần-mềm)
3. [プロジェクトの取得 / Lấy mã nguồn dự án](#3-プロジェクトの取得--lấy-mã-nguồn-dự-án)
4. [環境変数の設定 / Cấu hình biến môi trường](#4-環境変数の設定--cấu-hình-biến-môi-trường)
5. [GPUサーバーの起動 / Khởi động GPU Server](#5-gpuサーバーの起動--khởi-động-gpu-server)
6. [AIモデルのインストール / Cài đặt AI Models](#6-aiモデルのインストール--cài-đặt-ai-models)
7. [アプリケーションの起動 / Khởi động Application](#7-アプリケーションの起動--khởi-động-application)
8. [PDF→JSON変換の実行 / Thực thi chuyển đổi PDF→JSON](#8-pdfjson変換の実行--thực-thi-chuyển-đổi-pdfjson)
9. [トラブルシューティング / Xử lý sự cố](#9-トラブルシューティング--xử-lý-sự-cố)

---

## 1. 前提条件 / Yêu cầu hệ thống

| 項目 / Hạng mục | 要件 / Yêu cầu |
|---|---|
| **OS** | Windows 10/11 (64-bit) |
| **RAM** | 最低 16GB、推奨 32GB |
| **GPU (推奨)** | NVIDIA RTX 3060+ (VRAM 8-12GB) |
| **ディスク** | 最低 30GB 空き容量 |
| **ネットワーク** | インターネット接続必須（モデルダウンロード） |

> [!IMPORTANT]
> **GPUがない場合**: CPUモードでも動作しますが、VLM処理は1ページあたり5分以上かかります。本番運用にはGPU推奨です。
>
> **Nếu không có GPU**: Hệ thống vẫn chạy được ở chế độ CPU, nhưng xử lý VLM sẽ mất hơn 5 phút/trang. Khuyến nghị dùng GPU cho môi trường production.

---

## 2. ソフトウェアのインストール / Cài đặt phần mềm

### 2.1 Docker Desktop のインストール

1. **ダウンロード**: [https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/) からインストーラーをダウンロード
2. **インストール**: `Docker Desktop Installer.exe` を実行
3. **WSL2 有効化**: インストール中に「Use WSL 2 instead of Hyper-V」を選択
4. **再起動**: PCを再起動

> [!NOTE]
> **WSL2が未インストールの場合**: Dockerインストーラーが自動的にWSL2の有効化を案内します。
> 指示に従って `wsl --install` を実行し、PCを再起動してください。

**確認コマンド** — PowerShell (管理者) を開いて:

```powershell
# Docker バージョン確認
docker --version
# 期待出力: Docker version 24.x.x

# Docker Compose バージョン確認
docker compose version
# 期待出力: Docker Compose version v2.x.x
```

### 2.2 NVIDIA GPU ドライバー（GPUがある場合のみ）

1. **最新ドライバー**: [https://www.nvidia.com/Download/index.aspx](https://www.nvidia.com/Download/index.aspx) からダウンロード＆インストール
2. **NVIDIA Container Toolkit** (WSL2内): Docker DesktopがWSL2モードなら自動対応

```powershell
# GPU認識確認
nvidia-smi
```

### 2.3 Git のインストール

1. **ダウンロード**: [https://git-scm.com/download/win](https://git-scm.com/download/win)
2. **インストール**: デフォルト設定でOK

```powershell
git --version
# 期待出力: git version 2.x.x
```

---

## 3. プロジェクトの取得 / Lấy mã nguồn dự án

PowerShell を開いて:

```powershell
# 適当なフォルダに移動 / Di chuyển đến thư mục phù hợp
cd C:\Projects

# プロジェクトをクローン / Clone dự án
git clone <repository-url> OCR_AI

# プロジェクトフォルダに移動 / Vào thư mục dự án
cd OCR_AI
```

> [!TIP]
> リポジトリURLは管理者に確認してください。
> Hãy xác nhận URL repository với quản trị viên.

---

## 4. 環境変数の設定 / Cấu hình biến môi trường

プロジェクトルートに `.env` ファイルを作成（または編集）:

```powershell
# .env ファイルを作成 / Tạo file .env
notepad .env
```

以下の内容を記入:

```env
# -----------------------------------------------
# 構成A: ローカルGPUサーバー (同一PC)
# Cấu hình A: GPU Server local (cùng PC)
# -----------------------------------------------
OLLAMA_HOST=http://localhost:11434

# -----------------------------------------------
# 構成B: リモートGPUサーバー (別PC)
# Cấu hình B: GPU Server remote (PC khác)
# -----------------------------------------------
# OLLAMA_HOST=http://192.168.1.100:11434

# -----------------------------------------------
# 構成C: ngrokトンネル (クラウドGPU)
# Cấu hình C: ngrok tunnel (Cloud GPU)
# -----------------------------------------------
# OLLAMA_HOST=https://your-url.ngrok-free.dev
```

> [!IMPORTANT]
> **使用したい構成のコメントアウトを解除してください。**
> 同時に1つの `OLLAMA_HOST` のみ有効にしてください。

---

## 5. GPUサーバーの起動 / Khởi động GPU Server

### 構成A: 同一PCにGPUがある場合 / GPU trên cùng PC

```powershell
# GPUサーバーを起動 / Khởi động GPU Server
docker compose -f docker-compose.gpu-server.yml up -d
```

**ステータス確認**:

```powershell
# コンテナ状態確認 / Kiểm tra trạng thái container
docker ps

# 期待出力 / Kết quả mong đợi:
# CONTAINER ID   IMAGE                    STATUS    NAMES
# xxxxxxxxxxxx   ollama/ollama:latest     Up ...    ollama-gpu
```

```powershell
# Ollama API テスト / Test Ollama API
curl http://localhost:11434/api/tags
```

---

### 構成B: 別PCにGPUサーバーがある場合 / GPU Server trên PC khác

GPUサーバーPC側で以下を実行:

```powershell
# docker-compose.gpu-server.yml をGPUサーバーにコピー
# GPUサーバーPCで実行:
docker compose -f docker-compose.gpu-server.yml up -d
```

クライアントPCから接続確認:

```powershell
# GPUサーバーIPを置き換え / Thay đổi IP theo server
curl http://192.168.1.100:11434/api/tags
```

> [!WARNING]
> **ファイアウォール**: GPUサーバー側でポート `11434` が開放されていることを確認してください。
>
> **Firewall**: Đảm bảo port `11434` đã được mở trên GPU Server.

---

## 6. AIモデルのインストール / Cài đặt AI Models

GPUサーバーが起動したら、AIモデルをダウンロード（初回のみ、合計約10GB）:

```powershell
# 全モデルのインストール / Cài đặt tất cả models
docker exec -it ollama-gpu ollama pull qwen3-vl:latest
docker exec -it ollama-gpu ollama pull qwen2.5:3b
docker exec -it ollama-gpu ollama pull deepseek-ocr:3b
```

**インストール確認**:

```powershell
# インストール済みモデル一覧 / Danh sách models đã cài
docker exec -it ollama-gpu ollama list
```

**期待出力 / Kết quả mong đợi**:

```
NAME                   ID            SIZE     MODIFIED
qwen3-vl:latest        xxxxxxxxxxxx  5.2 GB   ...
qwen2.5:3b             xxxxxxxxxxxx  1.9 GB   ...
deepseek-ocr:3b        xxxxxxxxxxxx  1.9 GB   ...
```

> [!NOTE]
> **ダウンロード時間**: インターネット速度により15-60分かかります。
> 途中で中断しても `ollama pull` を再実行すれば途中から再開されます。

---

## 7. アプリケーションの起動 / Khởi động Application

GPUサーバーが起動＆モデルインストール済みの状態で:

```powershell
# プロジェクトルートで実行 / Chạy tại thư mục gốc dự án
cd C:\Projects\OCR_AI

# アプリケーションサービスを起動 / Khởi động App Service
docker compose up -d
```

**起動確認 / Xác nhận khởi động**:

```powershell
# コンテナ状態確認 / Kiểm tra container
docker ps

# 期待出力: ocr-app コンテナが Up 状態
# CONTAINER ID   IMAGE        STATUS    PORTS                    NAMES
# xxxxxxxxxxxx   ocr_ai-...   Up ...    0.0.0.0:8000->8000/tcp   ocr-app
```

```powershell
# ヘルスチェック / Health check
curl http://localhost:8000/api/v1/health
```

**正常応答 / Response bình thường**:

```json
{"status": "healthy"}
```

---

## 8. PDF→JSON変換の実行 / Thực thi chuyển đổi PDF→JSON

### 8.1 見積書PDFの準備 / Chuẩn bị file PDF báo giá

処理したいPDFファイルを `samples` フォルダにコピー:

```powershell
# PDFファイルをsamplesフォルダにコピー
copy C:\Users\Username\Desktop\見積書.pdf C:\Projects\OCR_AI\samples\
```

### 8.2 Hybrid処理（推奨）/ Xử lý Hybrid (Khuyến nghị)

```powershell
# Hybrid処理（テキスト抽出 + AI補完）
curl -X POST "http://localhost:8000/api/v1/process/hybrid" ^
  -F "file=@samples/見積書.pdf"
```

### 8.3 VLM直接処理 / Xử lý VLM trực tiếp

```powershell
# Pattern1 — 見積書フォーマット（場所・品名・期間・単価）
curl -X POST "http://localhost:8000/api/v1/vlm/process/pattern1" ^
  -F "file=@samples/見積書.pdf"

# Generic — テーブル構造出力
curl -X POST "http://localhost:8000/api/v1/vlm/process/generic" ^
  -F "file=@samples/見積書.pdf"
```

### 8.4 出力例 / Ví dụ kết quả

**Hybrid処理の結果**:

```json
{
  "success": true,
  "data": {
    "supplier": "株式会社AAA名古屋支店",
    "items": [
      {
        "location": "DEF2号地",
        "product_name": "ハイオク",
        "period_from": "2025-05-01",
        "period_to": "2025-05-02",
        "unit_price": 145.1
      }
    ]
  },
  "extraction_method": "text_llm"
}
```

結果は自動的に `reports/` フォルダにもJSON形式で保存されます。

### 8.5 ブラウザから操作 / Thao tác từ trình duyệt

ブラウザで以下のURLを開くと、Swagger UIでAPIを操作できます:

```
http://localhost:8000/docs
```

Swagger UIでは:
1. エンドポイントを選択（例: `/api/v1/process/hybrid`）
2. 「Try it out」ボタンをクリック
3. 「Choose File」でPDFファイルを選択
4. 「Execute」ボタンをクリック
5. 結果がJSON形式で表示されます

---

## 9. トラブルシューティング / Xử lý sự cố

### ❌ Docker が起動しない / Docker không khởi động được

```powershell
# WSL2 の状態確認
wsl --status

# WSL2 を更新
wsl --update

# Docker Desktop を再起動
```

### ❌ Ollama に接続できない / Không kết nối được Ollama

```powershell
# Ollama コンテナのログ確認 / Kiểm tra log container
docker logs ollama-gpu

# コンテナを再起動 / Khởi động lại container
docker compose -f docker-compose.gpu-server.yml restart
```

### ❌ モデルが見つからない / Không tìm thấy model

```powershell
# モデル再インストール / Cài lại model
docker exec -it ollama-gpu ollama pull qwen3-vl:latest

# キャッシュをクリアして再Pull / Xóa cache và pull lại
docker exec -it ollama-gpu ollama rm qwen3-vl:latest
docker exec -it ollama-gpu ollama pull qwen3-vl:latest
```

### ❌ GPUが認識されない / GPU không được nhận diện

```powershell
# NVIDIA ドライバー確認
nvidia-smi

# Docker でGPUテスト
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

### ❌ 処理が遅い (CPU モード) / Xử lý chậm

| モード | 処理時間/ページ | 対処 |
|--------|-----------------|------|
| GPU | 5-15秒 ✅ | 正常 |
| CPU | 5分以上 ❌ | GPU環境への移行を推奨 |

---

## 📋 操作チートシート / Bảng tóm tắt lệnh

### 起動 / Khởi động

```powershell
# 1. GPUサーバー起動
docker compose -f docker-compose.gpu-server.yml up -d

# 2. アプリ起動
docker compose up -d

# 3. 動作確認
curl http://localhost:8000/api/v1/health
```

### 停止 / Dừng hệ thống

```powershell
# アプリ停止
docker compose down

# GPUサーバー停止
docker compose -f docker-compose.gpu-server.yml down
```

### PDF処理 / Xử lý PDF

```powershell
# Hybrid (推奨)
curl -X POST "http://localhost:8000/api/v1/process/hybrid" -F "file=@samples/見積書.pdf"

# VLM Pattern1
curl -X POST "http://localhost:8000/api/v1/vlm/process/pattern1" -F "file=@samples/見積書.pdf"

# VLM Generic
curl -X POST "http://localhost:8000/api/v1/vlm/process/generic" -F "file=@samples/見積書.pdf"
```

### ログ確認 / Kiểm tra log

```powershell
# アプリログ
docker logs -f ocr-app

# Ollamaログ
docker logs -f ollama-gpu
```
