# DriverGuard — Developer Guide

Tài liệu hướng dẫn chi tiết dành cho Lập trình viên phát triển, cài đặt và mở rộng dự án **DriverGuard** (On-Device Driver Monitoring System).

---

## 1. Yêu cầu Môi trường & Phần cứng (Requirements)

### Phần cứng (Hardware)
* **CPU:** 2 Cores trở lên (MediaPipe & OpenCV được tối ưu chạy trực tiếp trên CPU, không bắt buộc GPU).
* **RAM:** Tối thiểu 4 GB (Khuyên dùng 8 GB).
* **Camera:** Built-in Webcam hoặc USB Camera 720p @ 30 FPS (Dành cho chế độ **Live CV**).

### Phần mềm (Software & Runtimes)
* **Python:** `3.10` – `3.12` (Khuyên dùng Python 3.11).
* **Node.js:** `18.0.0` trở lên (Dành cho Frontend React & Vite).
* **Trình quản lý gói (Tùy chọn):** [`uv`](https://github.com/astral-sh/uv) (Khuyên dùng để cài gói nhanh gấp 10x) hoặc `pip`.

---

## 2. Hướng dẫn Cài đặt Chuẩn xác (Setup Guide)

### Bước 1: Clone Repository
```bash
git clone https://github.com/namnt1204/DriverGuard.git
cd DriverGuard
```

### Bước 2: Khởi tạo Môi trường Ảo Python (Virtual Environment)

#### 🪟 Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### 🐧 Linux / 🍎 macOS (Bash/Zsh)
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

### Bước 3: Cài đặt Python Dependencies (Tùy chọn theo Mục đích)

Dự án phân chia 3 file `requirements` riêng biệt:

| File | Mục đích | Lệnh cài đặt |
|---|---|---|
| **`requirements.txt`** | Chạy cơ bản / Mode Simulation | `pip install -r requirements.txt` |
| **`requirements-cv.txt`** | **Đầy đủ (Bao gồm MediaPipe cho Live CV)** | `pip install -r requirements-cv.txt` |
| **`requirements-dev.txt`** | Chạy Unit Test (`pytest`, `httpx`) | `pip install -r requirements-dev.txt` |

*(Khuyên dùng gói đầy đủ cho Dev)*:
```bash
# Dùng pip tiêu chuẩn:
pip install -r requirements-cv.txt -r requirements-dev.txt

# Hoặc dùng uv (nhanh hơn):
uv pip install -r requirements-cv.txt -r requirements-dev.txt
```

---

### Bước 4: Cài đặt & Build Frontend (React)

```bash
cd frontend
npm install
npm run build
cd ..
```

---

## 3. Chế độ Chạy khi Phát triển (Development Workflow)

### Mode A: Production Single-Port (Khuyên dùng khi Demo)
Chạy cả Frontend và Backend chung một cổng `8000`:

1. Build frontend: `cd frontend && npm run build && cd ..`
2. Chạy Backend:
   ```bash
   python -m uvicorn backend.app.main:app --reload
   ```
3. Mở trình duyệt truy cập: **`http://127.0.0.1:8000`**

---

### Mode B: Full Dev Mode (Khi đang sửa code React)
Chạy Frontend và Backend ở 2 cổng riêng biệt:

* **Terminal 1 (Backend API):**
  ```bash
  python -m uvicorn backend.app.main:app --reload
  ```
* **Terminal 2 (Frontend Hot-Reload):**
  ```bash
  cd frontend
  npm run dev
  ```
* Truy cập giao diện Dev tại: **`http://localhost:5173`** *(Vite sẽ tự động proxy các lệnh `/api` sang port `8000`)*.

---

## 4. Chạy Kiểm thử (Testing)

Chạy bộ test suite tự động với `pytest`:

```bash
pytest
```
Các bài test chính bao gồm:
* `test_phase1.py`: Kiểm tra tính toàn vẹn của dữ liệu telemetry.
* `test_privacy.py`: Đảm bảo không có hình ảnh thô nào bị lưu xuống đĩa hoặc lọt ra ngoài Metadata.
* `test_presentation_mode.py`: Kiểm tra tính chính xác của các kịch bản Simulation.

---

## 5. Kiến trúc & Luồng hoạt động của Code (Architecture & Data Flow)

### Sơ đồ Luồng Dữ liệu (Data Flow)

```text
  [ Đầu vào: Webcam Live CV / Simulation ]
                     │
                     ▼
         1. QualityAgent (Chất lượng khung hình)
                     │
                     ▼
         2. VisionAgent & PhoneDetector (Bóc tách mắt, miệng, pose, phone)
                     │ 
       ─── RANH GIỚI BẢO MẬT (PRIVACY BOUNDARY) ───────────────
       (Khung hình thô DỪNG LẠI tại đây. Chỉ truyền Metadata con số)
                     │
                     ▼
         3. TemporalAgent (Tích lũy PERCLOS, độ dài nhắm mắt/ngáp)
                     │
                     ▼
         4. RiskAgent  ◄── CANSimulator (Vận tốc xe km/h)
       (Tính Risk Score 0–100 & Risk Level)
                     │
                     ▼
         5. MemoryAgent & AlertAgent (Fatigue Trend EWMA & Cảnh báo)
                     │
                     ▼
         6. EventBus (WebSocket) & SQLite Database (driverguard.db)
                     │
                     ▼
         7. React Dashboard (Hiển thị UI)
```

### Chi tiết vai trò của các Agent trong `edge/`

1. **`QualityAgent` (`edge/agents/quality_agent.py`):**
   Đánh giá độ sáng (`brightness`) và độ mờ (`blur`) của khung hình. Xuất ra trạng thái chất lượng `GOOD`, `PARTIAL`, hoặc `LOST`.
2. **`VisionAgent` (`edge/agents/vision_agent.py`):**
   Sử dụng MediaPipe FaceMesh (468 điểm) để tính:
   * `EAR` (Eye Aspect Ratio): Trạng thái mắt `OPEN`, `CLOSED`, `UNKNOWN`.
   * `MAR` (Mouth Aspect Ratio): Trạng thái miệng `NORMAL`, `YAWN`.
   * `Head Pose`: Độ nghiêng đầu 3 trục `Pitch` (cúi/ngửa), `Yaw` (xoay trái/phải), `Roll` (nghiêng vai).
3. **`PhoneDetector` (`edge/agents/phone_detector.py`):**
   Sử dụng mô hình YOLOv4-tiny để nhận diện điện thoại trên tay lái xe.
4. **`TemporalAgent` (`edge/agents/temporal_agent.py`):**
   Theo dõi tính liên tục theo thời gian: Phân biệt chớp mắt tự nhiên (200ms) với ngủ gật (>1.5s), tính chỉ số **PERCLOS** (tỷ lệ nhắm mắt trong 60 giây).
5. **`RiskAgent` (`edge/agents/risk_agent.py`):**
   Tổng hợp mệt mỏi + xao nhãng + vận tốc xe từ `CANSimulator`. Áp dụng nhân ngữ cảnh (VD: Cầm điện thoại ở 80 km/h sẽ có độ nguy hiểm cao hơn hẳn khi dừng xe 0 km/h).
6. **`MemoryAgent` & `AlertAgent` (`edge/agents/memory_agent.py`, `alert_agent.py`):**
   Tính toán xu hướng mệt mỏi theo thuật toán trọng số EWMA và phát cảnh báo âm thanh/visual khi Risk đạt mức `HIGH`.

