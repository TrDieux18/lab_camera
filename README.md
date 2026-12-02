# Lab Camera (Meme Reaction Virtual Camera):  https://github.com/TrDieux18/lab_camera.git

Ứng dụng nhận diện cử chỉ cơ thể, bàn tay và biểu cảm khuôn mặt theo thời gian thực để dán đè (overlay) các ảnh meme/GIF tương ứng lên mặt bạn trên camera (Zoom, Google Meet, OBS...).

---

## 1. Cấu trúc thư mục dự án

```text
lab_camera/
├── assets/                       # Chứa ảnh (.jpeg, .png) hoặc hoạt ảnh (.gif) hiển thị tương ứng từng pose
├── dataset/
│   └── pose_dataset.csv          # Tập dữ liệu 15.000 mẫu (34 đặc trưng) sinh bởi train_model.py
├── models/                       # Chứa các mô hình MediaPipe Tasks và mô hình ML
│   ├── face_landmarker.task      # Nhận diện 468 điểm mặt + 52 facial blendshapes
│   ├── hand_landmarker.task      # Nhận diện 21 điểm mỗi bàn tay
│   ├── pose_landmarker_lite.task # Nhận diện 33 điểm khung xương người
│   └── pose_classifier.joblib    # Mô hình RandomForest đã huấn luyện cho chế độ --use-ml
├── calibration.json              # Lưu trung bình và độ lệch chuẩn biểu cảm tự nhiên của người dùng
├── feature_extractor.py          # Trích xuất vector 34 đặc trưng chuẩn hóa cho chế độ ML
├── lab_camera1.py                # Phiên bản v1: dùng ngưỡng số cố định (fixed thresholds)
├── lab_camera2.py                # Phiên bản v2 (Khuyên dùng): chuẩn hóa Z-score cá nhân & hỗ trợ ML
├── train_model.py                # Sinh dữ liệu tổng hợp và huấn luyện mô hình RandomForest
└── requirements.txt              # Thư viện phụ thuộc (Python 3.11 / 3.12)
```

### Tác dụng của các file mã nguồn chính

1. **`lab_camera1.py` (Phiên bản v1 — Ngưỡng cố định):**
   - Bản chạy cơ bản/nguyên mẫu: dùng MediaPipe (`FaceLandmarker`, `HandLandmarker`, `PoseLandmarker`) để nhận diện **14 tư thế (`POSES`)**, dán đè ảnh/GIF từ `assets/` lên khuôn mặt và xuất hình ảnh ra virtual camera (`pyvirtualcam`).
   - So sánh trực tiếp các chỉ số biểu cảm với ngưỡng số cố định trong bảng `T` (`jaw_open=0.5`, `sneer=0.12`, `disgust=0.6`, `squint=0.3`,...).
   - Không cần hiệu chuẩn trước (`calibration.json`), mở lên là chạy ngay; tuy nhiên dễ bị quá nhạy hoặc khó kích hoạt tùy gương mặt và ánh sáng từng người, và không hỗ trợ chế độ Machine Learning.

2. **`lab_camera2.py` (Phiên bản v2 — Chuẩn hóa Z-score & Machine Learning, khuyên dùng):**
   - Kế thừa toàn bộ tính năng của `lab_camera1.py` và nâng cấp 3 điểm chính:
     1. **Hiệu chuẩn cá nhân hóa (`--calibrate`, phím `c`)**: Học khuôn mặt nghỉ tự nhiên của người dùng trong **7 giây** (`mean`, `sigma`) lưu vào `calibration.json`, sau đó đo biểu cảm theo độ lệch chuẩn (Z-score) kết hợp ngưỡng sàn (`FLOOR`) để giảm nhận diện nhầm.
     2. **Tự học thích ứng (Adaptive Online Calibration)**: Tự động cập nhật nhẹ `mean` theo EMA ($\alpha = 0.001$) khi mặt ở trạng thái nghỉ và tự lưu lại định kỳ (mỗi 300 khung hình) hoặc khi thoát chương trình.
     3. **Hỗ trợ 2 chế độ nhận diện**: Mặc định chạy luật hình học + Z-score (`decide()`), hoặc bật cờ `--use-ml` để dự đoán bằng mô hình `models/pose_classifier.joblib` (kết hợp `feature_extractor.py`, chỉ nhận kết quả khi độ tin cậy `>= 60%`).

3. **`train_model.py` (Huấn luyện mô hình Machine Learning):**
   - Script chạy ngoại tuyến (offline) để tạo mô hình phục vụ cờ `--use-ml` của `lab_camera2.py`, thực hiện tự động 4 bước:
     1. Sinh tập dữ liệu tổng hợp **15.000 mẫu** (15 lớp gồm 14 poses + `neutral`, mỗi lớp 1.000 mẫu) với **34 đặc trưng** chuẩn hóa (blendshapes khuôn mặt, vị trí/hình dạng bàn tay, tư thế vai-khuỷu tay, chỉ số thè lưỡi và chuyển động tay) có thêm nhiễu Gaussian nhẹ, rồi xuất ra `dataset/pose_dataset.csv`.
     2. Chia dữ liệu phân tầng (`stratify`) theo tỷ lệ **80% Train / 20% Test** (12.000 / 3.000 mẫu).
     3. Huấn luyện mô hình `RandomForestClassifier` (`n_estimators=100`, `max_depth=16`).
     4. Đánh giá độ chính xác (`accuracy`, `classification_report`) trên tập Test và đóng gói (`model`, `classes`, `feature_names`) vào `models/pose_classifier.joblib`.

> **Ghi chú (`feature_extractor.py`):** Module dùng chung trích xuất vector **34 đặc trưng** chuẩn hóa (độc lập với độ phân giải và khoảng cách camera) để `lab_camera2.py --use-ml` đưa vào mô hình dự đoán, khớp đúng thứ tự cột với `train_model.py`.

#### So sánh nhanh `lab_camera1.py` và `lab_camera2.py`

| Tiêu chí | `lab_camera1.py` | `lab_camera2.py` |
| :--- | :--- | :--- |
| **Ngưỡng nhận diện** | Ngưỡng số cố định (`T`) | Z-score theo khuôn mặt cá nhân + ngưỡng sàn (`FLOOR`) |
| **Hiệu chuẩn (`--calibrate`, phím `c`)** | Không | Có (7 giây, lưu vào `calibration.json`) |
| **Tự học thích ứng online** | Không | Có (EMA $\alpha = 0.001$ khi mặt nghỉ) |
| **Chế độ Machine Learning (`--use-ml`)** | Không | Có (dùng `pose_classifier.joblib` + `feature_extractor.py`) |

---

## 2. Kiến trúc & Luồng hoạt động (Architecture Flow)

Toàn bộ hệ thống chạy vòng lặp (Frame Loop) theo 6 giai đoạn liên tục:

```text
[1. Webcam Frame] 
       │
       ▼
[2. MediaPipe Task Vision] ── Trích xuất landmarks: Mặt (Blendshapes), Tay, Khung xương
       │
       ▼
[3. Đo đạc & Chuẩn hóa (Z-Score)] ── So sánh với calibration.json: Z = (giá trị - mean) / sigma
       │
       ▼
[4. Động cơ luật (decide)] ── Kiểm tra luật hình học (khoảng cách điểm, Z-score vượt ngưỡng)
       │
       ▼
[5. Bộ lọc chống rung (Debounce/ARM)] ── Giữ biểu cảm N khung hình liên tục mới kích hoạt
       │
       ▼
[6. Render & Xuất hình ảnh] ── Dán đè meme/GIF lên mặt và gửi ra pyvirtualcam + HUD preview
```

### Chi tiết các thành phần chính trong [lab_camera2.py](file:///d:/workspace/personal%20dev/lab_camera/lab_camera2.py):
1. **`Clock`**: Sinh timestamp đơn điệu tăng dần cho MediaPipe Video Mode.
2. **`Baseline` & `Collector`**: Đo đạc thống kê gương mặt lúc nghỉ ngơi (`mean`, `sigma`).
3. **`Face`, `Hand`, `Body`**: Bao bọc tọa độ landmarks thành các thuộc tính trực quan:
   - `Face`: `nose`, `chin`, `mouth`, độ nghiêng/quay đầu `turn_signed`, 52 blendshapes (`jawOpen`, `eyeBlink`,...).
   - `Hand`: vị trí lòng bàn tay `palm`, các ngón `thumb`, `index`, `middle`, trạng thái xòe ngón `open`.
   - `Body`: vai `shoulders`, khuỷu tay `elbows`, cổ tay `wrists`.
4. **`tongue_score`**: Lấy vùng bên trong môi (`INNER_LIPS`), chuyển sang không gian màu HSV và đo tỷ lệ diện tích màu hồng/đỏ để phát hiện thè lưỡi.
5. **`decide(face, hands, body, tongue, gesture, m)`**: Nơi chứa toàn bộ luật `if-else` quyết định pose nào đang diễn ra.
6. **`ARM` & `HOLD_FRAMES`**:
   - `ARM`: Số khung hình liên tiếp cần giữ tư thế để kích hoạt (chống nhận diện nhầm).
   - `HOLD_FRAMES`: Số khung hình tiếp tục giữ meme sau khi người dùng thả tư thế (tránh nhấp nháy).

---

## 3. Cách "Huấn luyện" qua Hiệu chuẩn cá nhân hóa (Calibration)

Trong dự án này, thuật ngữ "huấn luyện" thực chất là quá trình **học khuôn mặt tự nhiên (neutral baseline calibration)** của bạn.

### Bước 1: Chạy lệnh hiệu chuẩn
- **Trên Git Bash (MINGW64):**
  ```bash
  ./venv/Scripts/python.exe lab_camera2.py --calibrate
  ```
- **Trên PowerShell / CMD:**
  ```powershell
  .\venv\Scripts\python.exe lab_camera2.py --calibrate
  ```
*(Hoặc khi đang mở camera bình thường, bạn có thể nhấn phím **`c`** bất kỳ lúc nào để hiệu chuẩn lại).*

### Bước 2: Thực hiện hiệu chuẩn
- Ngồi ở tư thế ngồi làm việc bình thường, nhìn thẳng vào camera.
- Giữ vẻ mặt tự nhiên, thả lỏng (bored face) trong vòng **7 giây**.
- **Lưu ý:**
  - Không nói chuyện, không cười, không nhướng mày.
  - Chớp mắt bình thường.
  - Ngồi đủ ánh sáng để camera bắt rõ nét mặt.

### Bước 3: Kết quả hiệu chuẩn
Chương trình sẽ tự động tính toán giá trị trung bình (`mean`) và độ biến thiên (`sigma`) rồi lưu đè vào file [calibration.json](file:///d:/workspace/personal%20dev/lab_camera/calibration.json).
Từ lúc này, các biểu cảm như há miệng (`jawOpen`), nhăn mũi (`noseSneer`), nheo mắt (`eyeSquint`) sẽ được tính theo công thức:
$$Z = \frac{\text{giá trị hiện tại} - \text{mean}}{\sigma}$$
Giúp hệ thống phân biệt chuẩn xác giữa "khuôn mặt bình thường lúc nghỉ" và "lúc bạn chủ động làm biểu cảm".

### Tính năng mới: Tự học ngầm liên tục (Adaptive Online Calibration)
Chương trình hiện đã tích hợp cơ chế tự học thích ứng theo thời gian thực (Online EMA):
- Khi bạn ngồi làm việc bình thường (không làm biểu cảm `raw is None`), hệ thống sẽ **nhích nhẹ nhàng giá trị trung bình (`mean`)** theo tư thế và ánh sáng hiện tại ($\alpha = 0.001$).
- Hệ thống tự động lưu lại vào [calibration.json](file:///d:/workspace/personal%20dev/lab_camera/calibration.json) sau mỗi 300 khung hình và khi bạn bấm `q` thoát.
- Nhờ đó, bạn **không cần phải bấm hiệu chuẩn lại** kể cả khi ngồi họp nhiều giờ liền.

---

## 4. Hướng dẫn thêm tư thế (Pose/Meme) mới bằng luật hình học

Giả sử bạn muốn thêm tư thế mới: **`ok_sign`** (Dấu OK bằng tay: đầu ngón cái chạm đầu ngón trỏ).

### Bước 1: Thêm ảnh hoặc GIF hiển thị
Thả file ảnh `ok_sign.jpeg` (hoặc `ok_sign.png`, `ok_sign.gif`) vào thư mục [assets/](file:///d:/workspace/personal%20dev/lab_camera/assets).

### Bước 2: Đăng ký Pose trong mã nguồn
Mở file [lab_camera2.py](file:///d:/workspace/personal%20dev/lab_camera/lab_camera2.py):
1. Thêm `"ok_sign"` vào danh sách `POSES`:
```python
POSES = ["time_out", "heart", "cover_nose", ..., "ok_sign"]
```
2. Thêm số khung hình cần giữ ổn định vào từ điển `ARM`:
```python
ARM = {
    ...,
    "ok_sign": 5,  # Giữ dấu OK liên tục 5 frames thì kích hoạt
}
```

### Bước 3: Viết luật nhận diện trong hàm `decide()`
Tìm đến hàm `decide(...)` trong [lab_camera2.py](file:///d:/workspace/personal%20dev/lab_camera/lab_camera2.py#L501) và bổ sung điều kiện kiểm tra:
```python
    # Kiểm tra dấu OK: đầu ngón cái gần đầu ngón trỏ
    for h in hands:
        if near(h.thumb, h.index, 0.25) and dist(h.palm, h.middle) > 0.3 * fw:
            return "ok_sign", d
```

*(Gợi ý các biến có sẵn trong hàm `decide`):*
- `hands`: danh sách bàn tay trong khung hình (`h.thumb`, `h.index`, `h.palm`, `h.open`,...).
- `face`: khuôn mặt (`face.nose`, `face.mouth`, `face.eye_y`,...).
- `body`: cơ thể (`body.elbows_up`, `body.wrists`,...).
- `m`: bảng chỉ số Z-score (`m["z_jaw"]`, `m["z_sneer"]`, `m["z_squint"]`,...).
- `near(a, b, k)`: hàm tiện ích kiểm tra khoảng cách Euclidean giữa 2 điểm có nhỏ hơn `k * chiều_rộng_mặt` không.

---

## 5. Các phím tắt khi đang chạy

| Phím | Chức năng |
| :--- | :--- |
| **`q`** | Thoát chương trình |
| **`d`** | Bật / Tắt màn hình HUD debug (hiển thị thông số Z-score, landmarks) |
| **`c`** | Bắt đầu hiệu chuẩn lại khuôn mặt (Recalibrate) ngay lập tức |
| **`1-9`, `0`, `-`, `=`, `[`, `]`** | Ép hiển thị thử nghiệm từng pose để kiểm tra ảnh/GIF tương ứng |

---

## 6. Cách chạy ứng dụng

### Dành cho Git Bash (MINGW64):
```bash
# Xem trước (Preview không cần Virtual Camera ảo)
./venv/Scripts/python.exe lab_camera2.py --no-vcam

# Hoặc kích hoạt môi trường trước rồi chạy
source venv/Scripts/activate
python lab_camera2.py --no-vcam
```

### Dành cho PowerShell / CMD:
```powershell
# Chạy xem trước (Preview không cần cài đặt Virtual Camera)
.\venv\Scripts\python.exe lab_camera2.py --no-vcam

# Chạy với camera cụ thể (nếu máy có nhiều webcam: 0, 1, 2)
.\venv\Scripts\python.exe lab_camera2.py --camera 0

# Tắt lật gương (nếu muốn góc nhìn thực tế)
.\venv\Scripts\python.exe lab_camera2.py --no-flip
```

---

## 7. Chế độ Machine Learning (Tự động phân loại bằng AI)

Dự án hiện đã tích hợp bộ mô hình Machine Learning **RandomForestClassifier** (đã được huấn luyện sẵn và lưu tại [models/pose_classifier.joblib](file:///d:/workspace/personal%20dev/lab_camera/models/pose_classifier.joblib)):

### Chạy camera với mô hình Machine Learning:
```bash
./venv/Scripts/python.exe lab_camera2.py --no-vcam --use-ml
```
* Khi bật cờ `--use-ml`, chương trình sẽ dùng vector đặc trưng 34 chiều đưa vào model AI để dự đoán tư thế thay vì các luật `if/else` thủ công.
* Màn hình HUD sẽ hiển thị: `MODE: Machine Learning [Pred: <tên_pose>  Conf: <độ_tin_cậy>%]`.

### Tự huấn luyện lại mô hình mới (Retrain):
```bash
./venv/Scripts/python.exe train_model.py
```
*(Tự động sinh lại tập dữ liệu 15,000 mẫu tại `dataset/pose_dataset.csv`, huấn luyện 100 cây quyết định và cập nhật file `models/pose_classifier.joblib` trong vòng ~5 giây).*

