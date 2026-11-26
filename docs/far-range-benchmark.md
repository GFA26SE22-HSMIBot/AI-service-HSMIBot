# Far-range Face + Fire benchmark (stationary robot)

Mục tiêu: robot **đứng yên**, tăng khả năng detect lửa / nhận diện mặt từ xa — **không** đổi kiến trúc MJPEG→AI→BE→FE, **không** tự hạ similarity/margin/FPS/alert policy production trước khi có số liệu.

## 1. Quality score (đã kiểm tra)

```
quality = 0.7 * sharpness + 0.3 * size_score
sharpness = min(1, LaplacianVar(crop) / 500)
size_score = min(1, min(w,h) / 160)
```

| Face size | size_score | Max quality nếu sharpness=1.0 |
|-----------|------------|-------------------------------|
| 40 px | 0.250 | **0.775** |
| 32 px | 0.200 | **0.760** |
| 24 px | 0.150 | **0.745** |

→ Với `min_quality=0.35`, mặt xa **thường fail vì blur (sharpness)**, không phải vì size_score. Log `face_debug` có `sharp=` / `size_s=` khi `LIVE_DEBUG=true`.

## 2. UNVERIFIED realtime vs cảnh báo

| Cơ chế | Mặc định | Hành vi |
|--------|----------|---------|
| `recognition.tracks` → FE overlay | luôn gửi | Hiện **CHƯA XÁC MINH / UNVERIFIED** |
| `LIVE_REPORT_UNVERIFIED` | **false** | Không tạo evidence/alert stranger từ UNVERIFIED |

**Giữ `LIVE_REPORT_UNVERIFIED=false`** khi benchmark far-range để không tăng cảnh báo sai. Overlay vẫn thấy UNVERIFIED.

## 3. Biến cấu hình (benchmark — không commit thay đổi production)

### Robot (`/etc/hsmibot-full/effects.env`)

```bash
# Livestream JPEG (default 75). Benchmark: 75 → 85 → 90 rồi robot-down/up.
HSMIBOT_STREAM_JPEG_QUALITY=75
```

### AI Face (env / compose override tạm)

```bash
MIN_FACE_SIZE=40          # thử 32, 24
MIN_QUALITY_SCORE=0.35    # thử 0.30, 0.25
DET_SIZE=640              # giữ = cạnh dài nguồn ~640×400
LIVE_DEBUG=true
# LIVE_REPORT_UNVERIFIED=false   # giữ false
# Không đổi LIVE_*_SIMILARITY / MARGIN / FPS / track TTL
```

### AI Fire

```bash
LIVE_FIRE_INPUT_SIZE=320                 # thử 480, 640
LIVE_FIRE_MODEL_FILENAME=fire_smoke_yolov8n_320.onnx
# Khi input≥480: dùng model 640
# LIVE_FIRE_MODEL_FILENAME=fire_smoke_yolov8n.onnx
LIVE_FIRE_CONFIDENCE_THRESHOLD=0         # 0 = dùng FIRE_CONFIDENCE_THRESHOLD (0.35)
# Thử riêng live: LIVE_FIRE_CONFIDENCE_THRESHOLD=0.30  (REST giữ 0.35)
LIVE_FIRE_FPS=1
LIVE_FIRE_CONFIRM_HITS=2                 # giữ
LIVE_DEBUG=true
```

## 4. Offline matrix (cùng bộ frame)

1. Capture frames từ livestream (cùng JPEG quality đang test), lưu vào một thư mục.
2. Chạy:

```bash
python scripts/benchmark_far_range.py \
  --frames ./captured_frames \
  --model-root /app \
  --out /tmp/hsmibot-far-bench \
  --face --fire
```

CSV: `face_far_range_matrix.csv`, `fire_far_range_matrix.csv`  
(có bbox size, det conf, quality/sharp/size_s, top_raw, infer_ms, cpu/rss).

Script cũ vẫn dùng được: `debug_face_offline.py`, `debug_fire_offline.py`.

## 5. Live distance checklist (1–5 m)

Mỗi khoảng cách, mỗi config thay **một** thông số so với baseline:

| Distance | Face detect | Correct name | Fire detect | Fire alert | Notes |
|----------|-------------|--------------|-------------|------------|-------|
| 1 m | | | | | |
| 2 m | | | | | |
| 3 m | | | | | |
| 4 m | | | | | |
| 5 m | | | | | |

Ghi thêm: false known, false fire, latency, VPS CPU/RAM từ `face_debug`/`fire_debug`.

### Thứ tự thử đề xuất

1. Baseline: face 40/0.35, fire 320/0.35, JPEG 75  
2. Face only: `MIN_FACE_SIZE=32` rồi `24`  
3. Face quality: `MIN_QUALITY_SCORE=0.30` rồi `0.25` (với size đã chọn)  
4. Fire only: input **640** + model 640 @ conf 0.35  
5. Fire conf: 0.30 → 0.25 (quan sát false positive đèn/nắng)  
6. JPEG 85 → 90 (restart effects / robot-up)  
7. Chốt config tối ưu **sau** bảng đo — mới áp production

## 6. Phân loại lỗi (để đọc log)

| Hiện tượng | Xem log | Nguyên nhân thường gặp |
|------------|---------|------------------------|
| Không box mặt | `drops=TOO_SMALL` hoặc `raw_kept=0` | SCRFD miss / min_face |
| Có box, không tên | `LOW_QUALITY` / `arcface=skip_*` / `AMBIGUOUS` | quality hoặc sim/margin |
| Sai tên | `sim=` / `margin=` | **không** hạ threshold trong phase này |
| Lửa overlay nhưng không alert | `drop=confirm_streak` / `evidence_cooldown` | policy (giữ nguyên) |
| Không box lửa | `top_raw` fire &lt; conf / input 320 | conf hoặc input size |

## 7. Production defaults (giữ nguyên cho đến khi có kết quả)

`MIN_FACE_SIZE=40`, `MIN_QUALITY_SCORE=0.35`, `DET_SIZE=640`,  
`LIVE_FIRE_INPUT_SIZE=320`, `FIRE_CONFIDENCE_THRESHOLD=0.35`,  
`LIVE_FIRE_CONFIDENCE_THRESHOLD=0`, JPEG **75**,  
similarity/margin/FPS/confirm/cooldown **không đổi**,  
`LIVE_REPORT_UNVERIFIED=false`.
