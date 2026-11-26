# Báo cáo: Chẩn đoán & khung tối ưu Detect/Nhận diện từ xa (HSMIBot)

| Mục | Nội dung |
|-----|----------|
| Ngày | 2026-11-24 |
| Phạm vi | Robot đứng yên — Face Detection, Face Recognition, Fire Detection |
| Kiến trúc giữ nguyên | MJPEG → Tailscale → LatestFrameBuffer → AI Service → BE → FE |
| Ràng buộc | Không tự đổi ngưỡng production / similarity / margin / FPS / alert policy trước khi có benchmark |

---

## 1. Tóm tắt điều hành

Hệ thống **không có trần khoảng cách theo mét**. Giới hạn thực tế đến từ:

1. **Face:** `min_face_size=40px` → loại mặt nhỏ trước ArcFace; `min_quality=0.35` (chủ yếu do **độ nét**, không phải size); similarity/margin giữ nguyên.
2. **Fire:** live letterbox **320** + conf **0.35** → lửa nhỏ bị thu nhỏ thêm ~2× so với ảnh gốc; confirm 2 frame + cooldown 60s.
3. **Nguồn ảnh:** ~640×400, JPEG quality **75**, ~15 FPS nguồn; AI sample ~1 FPS.

Đã dựng **khung cấu hình + debug + script benchmark offline/live** để đo từng thông số. **Chưa chốt** thay production — chờ CSV offline và bảng đo 1–5 m.

---

## 2. Pipeline hiện tại (đã xác nhận từ code)

```
Aurora930 RGB (~640×400, ~15 FPS)
  → MJPEG :8081 JPEG q=75 (Tailscale)
  → AI LatestFrameBuffer (1 JPEG mới nhất, Face+Fire chung)
       ├─ Face: SCRFD det=640 → filter size/quality → Tracker → ArcFace → gallery
       └─ Fire: YOLO letterbox 320 → conf/NMS → confirm/cooldown → ingest
  → BE gateway (tracks + events) → STOMP → FE overlay / Nhật ký sự cố
```

| Lớp | Face | Fire |
|-----|------|------|
| Sample FPS | 1 (idle 0.7) | 1 |
| Model input | SCRFD 640 | YOLO live **320** |
| Ngưỡng chính | min_face **40**, quality **0.35** | conf **0.35**, IoU 0.45 |
| Match / alert | known sim≥0.45, margin≥0.08; unknown≤0.25 | chỉ label `fire`; confirm=2; evidence 60s |
| Overlay | KNOWN / VISITOR / UNKNOWN / **UNVERIFIED** | LỬA / KHÓI |
| Alert stranger/fire | UNKNOWN cần confirm policy; UNVERIFIED **không** ingest (mặc định) | FIRE_DETECTED + BE cooldown ~120s |

---

## 3. Phân loại “thấy trên livestream nhưng AI miss”

| Trường hợp | Nguyên nhân có thể (code) | Trạng thái |
|------------|---------------------------|------------|
| Không detect mặt | SCRFD miss / `TOO_SMALL` (&lt;40px) | **Đã xác nhận** filter; miss SCRFD cần đo live |
| Detect nhưng không nhận diện | `LOW_QUALITY`, queue ArcFace drop, `AMBIGUOUS` | **Đã xác nhận** |
| Nhận diện sai / không ra tên | sim/margin không đạt | **Đã xác nhận**; **không** hạ threshold phase này |
| Người lạ không cảnh báo | Policy UNKNOWN (hits/stable/confirm) | **Đã xác nhận** (đúng thiết kế) |
| Không box lửa | Input 320 + conf 0.35 | **Nghi ngờ mạnh** |
| Có box lửa, không sự cố | confirm_streak / evidence_cooldown / chỉ smoke | **Đã xác nhận** |
| FE “nuốt” detect | — | **Bác bỏ** (FE không lọc conf) |

---

## 4. Phân tích Quality Score (đã kiểm tra công thức)

```
quality = 0.7 × sharpness + 0.3 × size_score
sharpness = min(1, LaplacianVar(crop) / 500)
size_score = min(1, min(w,h) / 160)
```

| Cạnh mặt | size_score | Quality tối đa nếu sharpness = 1 |
|----------|------------|----------------------------------|
| 40 px | 0.250 | 0.775 |
| 32 px | 0.200 | 0.760 |
| 24 px | 0.150 | 0.745 |

**Kết luận:** Với ngưỡng 0.35, mặt xa thường bị loại vì **mờ (sharpness thấp)**, không phải vì thành phần size. Log `face_debug` ghi `sharp=` / `size_s=` khi `LIVE_DEBUG=true`.

Ước lượng hình học (cùng camera/góc): 40→32→24 px ≈ tầm xa tương đối **1× → 1.25× → 1.67×** — chỉ là trần pixel, **không** đảm bảo ArcFace vẫn đúng tên.

---

## 5. UNVERIFIED realtime vs cảnh báo

| Cơ chế | Mặc định | Kết luận |
|--------|----------|----------|
| Overlay `recognition.tracks` | Luôn gửi track UNVERIFIED | **Đã bật hiển thị** (CHƯA XÁC MINH) |
| `LIVE_REPORT_UNVERIFIED` | **false** | **Không** tạo cảnh báo/evidence stranger từ UNVERIFIED |

Giữ `false` trong benchmark để không tăng false alert.

---

## 6. Việc đã triển khai (instrumentation & benchmark)

### 6.1 Cấu hình có thể đổi tạm (env) — default production giữ nguyên

| Biến | Production | Benchmark |
|------|------------|-----------|
| `MIN_FACE_SIZE` | 40 | 40 / 32 / 24 |
| `MIN_QUALITY_SCORE` | 0.35 | 0.35 / 0.30 / 0.25 |
| `DET_SIZE` | 640 | 640 (giữ = cạnh dài nguồn) |
| `LIVE_FIRE_INPUT_SIZE` | 320 | 320 / 480 / 640 |
| `LIVE_FIRE_MODEL_FILENAME` | `*_320.onnx` | `*_320` hoặc `fire_smoke_yolov8n.onnx` khi ≥480 |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | 0 (= REST 0.35) | 0.35 / 0.30 / 0.25 (chỉ live) |
| `HSMIBOT_STREAM_JPEG_QUALITY` | 75 | 75 / 85 / 90 |
| Similarity / margin / FPS / confirm / cooldown | Giữ | **Không đổi** |
| `LIVE_REPORT_UNVERIFIED` | false | **Giữ false** |

### 6.2 Debug log (khi `LIVE_DEBUG=true`)

- **Face:** frame_id, FPS, size frame, det_size, min_face, min_q, size/det/q/sharp/size_s, drops, sim/margin, lý do skip ArcFace, CPU%, RSS MB, threads.
- **Fire:** frame_id, FPS, input, conf, raw/after_conf/NMS, top_raw, dets, streak, drop reason, BE status, infer_ms, CPU%, RSS MB.

### 6.3 Script & tài liệu

| File | Vai trò |
|------|---------|
| `scripts/benchmark_far_range.py` | Matrix Face + Fire trên cùng bộ frame → CSV |
| `scripts/debug_face_offline.py` / `debug_fire_offline.py` | A/B chi tiết hơn |
| `docs/far-range-benchmark.md` | Hướng dẫn chạy thử |
| `docs/debug-fire-face-pipeline-report.md` | Báo cáo pipeline trước đó |
| Robot `mjpeg_stream.py` | `HSMIBOT_STREAM_JPEG_QUALITY` |

**Kiểm thử tự động:** 154 tests AI passed; production defaults được khóa bằng `tests/test_far_range_config.py`.

---

## 7. Production đã áp dụng (2026-11-24)

Theo quyết định vận hành (không chờ benchmark offline), production hiện tại:

| Thành phần | Giá trị |
|------------|---------|
| JPEG livestream | **90** (`HSMIBOT_STREAM_JPEG_QUALITY` trên Pi) |
| `MIN_FACE_SIZE` / `MIN_QUALITY_SCORE` | **24** / **0.25** |
| `DET_SIZE` | **640** (đã gỡ override 320 trên VPS) |
| Live fire input / model / conf | **640** / `fire_smoke_yolov8n.onnx` / **0.30** |
| `LIVE_REPORT_UNVERIFIED` | **false** (overlay UNVERIFIED vẫn hiện) |
| Similarity / margin / FPS / confirm | Không đổi |

Rollback: `docs/production-far-range-rollback.md`.

| Hạng mục | Trạng thái |
|----------|------------|
| Audit code / công thức quality | **Hoàn tất** |
| Deploy VPS + Pi | **Hoàn tất** |
| Offline matrix / bảng 1–5 m | Tùy chọn sau khi dùng thực tế |

### Bảng khoảng cách (điền sau live test)

| Khoảng cách | Detect mặt | Đúng tên | Detect lửa | Cảnh báo lửa | Ghi chú |
|-------------|------------|----------|------------|--------------|---------|
| 1 m | | | | | |
| 2 m | | | | | |
| 3 m | | | | | |
| 4 m | | | | | |
| 5 m | | | | | |

---

## 8. Quy trình đo đề xuất (thứ tự)

1. Baseline: face 40/0.35, fire 320/0.35, JPEG 75 + `LIVE_DEBUG=true`
2. Capture cùng bộ frame → `benchmark_far_range.py --face --fire`
3. Face: chỉ đổi `MIN_FACE_SIZE` 32 rồi 24
4. Face: chỉ đổi `MIN_QUALITY_SCORE` 0.30 rồi 0.25
5. Fire: input **640** + model 640, conf 0.35
6. Fire: conf 0.30 → 0.25 (theo dõi false positive đèn/nắng)
7. JPEG 85 → 90 (sửa `effects.env`, robot-down/up)
8. So false known / false fire / CPU — **mới** chọn bộ production

Mỗi bước chỉ đổi **một** biến so với baseline.

---

## 9. Kết luận & khuyến nghị tạm (trước khi có số đo)

### Đã xác nhận
- Bottleneck face xa: **min_face 40** + quality (blur), không phải FE/BE nuốt track.
- Bottleneck lửa nhỏ: **input live 320** + conf 0.35 + confirm/cooldown.
- UNVERIFIED đã hiện overlay; không alert khi `LIVE_REPORT_UNVERIFIED=false`.
- Similarity/margin giữ nguyên là đúng để tránh tăng nhận nhầm.

### Nghi ngờ (cần CSV + live)
- YOLO 640@0.35 sẽ tăng recall lửa xa bao nhiêu, với false fire ra sao.
- `MIN_FACE_SIZE=32` có đủ cho mục tiêu 3–5 m hay cần 24 + JPEG 85.
- Quality 0.30/0.25 có tăng ArcFace trên mặt mờ hay chỉ thêm noise.

### Không khuyến nghị lúc này
- Hạ `LIVE_KNOWN_MIN_SIMILARITY` / margin để “ép” nhận diện xa.
- Bật `LIVE_REPORT_UNVERIFIED=true`.
- Tiled inference / đổi model (để sau khi 640 + face filter đã đo xong).

---

## 10. Phụ lục — Lệnh nhanh

```bash
# Offline (trên máy có model)
python scripts/benchmark_far_range.py \
  --frames ./captured_frames --model-root /app \
  --out /tmp/hsmibot-far-bench --face --fire

# Pi — JPEG (sau khi sửa /etc/hsmibot-full/effects.env)
# HSMIBOT_STREAM_JPEG_QUALITY=85
# rồi robot-down && ./scripts/robot-up
```

**Người soạn:** Auto (Cursor) — dựa trên audit code HSMIBot / AI-service-HSMIBot, không thay thế kết quả đo hiện trường.
