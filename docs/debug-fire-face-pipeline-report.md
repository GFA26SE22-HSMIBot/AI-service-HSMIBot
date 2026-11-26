# Báo cáo chẩn đoán: Fire Detection & Face Recognition (livestream thấy nhưng AI miss)

Ngày: 2026-11-23  
Phạm vi: Robot MJPEG → AI Service (VPS) → BE → FE  
Ràng buộc đã tuân thủ: **không** đổi model / threshold production / logic cảnh báo; chỉ thêm debug log, dump tùy chọn, script offline và báo cáo.

---

## 1. Pipeline hiện tại (đã xác nhận từ code)

```
Robot MJPEG (/stream)
        │
        ▼
LatestFrameBuffer (shared, 1 kết nối)
   ├── Face LiveStreamWorker  (~live_sample_fps / adaptive idle)
   │     SCRFD → FaceTracker → ArcFace queue → gallery match → BE tracks/events
   └── FireLiveWorker         (~live_fire_fps, default 1)
         YOLO letterbox → conf/NMS → confirm streak → evidence cooldown → BE
                │
                ▼
         BE gateway → STOMP realtime → FE overlay (FireOverlay / RecognitionOverlay)
```

| Bước | Fire | Face |
|------|------|------|
| Nguồn frame | Shared buffer (không mở stream 2) | Shared buffer (owner MJPEG) |
| FPS mục tiêu | `LIVE_FIRE_FPS=1` | `LIVE_SAMPLE_FPS=1`, idle `0.7` |
| Preprocess | Letterbox → `LIVE_FIRE_INPUT_SIZE=320` | SCRFD `DET_SIZE=640` |
| Model | `fire_smoke_yolov8n_320.onnx` | SCRFD + ArcFace (profile) |
| Lọc chính | conf `0.35`, IoU `0.45`, alert label=`fire` only | `min_face_size=40`, `min_quality=0.35` |
| Policy sau detect | confirm_hits=`2`, evidence_interval=`60s` | ArcFace queue; UNKNOWN cần confirm/hits/stable |
| BE | tracks relay (stale±30s); alert cooldown ~120s | gallery + tracks + stranger policy |
| FE | Vẽ mọi track nhận được; stale 10s | Overlay status; không lọc conf thêm |

---

## 2. Debug đã bổ sung (opt-in)

Biến môi trường (xem `.env.example`):

| Biến | Mục đích |
|------|----------|
| `LIVE_DEBUG=true` | Log có cấu trúc mỗi frame Fire/Face |
| `LIVE_DEBUG_DUMP=true` | Lưu JPEG fire (input + box) dưới `DEBUG_DUMP_DIR/fire` |
| `LIVE_DEBUG_DUMP_FACES=true` | Lưu frame mặt dưới `…/face_private` (tắt mặc định) |
| `FIRE_DEBUG=true` | Log chi tiết trong `FireSmokeEngine` |

**Fire log** (`fire_debug …`): `frame_id`, FPS đo được, kích thước frame, `input`, model, classes, `raw` / `after_conf` / `after_nms`, `top_raw`, detections, streak confirm, `infer_ms`, lý do drop (`no_detection` / `confirm_streak` / `evidence_cooldown` / …), trạng thái BE (`tracks_ok` / `ingest_queued` / …).

**Face log** (`face_debug …`): kích thước mặt, `det` score, quality, lý do drop (`TOO_SMALL` / `LOW_QUALITY`), ArcFace start/done, similarity, margin, ngưỡng known/unknown, trạng thái track / queue.

Không log gateway key / token / embedding raw.

Script offline:

- `scripts/debug_fire_offline.py` — so sánh conf × input_size × IoU × ROI trên cùng tập frame.
- `scripts/debug_face_offline.py` — so sánh `min_face` × `min_quality` × `det_size`; dump mặt chỉ trong thư mục private.

---

## 3. Phân tích điểm loại bỏ (filter / tracker / policy / BE / FE)

### 3.1 Fire — đã xác nhận trong code

| Điểm | Hành vi | Ảnh hưởng “thấy lửa trên livestream nhưng AI không báo” |
|------|---------|--------------------------------------------------------|
| Input 320 | Live dùng 320; REST dùng 640 | Lửa nhỏ/xa dễ mất sau letterbox (**nghi ngờ mạnh**) |
| conf 0.35 | Box dưới ngưỡng bị bỏ trước NMS | Có thể còn `top_raw` fire < 0.35 (**cần offline xác nhận**) |
| Alert labels | Chỉ `fire` (smoke = overlay, không ingest) | Smoke trên livestream ≠ sự cố FIRE_DETECTED (**đã xác nhận**) |
| confirm_hits=2 | Cần ≥2 frame YOLO liên tiếp có fire | ~1 FPS → tối thiểu ~2s; 1 frame hit rồi miss → reset (**đã xác nhận**) |
| evidence_interval=60s | Không gửi ingest trong 60s sau sự kiện | Overlay tracks vẫn có; không có alert/evidence mới (**đã xác nhận**) |
| Busy-drop | Khi YOLO đang chạy, frame mới bị bỏ cho YOLO | FPS thực ≤ target; burst ngắn dễ miss (**đã xác nhận**) |
| BE track stale | `capturedAt` ngoài cửa sổ −30s/+5s → 400 | Clock skew robot/AI/BE làm mất overlay (**nghi ngờ nếu lệch giờ**) |
| BE alert cooldown | ~120s dedupe `live-fire:{robot}:fire` | Event có thể lưu nhưng không tạo alert mới (**đã xác nhận**) |
| FE | Không lọc confidence; stale 10s | FE **không** là nơi “nuốt” detect (**đã xác nhận**) |

### 3.2 Face — đã xác nhận trong code

| Điểm | Hành vi | Ảnh hưởng “thấy mặt nhưng không nhận diện” |
|------|---------|-------------------------------------------|
| `min_face_size=40` | SCRFD hit nhỏ hơn 40px bị drop trước tracker | Mặt xa trên livestream bị loại (**nghi ngờ mạnh / khớp triệu chứng**) |
| `min_quality=0.35` | Track UNVERIFIED `NO_USABLE_FACE`; không xếp ArcFace | Mờ/nhỏ → không embed (**đã xác nhận**) |
| Adaptive FPS | Idle 0.7 khi lâu không có mặt | Phát hiện mặt mới có thể chậm tới ~1.4s (**đã xác nhận**) |
| ArcFace queue | Capacity 4, max age 10s; full → drop job | Nhiều người / CPU chậm → miss nhận diện tạm thời (**đã xác nhận**) |
| Match thresholds | known sim/margin; unknown max (profile) | Detect được nhưng status UNKNOWN/UNVERIFIED/AMBIGUOUS (**đã xác nhận**) |
| Event policy | UNKNOWN cần confirm_votes + min_hits + stable_sec | Overlay có thể có mặt nhưng chưa stranger alert (**đã xác nhận**) |
| Gallery | Fingerprint mismatch → gallery rỗng | Mọi match fail / UNKNOWN (**nghi ngờ nếu đổi model**) |
| FE | Vẽ track; không chặn known | FE không lọc nhận diện thành công (**đã xác nhận**) |

---

## 4. Kết luận: đã xác nhận vs đang nghi ngờ

### Đã xác nhận (từ code path, không cần frame)

1. **Fire smoke không tạo FIRE_DETECTED** — chỉ class trong `LIVE_FIRE_ALERT_LABELS` (mặc định `fire`).
2. **Fire cần streak confirm + cooldown evidence** — detect 1 frame hoặc trong cửa sổ 60s sẽ không ingest.
3. **Fire live chạy ~1 FPS @ input 320** — khác REST 640; budget CPU cố ý.
4. **Face xa bị cắt bởi `min_face_size=40` và/hoặc quality** trước ArcFace.
5. **FE không filter confidence fire/face** — nếu không có box trên overlay thì AI/BE chưa gửi track (hoặc track stale/BE reject).
6. **BE có thể reject fire tracks vì timestamp stale (±30s)** và có thể không tạo alert vì cooldown 120s dù đã có event.

### Đang nghi ngờ (cần `LIVE_DEBUG` + offline scripts trên frame thực tế)

1. **Lửa nhỏ/xa dưới conf 0.35 sau resize 320** — xem `top_raw` và CSV offline (`conf=0.25` vs `0.35`, `input=320` vs `640`).
2. **ROI / vị trí lửa ngoài vùng “dễ học” của model D-Fire** — so sánh `--roi` crop vs full frame.
3. **Clock skew** gây `TRACK_FRAME_STALE` trên BE — đối chiếu log AI `be=tracks_fail` với log BE.
4. **Gallery rỗng / fingerprint lệch** khiến mọi mặt UNKNOWN dù detect tốt.
5. **CPU contention** Face+Fire trên cùng process làm FPS đo được << target — xem `fps=` trong `fire_debug` / `face_debug`.

---

## 5. Cách chạy chẩn đoán (không đụng production threshold)

1. Trên VPS AI, bật tạm:
   ```bash
   LIVE_DEBUG=true
   LIVE_DEBUG_DUMP=true
   # chỉ khi cần soi mặt:
   # LIVE_DEBUG_DUMP_FACES=true
   DEBUG_DUMP_DIR=/tmp/hsmibot-ai-debug
   ```
2. Reproduce: đứng trước camera với lửa/mặt như lúc miss; thu log `fire_debug` / `face_debug`.
3. Copy vài frame dump (hoặc export JPEG từ robot) vào thư mục local.
4. Offline:
   ```bash
   python scripts/debug_fire_offline.py --frames ./frames --model-root /app \
     --model-file fire_smoke_yolov8n_320.onnx --conf 0.25,0.35,0.45 \
     --input-size 320,640 --out /tmp/hsmibot-fire-offline --save-annotated

   python scripts/debug_face_offline.py --frames ./frames --model-root /app \
     --min-face 24,40,64 --min-quality 0.20,0.35,0.50 \
     --out /tmp/hsmibot-face-offline-private --save-annotated
   ```
5. So khớp: nếu offline `@0.35/320` miss nhưng `@0.25` hoặc `@640` hit → nghi ngờ threshold/size (chưa đổi production cho đến khi team quyết định).
6. Xóa dump mặt sau khi xem: `rm -rf /tmp/hsmibot-ai-debug/face_private /tmp/hsmibot-face-offline-private`.

---

## 6. File đã chạm

- `app/fire.py` — `FireDetectStats`, override conf/iou/input offline, đếm raw/after_conf/NMS
- `app/live_fire.py` — log + dump + lý do drop / BE status
- `app/engine.py` — `DroppedFace`, `detect_frame`, `return_drops`
- `app/live_stream.py` — face debug + dump private
- `app/debug_capture.py` — dump rate-limited
- `app/config.py`, `.env.example` — cờ debug
- `scripts/debug_fire_offline.py`, `scripts/debug_face_offline.py`
- `docs/debug-fire-face-pipeline-report.md` (file này)

**Không** thay đổi: model weights, `FIRE_CONFIDENCE_THRESHOLD`, `LIVE_FIRE_*` policy production, face match thresholds, BE alert policy, FE overlay logic.
