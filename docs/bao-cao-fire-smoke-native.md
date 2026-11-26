# Báo cáo: Fire & Smoke — Native Frame + Lifecycle

Ngày: 2026-11-25

## Nguyên nhân gốc rễ

1. **Preprocess ép vuông:** letterbox cố định 640; ONNX export không dynamic → không pad-only theo frame Pi.
2. **Pi 640×400 không bị downscale trên MJPEG** — miss lửa xa chủ yếu do object nhỏ trong khung; native pad vẫn cần để không resize khi Aurora tăng độ phân giải.
3. **Confirm 3 frame liên tiếp + cooldown robot-global** → miss detect gián đoạn / overlay không alert.
4. **Smoke chỉ overlay** (`ALERT_LABELS=fire`).
5. **Evidence lệch thời điểm** (ring theo thời gian, `max_edge=640`), không gắn frame confirm.
6. **Không có lifecycle vision**; sensor smoke/temp tách pipeline, không soft-fusion.

## Giải pháp đã triển khai

| Hạng mục | Cách làm |
|----------|----------|
| Native preprocess | `_preprocess_native` pad stride 32, `scale=1.0`; gated bởi `LIVE_FIRE_NATIVE_PIPELINE` |
| Dynamic ONNX | `scripts/setup_fire_model.py` → `fire_smoke_yolov8n_dyn.onnx`; giữ 640 fixed cho rollback |
| Confirm | Sliding `K/N` (3/5) + IoU cluster + cửa sổ thời gian |
| Lifecycle | NORMAL→SUSPECTED→CONFIRMED→RESOLVED (`episodeId`) |
| Alerts | `fire,smoke` → `FIRE_DETECTED` / `SMOKE_DETECTED`; dedup theo episode |
| Evidence | Hit JPEG thumbnail + MP4 quanh frame hit; `EVIDENCE_MAX_EDGE=0` |
| Sensor | Soft `sensorHint` / giảm confirm hits; không AND bắt buộc |
| Robot health | `/health` JSON: `frameWidth`/`frameHeight`/`jpegQuality` |
| Prod gate | Override vẫn `letterbox` + `NATIVE_PIPELINE=false` đến khi bench đạt |

## File đổi (chính)

**AI:** `app/fire.py`, `app/live_fire.py`, `app/fire_episode.py`, `app/fire_evidence_ring.py`, `app/config.py`, `scripts/setup_fire_model.py`, `scripts/benchmark_fire_native.py`, `tests/test_fire_native_preprocess.py`, `.env.example`, `deploy/docker-compose.vps.override.yml`

**BE:** `V75__live_fire_episode_lifecycle.sql`, `LiveFireEvent`, `LiveFireDtos`, `LiveFireIngestService`, `LiveFireGatewayController`

**FE:** `useLiveFire.ts`, `FireOverlay.tsx`, `RobotCameraFeed.tsx`, `LiveTeleopVoicePage.tsx`, `IncidentsPage.tsx`, liveFire API types

**Robot:** `ros_camera.py`, `mjpeg_stream.py`, tests stream, `ops/scripts/probe_aurora_modes.md`

**Docs:** `fire-smoke-native-test-matrix.md`, `production-far-range-rollback.md` (cập nhật), báo cáo này

## Thông số trước / sau

| Tham số | Trước | Sau (code) | Production hiện tại |
|---------|-------|------------|---------------------|
| Input | letterbox 640 | native pad **hoặc** letterbox | letterbox 640 |
| Model | fixed 640 ONNX | + dyn ONNX | fixed 640 |
| Conf | 0.25 | 0.25 (không hạ) | 0.25 |
| Confirm | 3 consecutive | 3/5 window 5s | 3/5 (letterbox path) |
| Alert labels | fire | fire,smoke | fire,smoke |
| Evidence max edge | 640 | 0 (no downscale) | 0 |
| Native flag | n/a | false mặc định | **false** |

## Benchmark

Chạy khi có bộ frame capture thật:

```bash
python scripts/benchmark_fire_native.py \
  --frames ./captured_frames \
  --model-root /app \
  --out /tmp/hsmibot-fire-native-bench
```

**Trạng thái số liệu:** chưa đủ dữ liệu frame lab trong repo để ghi latency/FP/recall trước–sau. Không bịa số. Điền CSV sau khi capture từ MJPEG 640×400 @ JPEG 85.

## Kết quả test

- Unit preprocess/native + far_range defaults: chạy trong CI/local (`tests/test_fire_native_preprocess.py`).
- Matrix thủ công: `docs/fire-smoke-native-test-matrix.md` (staging).
- Stream health test cập nhật JSON `/health`.

## Workflow mới

1. Aurora → MJPEG (no resize) → `LatestFrameBuffer`
2. FireWorker infer (letterbox prod / native khi flag)
3. EpisodeTracker → tracks STOMP + lifecycle
4. CONFIRMED → ingest alert + thumbnail hit + MP4 quanh hit
5. BE dedup `episodeId`; soft `sensorHint` trên tracks response
6. FE overlay fire/smoke + badge lifecycle; Incidents ưu tiên IMAGE evidence

## Hạn chế còn lại

- Object cực nhỏ trong 640×400 vẫn khó; cần Aurora mode cao hơn **sau** bench CPU/stream.
- Native chưa bật production — chỉ lab với dyn ONNX + flag.
- Soft sensor fusion phụ thuộc episode môi trường ACTIVE cùng house/robot.
