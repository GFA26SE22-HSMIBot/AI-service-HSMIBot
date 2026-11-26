# Rollback: stationary production (2026-11-24+)

Nếu cấu hình mới không ổn định (CPU cao, false fire, false known), hoàn nguyên như sau.

## Giá trị

| Biến | Hiện tại | Rollback |
|------|----------|----------|
| face-ai `cpus` | 3.0 | 2.0 |
| face-ai `mem_limit` | 2g | 2g |
| `MIN_FACE_SIZE` | 24 | 40 |
| `MIN_RECOGNITION_SIZE` | 32 | 40 (hoặc = MIN_FACE_SIZE) |
| `MIN_QUALITY_SCORE` | 0.30 | 0.35 |
| `DET_SIZE` | 640 | 640 (tránh để 320) |
| `LIVE_RECOGNITION_JOB_MAX_AGE_SEC` | 5 | 10 |
| `LIVE_FIRE_INPUT_SIZE` | 640 | 320 (legacy only) |
| `LIVE_FIRE_MODEL_FILENAME` | `fire_smoke_yolov8n.onnx` | `fire_smoke_yolov8n_320.onnx` |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | 0.1 | 0.25 (prior) / 0 (reuse REST 0.35) |
| `LIVE_UNKNOWN_CONFIRM_VOTES` | 1 | 2 |
| `LIVE_FIRE_CONFIRM_HITS` | 3 | 2 |
| `LIVE_FIRE_CONFIRM_WINDOW_FRAMES` | 5 | (n/a — consecutive) |
| `LIVE_FIRE_ALERT_LABELS` | `fire,smoke` | `fire` |
| `LIVE_FIRE_INPUT_MODE` | `letterbox` (prod) | `letterbox` |
| `LIVE_FIRE_NATIVE_PIPELINE` | `false` (prod) | `false` |
| Staging native model | `fire_smoke_yolov8n_dyn.onnx` | fixed `fire_smoke_yolov8n.onnx` |
| `HSMIBOT_STREAM_JPEG_QUALITY` | 85 | 75 |
| Pi `--recognition-fps` | 0 | 1 |
| Similarity / margin / sample FPS | không đổi | không đổi |

## VPS

1. Sửa `/opt/hsmibot-face-ai/deploy/docker-compose.vps.override.yml` (hoặc copy từ git sau khi revert).
2. Sửa `/opt/hsmibot-face-ai/docker-compose.yml` `cpus` nếu cần.
3. Sửa `/opt/hsmibot-face-ai/.env` cùng các key trên.
4. `cd /opt/hsmibot-face-ai && docker compose -f docker-compose.yml -f deploy/docker-compose.vps.override.yml up -d --force-recreate`
5. Kiểm tra: `docker inspect … NanoCpus / Memory`, env `MIN_FACE` / `LIVE_FIRE`, `curl localhost:8100/ready`.

## Native pipeline rollback (staging → letterbox)

If native pad + dyn ONNX is unstable on lab (remove staging-native override):

```yaml
LIVE_FIRE_NATIVE_PIPELINE: "false"
LIVE_FIRE_INPUT_MODE: "letterbox"
LIVE_FIRE_INPUT_SIZE: "640"
LIVE_FIRE_MODEL_FILENAME: "fire_smoke_yolov8n.onnx"
```

Do **not** ship `LIVE_FIRE_NATIVE_PIPELINE=true` to production until
`docs/fire-smoke-native-test-matrix.md` + `scripts/benchmark_fire_native.py` pass.

## Critical-path fire/intrusion rollback

```yaml
LIVE_FIRE_FIRE_CONFIRM_HITS: "3"   # restore multi-frame fire
LIVE_FIRE_JPEG_FIRST: "false"      # sync MP4 before POST (legacy)
LIVE_UNKNOWN_MIN_HITS: "3"
LIVE_UNKNOWN_STABLE_SEC: "2"
```

## Pi

1. Trong `/etc/hsmibot-full/effects.env`: `HSMIBOT_STREAM_JPEG_QUALITY=75`
2. Đồng bộ code `mjpeg_stream.py` / `hsmibot_stationary.launch.py`.
3. `systemctl restart hsmibot-robot.service` (hoặc robot-down / robot-up).
4. Aurora `resolution_mode_index`: giữ mode hiện tại (640×400); không bump khi rollback.
