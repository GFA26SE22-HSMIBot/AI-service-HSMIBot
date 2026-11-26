# P1 far-fire bench status

**Chưa chạy xong trên held-out frames** — không có số recall/FP để promote.

## Cách chạy (staging / offline)

```bash
# Capture MJPEG frames from robot first into ./captured_frames
python scripts/benchmark_fire_native.py \
  --frames ./captured_frames \
  --model-root . \
  --conf 0.1 \
  --tiles \
  --out /tmp/hsmibot-fire-bench-p1
```

So sánh modes: `letterbox640`, `tiles_2x2`, optional `native_pad` (dyn ONNX).

## Quy tắc promote

- Chỉ promote winner nếu recall@0.1 tăng **và** FP rate chấp nhận được trên set âm.
- Prod giữ letterbox cho đến khi báo cáo có số liệu thật.
- Không hạ threshold thêm dưới 0.1 để “vá” far miss.

## Liên quan live

Far-TV trước đó: top raw conf ~0.017 vs thr 0.25 — miss do scale/model. Sau conf=0.1 vẫn cần bench tiles/native trước khi kết luận.
