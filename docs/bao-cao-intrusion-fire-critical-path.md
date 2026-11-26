# Báo cáo: Intrusion & Fire Critical-Path Optimization

Ngày: 2026-11-25 · Quyết định: **1A** (UNKNOWN confirm=2) + **2B** (native staging)

## Nguyên nhân gốc rễ

| Vấn đề | Nguyên nhân |
|--------|-------------|
| Người lạ chậm / miss khi quay mặt | Alert AND `confirm_votes` **và** `hits≥3` **và** `stable≥2s` |
| Lửa chậm ~3–4s | Shared confirm **3/5** cho cả fire+smoke |
| Alert chờ video | `_ingest` encode MP4 **trước** POST |
| Pad vuông thừa | Prod letterbox 640; native chưa bật |

## Giải pháp đã triển khai

1. **FIRE** confirm hits = **1** (frame hợp lệ đầu → alert); **SMOKE** giữ **3/5**; episode match theo label.
2. **JPEG-first** + **async MP4** (`/live-fire/events/video`); không block alert.
3. **UNKNOWN** chỉ cần `confirmations >= LIVE_UNKNOWN_CONFIRM_VOTES` (default **1**); bỏ hits/stable khỏi gate; emit ngay sau ArcFace; JPEG gắn lúc nhận diện.
4. **Staging native** pad-to-stride qua `docker-compose.staging-native.override.yml`; **prod giữ letterbox**.
5. RESOLVED = **hết quan sát camera** (`observationEnded`); FE badge “HẾT QUAN SÁT”.

## File đổi (chính)

**AI:** `app/fire_episode.py`, `app/live_fire.py`, `app/live_stream.py`, `app/tracking.py`, `app/config.py`, `.env.example`, `deploy/docker-compose.vps.override.yml`, `deploy/docker-compose.staging-native.override.yml`, tests

**BE:** `LiveFireIngestService` (attachVideo), `LiveFireGatewayController` (`/events/video`)

**FE:** `FireOverlay.tsx` (RESOLVED copy)

## Config trước / sau

| Key | Trước | Sau (code / prod override) |
|-----|-------|----------------------------|
| `LIVE_FIRE_FIRE_CONFIRM_HITS` | (shared 3) | **1** |
| `LIVE_FIRE_SMOKE_CONFIRM_HITS` | (shared 3) | **3** |
| `LIVE_FIRE_JPEG_FIRST` / `ASYNC_MP4` | n/a | **true** |
| `LIVE_UNKNOWN_CONFIRM_VOTES` | 1 | **1** |
| `LIVE_FIRE_CONFIDENCE_THRESHOLD` | 0.1 | **0.1** |
| `LIVE_UNKNOWN_MIN_HITS` / `STABLE` | 3 / 2s | **1 / 0** (không gate) |
| Prod native | false | **false** |
| Staging native | — | override riêng + dyn ONNX |

## Workflow mới

```mermaid
flowchart LR
  Cam[MJPEG] --> Buf[LatestFrameBuffer]
  Buf --> Face[FaceWorker]
  Buf --> Fire[FireWorker]
  Face -->|UNKNOWN 1 vote| UJ[JPEG ingest]
  UJ --> UA[UNKNOWN_PERSON]
  Fire -->|FIRE conf OK| FJ[JPEG POST]
  FJ --> FA[FIRE_DETECTED]
  FJ -.->|async| MP4[MP4 attach]
  Fire -->|SMOKE 3/5| SJ[JPEG POST]
  SJ --> SA[SMOKE_DETECTED]
  Face --> OT[tracks overlay]
  Fire --> OT2[fire.tracks]
```

## Benchmark

Chưa chạy trên bộ frame lab trong repo — **chưa đủ dữ liệu**. Không bịa số. Chạy:

```bash
python scripts/benchmark_fire_native.py --frames ./captured_frames --out /tmp/fire-native-bench
```

## Hạn chế còn lại

- FIRE 1-frame tăng rủi ro FP (đèn/ánh sáng) — cần matrix FP trước khi tin tưởng hoàn toàn.
- Native chưa bật production đến khi dyn ONNX + bench.
- IN_APP không thay Web Push khi đóng trình duyệt.
- Similarity / YOLO conf **không** đổi trong đợt này.
