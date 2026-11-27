# HSMIBot Face AI

Repo AI độc lập của HSMIBot: phát hiện khuôn mặt (SCRFD) + embedding ArcFace R100, phục vụ enroll/analyze cho Backend, và **nhận diện live song song với camera stream**.

```
Pi MJPEG → (LIVE_STREAM_*) FaceEngine trong process này → Backend gallery/ingest → STOMP → FE
Backend FACE_AI_URL=http://face-ai:8100 → /v1/faces/analyze|enroll (JWT service token)
```

Không có repo Vision Worker riêng. BE chỉ giữ API/gallery/STOMP; Robot chỉ stream; FE chỉ hiển thị.

## Chạy bằng Docker

```bash
cp .env.example .env
# Đổi SERVICE_TOKEN trong .env
./scripts/setup_models.sh
docker compose up -d --build
curl http://localhost:8100/health
curl http://localhost:8100/ready
```

Model pack mặc định là `antelopev2`: detector SCRFD-10G-KPS (`scrfd_10g_bnkps.onnx`) và recognizer ArcFace R100/Glint360K (`glintr100.onnx`). Đây là pack chính thức của InsightFace, khoảng 407 MB. Sau khi clone, chạy `scripts/setup_models.sh` trên Linux/macOS hoặc `powershell -ExecutionPolicy Bypass -File scripts/setup_models.ps1` trên Windows. Script tạo `models/antelopev2/`; thư mục model không commit vào Git vì kích thước/license. Readiness chỉ trả 200 sau khi model đã sẵn sàng.

Service chạy ONNX Runtime CPU (`PROVIDERS=CPUExecutionProvider`). Embedding được chuẩn hoá 512 chiều và matching dùng cosine similarity. Nếu đổi model pack, fingerprint sẽ đổi để backend không dùng nhầm template của model cũ.

Lưu ý license: model pretrained công khai của InsightFace được ghi rõ cho mục đích nghiên cứu phi thương mại; nếu HSMIBot dùng thương mại, nhóm cần kiểm tra và xin license phù hợp.

## AI optimization docs (P0)

- [`docs/ai-current-state-audit.md`](docs/ai-current-state-audit.md) — architecture, effective runtime, bottlenecks
- [`docs/ai-runtime-config-contract.md`](docs/ai-runtime-config-contract.md) — config table + proposed candidates
- [`docs/ai-optimization-plan.md`](docs/ai-optimization-plan.md) — P0/P1/P2 plan (approval gate)
- [`docs/ai-performance-benchmark.md`](docs/ai-performance-benchmark.md) — methodology + measured vs NOT_RUN
- [`docs/ai-regression-test-report.md`](docs/ai-regression-test-report.md) — regression matrix

```bash
python scripts/audit_effective_runtime.py
python scripts/benchmark_live_matrix.py --frames ./bench_frames --mode B --seconds 60
```

### Fire detection (vision fire-only)

Service có endpoint tùy chọn `POST /v1/fire/analyze`. Model runtime là ONNX CPU, được export từ `best.pt` của [rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n). ONNX vẫn có class `smoke`/`fire`, nhưng **live + REST chỉ giữ box `fire`** (không alert/overlay khói camera). Bộ exporter được pin tại `requirements-fire-export.txt` để tạo ONNX nhất quán. Không cài PyTorch/Ultralytics vào image production hoặc Pi runtime. Tạo ONNX trên máy build x86_64:

```bash
python -m pip install -r requirements-fire-export.txt
python scripts/setup_fire_model.py
```

Script tải `best.pt` và tạo `models/fire_smoke/fire_smoke_yolov8n.onnx`. Chỉ chuyển file ONNX sang Pi; không chạy exporter trên Pi. Trên Pi đặt file tại `models/fire_smoke/fire_smoke_yolov8n.onnx`, đặt các model InsightFace tại `models/antelopev2/`, rồi chạy:

```bash
docker compose -f docker-compose.pi.yml build
docker compose -f docker-compose.pi.yml up -d
curl --fail http://127.0.0.1:8100/ready
docker compose -f docker-compose.pi.yml logs --tail 100 face-ai
```

Kiểm tra `GET /internal/v1/models` với Bearer token để xác nhận cả `loaded: true` cho face lẫn `fire.loaded: true`. Pi cần Docker build cho `linux/arm64`, file ONNX fire khoảng 12 MB, và không cần cài PyTorch. Gọi API:

```bash
curl -X POST http://127.0.0.1:8100/v1/fire/analyze \
  -H "Authorization: Bearer $SERVICE_TOKEN" \
  -F "image=@fire.jpg;type=image/jpeg"
```

Các metric trong model card là mAP50 0.754, precision 0.766 và recall 0.688 trên test split của D-Fire; đó không phải bảo đảm chính xác cho camera Aurora 930. Cần kiểm tra thêm frame ban đêm, khói mỏng, lửa nhỏ và ánh sáng màu đỏ trước khi dùng cảnh báo thật. Model card ghi license AGPL-3.0, cần review license trước khi đưa vào sản phẩm.

### Chạy trên Raspberry Pi 5

`Dockerfile` dùng image Python đa kiến trúc; file `docker-compose.pi.yml` ép build/runtime `linux/arm64` cho Pi 5:

```bash
cp .env.example .env
./scripts/setup_models.sh
docker compose -f docker-compose.pi.yml up -d --build
curl http://127.0.0.1:8100/ready
```

Build lần đầu trên Pi có thể mất vài phút vì `insightface` cần build dependency native. Camera/Aurora driver gửi ảnh RGB-D vào `/v1/faces/analyze-rgbd`; container không tự đọc USB camera.

## API

- `GET /health`: liveness, không cần token.
- `GET /ready`: readiness, yêu cầu model đã load.
- `GET /internal/v1/models`: thông tin model, cần `Authorization: Bearer <SERVICE_TOKEN>`.
- `POST /internal/v1/detections`: detect các khuôn mặt, trả bounding box, detection score và quality.
- `POST /v1/faces/analyze`: contract nội bộ cho `BE-HSMIBot`; gửi raw image body và nhận embedding base64 float32 little-endian cho khuôn mặt đạt quality.
- `POST /v1/faces/analyze-rgbd`: dành cho Pi/Aurora 930; multipart `rgb`, `depth` (PNG 16-bit, mm) và `ir` (grayscale), có depth-distance filter và liveness heuristic.

Ví dụ gửi một bộ RGB-D từ Pi:

```bash
python3 scripts/rgbd_client.py \
  --token "$SERVICE_TOKEN" \
  --rgb frame.jpg \
  --depth depth.png \
  --ir ir.png
```

`depth.png` phải là ảnh grayscale 16-bit đã aligned với RGB, giá trị tính bằng millimetres. Liveness hiện là heuristic dựa trên depth + IR (`calibrated=false`), không thay thế chứng nhận anti-spoof.
- `POST /internal/v1/enrollments`: multipart `image` và `metadata` JSON (`requestId`, `modelVersion`); trả embedding để Spring Boot lưu theo enrollment.
- `POST /internal/v1/recognitions`: multipart `image`, `metadata` JSON và `templates` JSON array. Mỗi template gồm `templateId`, `personId`, `embedding`, `active`.

Ví dụ:

```bash
curl -X POST http://localhost:8100/internal/v1/recognitions \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -F 'image=@face.jpg;type=image/jpeg' \
  -F 'metadata={"requestId":"face_req_01","templateSetVersion":"house-1-v12"}' \
  -F 'templates=[{"templateId":"tpl-1","personId":"person-123","embedding":[...],"active":true}]'
```

Kết quả là `MATCHED`, `UNKNOWN`, `UNCERTAIN` hoặc `NO_FACE`. Ngưỡng `MATCH_THRESHOLD` và `UNCERTAIN_THRESHOLD` chỉ là giá trị khởi đầu; cần hiệu chỉnh trên dữ liệu vận hành trước khi dùng cho quyết định bảo mật.

## Tích hợp Spring Boot

Spring Boot phải xác thực robot, tạo `requestId`, xác định House, chọn template đang active trong phạm vi cho phép, gọi service này, sau đó tự kiểm tra lại `personId`/enrollment và ghi event. Không cho robot gửi `personId` để quyết định danh tính và không dùng phản hồi AI trực tiếp để mở khóa.

## Test không tải model

```bash
python -m pip install -r requirements.txt pillow pytest httpx
pytest -q
```
