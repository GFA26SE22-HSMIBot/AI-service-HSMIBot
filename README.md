# HSMIBot Face AI

AI service độc lập cho Phase 1 của thiết kế HSMIBot. Service chỉ phát hiện/căn chỉnh gián tiếp qua InsightFace, tạo embedding và so khớp với template do Spring Boot gửi vào. Service không biết House, không cấp quyền và không điều khiển robot.

## Chạy bằng Docker

```bash
cp .env.example .env
# Đổi SERVICE_TOKEN trong .env
docker compose up -d --build
curl http://localhost:8100/health
curl http://localhost:8100/ready
```

Lần chạy đầu tiên có thể tải model `buffalo_l` vào volume `face_models`; readiness chỉ trả 200 sau khi model đã sẵn sàng. Không expose port `8100` ra Internet nếu Spring Boot chạy cùng Docker network.

## API

- `GET /health`: liveness, không cần token.
- `GET /ready`: readiness, yêu cầu model đã load.
- `GET /internal/v1/models`: thông tin model, cần `Authorization: Bearer <SERVICE_TOKEN>`.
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
