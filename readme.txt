# Thiết kế HSMIBot Face AI Hybrid: Raspberry Pi 5 + VPS + Spring Boot

Với cấu hình **Raspberry Pi 5 8GB + Hiwonder Aurora930 Pro 3D + VPS**, tôi đề xuất xây dựng hệ thống nhận diện khuôn mặt theo kiến trúc Hybrid gồm ba thành phần độc lập:

1. **Robot Edge AI:** Chạy trên Pi 5, xử lý camera, Face Detection, Face Tracking và lựa chọn ảnh phù hợp.
2. **Face Recognition Service:** Chạy trên VPS, thực hiện Face Alignment, tạo Face Embedding và so khớp danh tính.
3. **Spring Boot Backend:** Quản lý danh tính, House, quyền truy cập, điều phối Workflow và ghi nhận Event/Alert trong HSMIBot.

Nguyên tắc thiết kế là **AI service chịu trách nhiệm nhận diện; Spring Boot chịu trách nhiệm quyết định nghiệp vụ; robot chịu trách nhiệm quan sát và thực thi**.

Với cách này, bạn không phải nhồi toàn bộ mô hình AI vào Spring Boot, cũng không cần yêu cầu Pi 5 thực hiện tất cả tác vụ nhận diện ngay từ đầu.

## 1. Kiến trúc tổng thể



```text
┌──────────────────── ROBOT HSMIBOT ────────────────────┐
│                                                       │
│  Hiwonder Aurora930 Pro 3D                            │
│       │                                               │
│       ├── RGB Image                                   │
│       └── Depth Map                                   │
│                │                                      │
│                ▼                                      │
│       Raspberry Pi 5 - 8GB                            │
│                │                                      │
│       ┌────────┴─────────┐                             │
│       │                 │                             │
│       ▼                 ▼                             │
│  Face Detection    Face Tracking                      │
│       │                 │                             │
│       └────────┬────────┘                             │
│                ▼                                      │
│       Quality / Best-frame Selection                  │
│                │                                      │
│                ▼                                      │
│         Robot Gateway Agent                           │
└────────────────┬──────────────────────────────────────┘
                 │
                 │ HTTPS + TLS
                 │ Gửi ảnh khuôn mặt đã chọn
                 ▼
┌────────────────────── VPS ────────────────────────────┐
│                                                       │
│            Face Recognition Service                   │
│                    Python + FastAPI                   │
│                         │                             │
│                         ▼                             │
│                   Face Alignment                     │
│                         │                             │
│                         ▼                             │
│                  Embedding Model                     │
│                         │                             │
│                         ▼                             │
│                   Face Matcher                       │
│                         │                             │
│                         ▼                             │
│                  Recognition Result                  │
└─────────────────────────┬─────────────────────────────┘
                          │
                          │ API nội bộ
                          ▼
┌──────────────────── SPRING BOOT BE ───────────────────┐
│                                                       │
│  Robot Authentication                                 │
│  House / Person / Enrollment Management               │
│  Identity Verification                                │
│  House Authorization                                 │
│  Workflow / MissionEvent / Alert                      │
│  Recognition History                                  │
│                         │                             │
│                         ▼                             │
│                  PostgreSQL / Supabase                │
└───────────────────────────────────────────────────────┘
```

**Lưu ý quan trọng:** VPS không nhất thiết phải có GPU. Có thể bắt đầu bằng CPU nếu lưu lượng nhận diện thấp, sau đó benchmark để quyết định có cần tăng tài nguyên hay không.

---

## 2. Phân chia trách nhiệm giữa ba thành phần

Đây là ranh giới quan trọng nhất để tránh trùng logic và sai quyền truy cập.

| Chức năng | Pi 5 | Face AI VPS | Spring Boot BE |
|---|---:|---:|---:|
| Đọc camera RGB/Depth | ✓ | | |
| Phát hiện khuôn mặt | ✓ | Có thể kiểm tra lại | |
| Theo dõi khuôn mặt qua nhiều frame | ✓ | | |
| Chọn ảnh khuôn mặt tốt nhất | ✓ | Có thể kiểm tra lại | |
| Căn chỉnh khuôn mặt | Có thể | ✓ | |
| Tạo embedding | | ✓ | |
| So khớp embedding | | ✓ | |
| Quản lý danh tính | | | ✓ |
| Đăng ký/thu hồi khuôn mặt | Thu thập ảnh | Xử lý embedding | Quản lý quy trình |
| Xác định người thuộc House nào | | | ✓ |
| Kiểm tra quyền truy cập | | | ✓ |
| Quản lý Workflow/StepRun | | | ✓ |
| Ghi Event/Alert | Gửi sự kiện | Trả kết quả AI | ✓ |
| Lưu lịch sử nhận diện nghiệp vụ | | | ✓ |

### Vì sao không để AI service tự quyết định quyền truy cập?

Giả sử Robot 1 thuộc House 1, còn người được nhận diện thuộc House 2.

Face AI VPS có thể xác định đúng danh tính của người đó, nhưng không có nghĩa người đó được quyền truy cập dữ liệu hoặc thực hiện hành động tại House 1.

Vì vậy:

- AI service trả kết quả nhận diện.
- Spring Boot xác minh danh tính và kiểm tra quyền theo House.
- Robot chỉ thực thi hành động khi nhận được lệnh hợp lệ.

**Không để kết quả AI trực tiếp mở khóa, điều khiển robot hoặc vượt qua bước kiểm tra quyền của BE.**

---

## 3. Luồng xử lý nhận diện từ đầu đến cuối

Tôi đề xuất chia thành bảy bước.

### Bước 1 — Camera gửi hình ảnh cho Pi 5

Pi 5 đọc RGB và depth từ Aurora930 Pro.

Pipeline xử lý hình ảnh:

```text
RGB + Depth
     |
     v
Face Detection
     |
     v
Face Tracking
     |
     v
Quality Check
     |
     v
Select Best Frame
```

Pi 5 không cần gửi toàn bộ video lên VPS.

Ví dụ, nếu một người đứng trước robot trong 5 giây, hệ thống có thể theo dõi khuôn mặt qua nhiều frame, chọn một hoặc một vài ảnh đủ chất lượng rồi gửi yêu cầu nhận diện.

Cần giới hạn số lần nhận diện cho cùng một track để tránh gửi liên tục những ảnh gần như giống hệt nhau.

### Bước 2 — Pi 5 tạo yêu cầu nhận diện

Robot tạo `requestId` duy nhất và gửi ảnh crop qua HTTPS.

Ví dụ:

```http
POST /internal/v1/recognition-requests
Content-Type: application/json
Authorization: Bearer <robot-service-token>
```

Trong thực tế, với ảnh nhị phân, nên dùng `multipart/form-data` hoặc cơ chế upload object có kiểm soát thay vì nhúng ảnh Base64 vào JSON.

Metadata có thể gồm:

```json
{
  "requestId": "face_req_01J...",
  "robotId": "hsmibot",
  "trackId": "track_105",
  "capturedAt": "2026-10-31T02:00:00Z",
  "imageWidth": 320,
  "imageHeight": 320,
  "cameraId": "aurora930",
  "detectionConfidence": 0.97
}
```

Đây là ví dụ cấu trúc, chưa phải API đã tồn tại trong HSMIBot.

Không nên đưa `personId` vào request này vì robot chưa biết danh tính chính xác của người đang đứng trước camera.

`houseId` cũng không nên được robot tự khai báo để quyết định phạm vi nhận diện. Backend phải xác định House từ quan hệ Robot–House đã lưu trong database.

### Bước 3 — VPS thực hiện Face Recognition

AI service xử lý:

```text
Receive Image
     |
     v
Validate Request
     |
     v
Face Quality Check
     |
     v
Face Alignment
     |
     v
Embedding Model
     |
     v
Load Authorized Templates
     |
     v
Face Matching
     |
     v
Return Result
```

AI service trả kết quả cho Spring Boot, hoặc Spring Boot gọi AI service và nhận kết quả đồng bộ.

**Tôi khuyến nghị MVP dùng Spring Boot làm đầu mối điều phối yêu cầu nhận diện**, thay vì để Pi 5 gọi thẳng AI service công khai.

Như vậy, BE có thể xác minh robot, lấy House từ database, giới hạn phạm vi nhận diện và ghi nhận request trước khi chuyển ảnh cho AI service.

Luồng sẽ là:

```text
Pi 5
  |
  v
Spring Boot BE
  |
  | Xác thực robot
  | Xác định House
  | Tạo recognition request
  v
Face AI VPS
  |
  | Detection/Alignment check
  | Embedding + Matching
  v
Spring Boot BE
  |
  | Kiểm tra kết quả
  | Kiểm tra quyền House
  | Ghi Event / Alert
  v
Robot
```

### Bước 4 — Spring Boot kiểm tra kết quả

Ví dụ, AI service trả:

```json
{
  "requestId": "face_req_01J...",
  "status": "COMPLETED",
  "recognition": {
    "result": "MATCHED",
    "personId": "person_123",
    "score": 0.84,
    "modelVersion": "face-embedding-v1"
  }
}
```

Backend phải xác minh:

1. Request này có tồn tại và chưa được xử lý không?
2. Kết quả có thuộc đúng request không?
3. `personId` có phải danh tính hợp lệ trong phạm vi House không?
4. Enrollment có đang hoạt động không?
5. Điểm số có vượt ngưỡng đã hiệu chỉnh cho model không?
6. Có cần yêu cầu xác minh bổ sung không?

Trong hệ thống production, nên hạn chế việc tin tưởng một `personId` được trả về mà không có cơ chế đối chiếu. Nếu AI service và BE cùng do bạn quản lý, có thể bảo vệ kênh nội bộ và ràng buộc kết quả với `requestId`, `modelVersion` cùng thông tin kiểm toán.

### Bước 5 — Kiểm tra quyền House

Backend áp dụng quy tắc nghiệp vụ:

```text
Recognition Result
        |
        v
Person thuộc phạm vi House?
        |
        +---- Không ---> Không xác định quyền
        |
        v
Person đang hoạt động?
        |
        +---- Không ---> Từ chối
        |
        v
Được phép thực hiện hành động?
        |
        +---- Không ---> Từ chối
        |
        v
Cho phép bước nghiệp vụ tiếp theo
```

Không phải tất cả trường hợp `UNKNOWN` đều cần gửi Alert. Quy tắc phụ thuộc vào khu vực, thời gian, cấu hình House và mục đích của robot.

### Bước 6 — Ghi Event và Alert

Tận dụng các thực thể hiện có trong HSMIBot thay vì tạo một hệ thống lịch sử độc lập nếu không cần thiết.

Có thể bổ sung loại sự kiện:

- `FACE_DETECTED`
- `FACE_RECOGNIZED`
- `UNKNOWN_PERSON_DETECTED`
- `FACE_RECOGNITION_FAILED`
- `ACCESS_DENIED`

Các tên này là đề xuất, cần đối chiếu với enum Event hiện tại trước khi triển khai.

Mỗi sự kiện nên lưu `robotId`, House được xác định ở phía server, thời điểm, kết quả, `requestId` và `modelVersion`. Chỉ lưu `personId` khi có kết quả phù hợp.

### Bước 7 — Trả kết quả hoặc lệnh cho robot

BE gửi thông báo kết quả về robot qua kênh Gateway hiện có.

Nếu xử lý kéo dài, robot có thể nhận trạng thái ban đầu `PROCESSING` rồi nhận kết quả cuối qua WebSocket hoặc polling.

Không nên tạo một WebSocket mới chỉ dành cho Face Recognition nếu HSMIBot đã có kênh truyền trạng thái phù hợp.

---

## 4. Thiết kế API giữa Pi 5, Spring Boot và AI service

Tôi đề xuất tách API thành hai nhóm: API nghiệp vụ cho robot và API nội bộ dành riêng cho BE gọi AI service.

### 4.1. API Robot → Spring Boot

| Method | Endpoint đề xuất | Mục đích |
|---|---|---|
| `POST` | `/api/robots/{robotId}/face-recognition/requests` | Tạo yêu cầu nhận diện |
| `GET` | `/api/face-recognition/requests/{requestId}` | Kiểm tra trạng thái |
| `POST` | `/api/robots/{robotId}/face-recognition/events` | Báo sự kiện từ robot |
| `GET` | `/api/robots/{robotId}/face-recognition/config` | Lấy cấu hình xử lý |

Trong MVP, có thể chỉ cần API tạo yêu cầu và API lấy trạng thái. API gửi sự kiện riêng chỉ cần thiết khi robot phát sinh sự kiện Detection độc lập với yêu cầu Recognition.

### 4.2. API Spring Boot → AI service

Đây là API nội bộ, không nên mở trực tiếp cho Internet:

| Method | Endpoint đề xuất | Mục đích |
|---|---|---|
| `GET` | `/health` | Kiểm tra service |
| `GET` | `/ready` | Kiểm tra model đã sẵn sàng |
| `POST` | `/internal/v1/recognitions` | Xử lý ảnh và nhận diện |
| `POST` | `/internal/v1/enrollments` | Tạo embedding cho enrollment |
| `POST` | `/internal/v1/templates/sync` | Đồng bộ template |
| `DELETE` | `/internal/v1/templates/{templateId}` | Thu hồi template |
| `GET` | `/internal/v1/models` | Kiểm tra phiên bản model |

Các endpoint trên là thiết kế mới, không phải API hiện hữu.

**Tôi sẽ chưa triển khai API đồng bộ template ngay ở giai đoạn đầu.** Có thể dùng phương án BE cung cấp template theo request để giảm độ phức tạp, sau đó chuyển sang đồng bộ có phiên bản khi cần tăng hiệu năng.

### 4.3. API nhận diện mẫu

Spring Boot gửi ảnh cho AI service:

```http
POST /internal/v1/recognitions
Authorization: Bearer <service-token>
Content-Type: multipart/form-data
```

Metadata:

```json
{
  "requestId": "face_req_01J...",
  "modelVersion": "face-embedding-v1",
  "templateSetVersion": "house1-v12"
}
```

AI service trả:

```json
{
  "requestId": "face_req_01J...",
  "status": "COMPLETED",
  "result": "MATCHED",
  "personId": "person_123",
  "score": 0.84,
  "modelVersion": "face-embedding-v1",
  "templateSetVersion": "house1-v12",
  "processingTimeMs": 185
}
```

Các giá trị trên chỉ minh họa định dạng, không phải kết quả benchmark thực tế.

Cần bổ sung một số quy tắc:

- `requestId` phải được kiểm tra và gắn với yêu cầu đã xác thực.
- `personId` phải thuộc tập template được phép sử dụng cho yêu cầu đó.
- `score` phải được diễn giải theo model và phương pháp matching.
- `templateSetVersion` giúp truy vết dữ liệu mà model đã sử dụng.
- `processingTimeMs` chỉ phản ánh thời gian AI xử lý, không phải toàn bộ độ trễ từ robot đến BE.

Đối với hệ thống nhiều robot, không nên gửi danh sách toàn bộ khuôn mặt của mọi House vào mỗi request. Backend chỉ cung cấp template thuộc phạm vi được phép.

---

## 5. Thiết kế database và quản lý template

Tôi đề xuất quản lý dữ liệu theo hướng **Spring Boot sở hữu dữ liệu nghiệp vụ, AI service chỉ xử lý và so khớp template**.

### 5.1. Các thực thể cần có

| Thực thể | Trách nhiệm |
|---|---|
| `Person` | Danh tính được quản lý |
| `FaceEnrollment` | Trạng thái đăng ký khuôn mặt |
| `FaceTemplate` | Thông tin template/embedding và phiên bản model |
| `FaceRecognitionRequest` | Theo dõi yêu cầu nhận diện |
| `FaceRecognitionEvent` | Lịch sử kết quả nhận diện |

Đây là mô hình logic. Trước khi thêm migration, cần kiểm tra các entity hiện tại của HSMIBot để tái sử dụng cấu trúc có sẵn.

### 5.2. Quy trình đăng ký

```text
Owner / Authorized User
          |
          v
Spring Boot xác minh quyền
          |
          v
Thu thập ảnh đăng ký
          |
          v
AI Service kiểm tra chất lượng
          |
          v
Tạo embedding
          |
          v
Spring Boot lưu enrollment
          |
          v
Template được phép sử dụng
```

Enrollment phải có trạng thái, ví dụ:

```text
PENDING
   |
   v
PROCESSING
   |
   +----> ACTIVE
   |
   +----> REJECTED
```

Khi người dùng bị thu hồi quyền hoặc yêu cầu xóa dữ liệu, Backend phải vô hiệu hóa enrollment và yêu cầu AI service xóa template liên quan.

Cần có cơ chế xử lý lỗi nếu database đã cập nhật nhưng AI service chưa xóa được template, tránh trường hợp template bị thu hồi ở BE nhưng vẫn được sử dụng trong matching.

### 5.3. Nên lưu embedding ở đâu?

Với một robot và lượng danh tính nhỏ, tôi đề xuất hai lựa chọn:

**Lựa chọn A — BE quản lý embedding, AI service xử lý theo request**

- Embedding được lưu ở một kho dữ liệu có kiểm soát.
- BE cấp các template cần thiết cho AI service.
- AI service không cần tự quản lý danh tính nghiệp vụ.

Ưu điểm: Dễ kiểm soát quyền và thu hồi dữ liệu.

Nhược điểm: Phải truyền template hoặc tải template mỗi khi cần đồng bộ.

**Lựa chọn B — AI service có kho template riêng**

- BE vẫn là nguồn dữ liệu chuẩn.
- AI service lưu bản sao embedding để so khớp nhanh.
- BE đồng bộ phiên bản và trạng thái thu hồi.
- AI service không được tự quyết định quyền truy cập House.

Ưu điểm: Phù hợp hơn khi số lượng template và tần suất nhận diện tăng.

Nhược điểm: Cần quản lý đồng bộ, phiên bản, thu hồi và tính nhất quán.

**Khuyến nghị:** Bắt đầu với lựa chọn A hoặc một cache template có giới hạn trong AI service. Chỉ xây kho template riêng đầy đủ khi benchmark cho thấy cần thiết.

Không nên mặc định phải dùng vector database riêng. Với số lượng danh tính nhỏ, so khớp embedding trong bộ nhớ có thể đủ; PostgreSQL với `pgvector` là lựa chọn cần đánh giá khi số lượng template lớn hơn.

---

## 6. Triển khai trên VPS và kết nối bảo mật

Với hạ tầng HSMIBot hiện tại, tôi khuyến nghị triển khai AI service bằng Docker trên VPS, cùng máy với Spring Boot nếu tài nguyên đủ, nhưng chạy trong container riêng.

### 6.1. Sơ đồ triển khai

```text
Internet
   |
   | HTTPS
   v
Robot Pi 5
   |
   v
Nginx / API Gateway
   |
   v
Spring Boot BE
   |
   | Docker internal network
   v
Face AI Service
   |
   v
Template Cache / Model Files
```

Nếu Spring Boot và AI service nằm cùng VPS, nên để AI service chỉ lắng nghe trên mạng nội bộ Docker, không công khai port của service ra Internet.

Nếu chúng chạy trên hai máy khác nhau, dùng HTTPS với xác thực service-to-service; có thể cân nhắc VPN riêng hoặc mTLS khi yêu cầu bảo mật cao hơn.

### 6.2. Cấu trúc triển khai

```text
/opt/hsmibot/
├── backend/
│   └── docker-compose.yml
├── face-ai/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── .env
│   ├── models/
│   └── app/
└── shared/
```

Đây là cấu trúc đề xuất, không yêu cầu phải di chuyển cấu trúc deploy hiện có.

Nếu dùng chung một `docker-compose.yml`, có thể quản lý BE và AI service trong cùng một project nhưng vẫn giữ container, dependency và vòng đời triển khai riêng.

### 6.3. Cấu hình môi trường

Ví dụ `.env` cho AI service:

```dotenv
APP_ENV=production
HOST=0.0.0.0
PORT=8100

MODEL_DIR=/app/models
FACE_MODEL_VERSION=face-embedding-v1

MAX_IMAGE_SIZE_MB=5
REQUEST_TIMEOUT_SECONDS=10
MAX_CONCURRENT_INFERENCES=2

LOG_LEVEL=INFO
```

Đây là giá trị khởi đầu minh họa. Giới hạn ảnh, timeout và số request đồng thời cần hiệu chỉnh theo benchmark.

Thông tin xác thực giữa BE và AI service phải được quản lý riêng bằng secret, không commit vào Git và không dùng chung với `X-Robot-Gateway-Key` nếu không có lý do kiến trúc rõ ràng.

---

## 7. Xử lý bất đồng bộ, timeout và retry

Face Recognition có thể mất thời gian xử lý, đặc biệt nếu VPS chỉ dùng CPU. Không nên để một request HTTP kéo dài vô thời hạn.

Tôi đề xuất hỗ trợ hai chế độ.

### Chế độ A — Đồng bộ

```text
BE -> AI Service -> Result -> BE
```

Dùng khi ảnh nhỏ, số lượng request thấp và thời gian xử lý ổn định.

Ưu điểm: Triển khai đơn giản.

Nhược điểm: Request có thể timeout khi model chậm hoặc VPS quá tải.

### Chế độ B — Bất đồng bộ

```text
BE tạo request
      |
      v
AI Service nhận công việc
      |
      v
Trả PROCESSING
      |
      v
AI xử lý
      |
      v
BE nhận kết quả hoặc truy vấn trạng thái
```

Đây là hướng tốt hơn khi hệ thống cần mở rộng hoặc phải xử lý nhiều robot.

Có thể quản lý trạng thái:

```text
PENDING
   |
   v
PROCESSING
   |
   +----> MATCHED
   |
   +----> UNKNOWN
   |
   +----> UNCERTAIN
   |
   +----> FAILED
   |
   +----> TIMED_OUT
```

`UNKNOWN` là kết quả nghiệp vụ của Recognition; `FAILED` và `TIMED_OUT` là trạng thái lỗi xử lý. Không nên gộp tất cả thành một trạng thái duy nhất.

### Chống trùng request

Pi 5 có thể gửi lại request nếu mất kết nối. BE cần sử dụng `requestId` hoặc `Idempotency-Key` để tránh tạo nhiều sự kiện cho cùng một yêu cầu.

Đồng thời, nếu AI service xử lý xong nhưng BE không nhận được phản hồi, hệ thống phải có khả năng tra cứu hoặc khôi phục kết quả mà không thực hiện một hành động nghiệp vụ hai lần.

Nếu dùng queue ở giai đoạn mở rộng, chỉ thêm khi cần. Một robot và một AI service chưa nhất thiết cần Kafka hay RabbitMQ.

---

## 8. Chỉ tiêu hiệu năng và cách benchmark

Không nên cam kết độ trễ cụ thể trước khi biết cấu hình VPS, model và số lượng danh tính.

Tôi đề xuất đo riêng từng phần:

| Chỉ số | Mục đích |
|---|---|
| Detection latency | Thời gian Pi 5 phát hiện khuôn mặt |
| Tracking stability | Khả năng duy trì track qua các frame |
| Upload latency | Thời gian gửi ảnh từ robot đến VPS |
| Embedding latency | Thời gian AI tạo vector |
| Matching latency | Thời gian so khớp template |
| End-to-end latency | Tổng thời gian từ ảnh đến kết quả BE |
| CPU/RAM | Phát hiện quá tải |
| False Acceptance Rate | Tỷ lệ người không hợp lệ bị nhận nhầm là người đã đăng ký |
| False Rejection Rate | Tỷ lệ người hợp lệ bị từ chối nhận diện |

Ngoài ra, nên kiểm tra ánh sáng yếu, mặt nghiêng, người đeo kính, nhiều người trong cùng khung hình và điều kiện mạng không ổn định.

Không nên dùng một bộ dữ liệu quá nhỏ để kết luận hệ thống đã đủ an toàn. Ngưỡng nhận diện cần được hiệu chỉnh dựa trên tập dữ liệu thử nghiệm phù hợp và mục tiêu vận hành.

---

## 9. Lộ trình triển khai theo từng giai đoạn

Tôi khuyến nghị chia thành bốn phase để dễ kiểm soát thay đổi và kiểm thử.

### Phase 1 — Xây dựng AI service độc lập

**Mục tiêu:** VPS nhận một ảnh và trả kết quả Recognition.

Công việc:
- Tạo repo `hsmibot-face-ai`.
- Dùng Python + FastAPI.
- Chọn model Detection/Embedding phù hợp với giấy phép.
- Xây pipeline xử lý ảnh.
- Xây API `/health`, `/ready` và `/internal/v1/recognitions`.
- Tạo bộ dữ liệu kiểm thử được phép sử dụng.
- Benchmark CPU và RAM trên VPS.
- Chạy Docker.

**Điều kiện hoàn thành:** Có thể gửi ảnh thử nghiệm và nhận được `MATCHED`, `UNKNOWN`, `UNCERTAIN` hoặc `NO_FACE` phù hợp; có test và số liệu đo thực tế.

### Phase 2 — Tích hợp Spring Boot

**Mục tiêu:** BE kiểm soát toàn bộ danh tính và quyền.

Công việc:
- Kiểm tra entity, migration và API hiện tại.
- Thiết kế `Person` và `FaceEnrollment` nếu chưa có cấu trúc tương đương.
- Xây quy trình đăng ký khuôn mặt.
- Xây client gọi AI service.
- Kiểm tra quyền theo House.
- Ghi Recognition Event.
- Bổ sung idempotency, timeout và retry.
- Bảo vệ API nội bộ.

**Điều kiện hoàn thành:** BE nhận kết quả AI và xử lý đúng theo House, không phụ thuộc `personId` do robot tự khai báo.

### Phase 3 — Tích hợp Raspberry Pi 5

**Mục tiêu:** Robot gửi ảnh có chọn lọc thay vì truyền video liên tục.

Công việc:
- Đọc RGB và depth từ Aurora930 Pro.
- Tích hợp Face Detection.
- Tích hợp Face Tracking.
- Chọn ảnh tốt nhất theo chất lượng.
- Gửi yêu cầu qua Gateway/HTTPS.
- Nhận kết quả từ BE.
- Xử lý mất mạng, retry và chống gửi lặp.

**Điều kiện hoàn thành:** Robot hoạt động ổn định, không làm ảnh hưởng điều khiển và không gửi nhiều request cho cùng một track trong khoảng thời gian ngắn.

### Phase 4 — Tích hợp Workflow, Event và Alert

**Mục tiêu:** Biến kết quả Recognition thành nghiệp vụ HSMIBot.

Công việc:
- Ghi lịch sử nhận diện.
- Tạo Alert theo cấu hình House.
- Tích hợp Workflow khi có hành động tiếp theo.
- Xử lý timeout và trạng thái lỗi.
- Kiểm thử nhiều robot.
- Kiểm tra quyền truy cập và chính sách lưu trữ dữ liệu.

**Điều kiện hoàn thành:** Hệ thống có thể nhận diện, kiểm tra quyền, ghi lịch sử và thực thi đúng quy trình nghiệp vụ mà không tạo sự kiện trùng.

---

## 10. Các quyết định kiến trúc nên chốt ngay

| Vấn đề | Quyết định đề xuất |
|---|---|
| Ngôn ngữ AI service | Python |
| Framework API | FastAPI |
| Runtime model | Benchmark ONNX Runtime hoặc runtime phù hợp |
| Face Detection | Chạy trên Pi 5 |
| Face Tracking | Chạy trên Pi 5 |
| Face Recognition | Chạy trên VPS |
| Điều phối request | Spring Boot |
| Giao tiếp robot → BE | HTTPS cho request; Gateway hiện có cho trạng thái và lệnh |
| Giao tiếp BE → AI | API nội bộ có xác thực |
| Database nghiệp vụ | PostgreSQL/Supabase |
| Lưu ảnh | Storage riêng tư, chỉ khi cần |
| Quyền truy cập | Spring Boot kiểm tra |
| Mở rộng | Thêm template cache hoặc queue khi benchmark cho thấy cần |

**Một điểm cần giữ đúng:** AI service trên VPS không nên trở thành Backend nghiệp vụ thứ hai. Nó chỉ xử lý ảnh và so khớp danh tính. Toàn bộ logic House, phân quyền, Workflow, MissionEvent và Alert vẫn nằm ở Spring Boot.

## 11. Bước tiếp theo: triển khai Phase 1

Tôi đề xuất bắt đầu bằng việc tạo một AI service chạy độc lập trên VPS, với các deliverable:

1. Cấu trúc source code Python/FastAPI.
2. Dockerfile và cấu hình môi trường.
3. Pipeline Face Detection → Alignment → Embedding → Matching.
4. API nhận ảnh và trả kết quả.
5. Bộ test cho ảnh hợp lệ, ảnh lỗi và trường hợp không nhận diện được.
6. Benchmark trên VPS.
7. Tài liệu API để Spring Boot tích hợp ở Phase 2.

Trước khi chọn model, cần xác định **VPS đang có bao nhiêu vCPU và RAM**. Đây là thông tin ảnh hưởng trực tiếp đến việc chọn model, số request đồng thời và độ trễ.

Bạn có thể gửi cấu hình bằng lệnh SSH sau trên VPS:

```bash
echo "=== CPU ==="
nproc
lscpu | grep -E 'Model name|Architecture|CPU\(s\)'

echo "=== RAM ==="
free -h

echo "=== DISK ==="
df -h /

echo "=== OS ==="
cat /etc/os-release | head
```

Kết quả này sẽ giúp chọn model và cấu hình Docker thực tế thay vì chọn theo suy đoán.

Tôi cũng có thể hỗ trợ tiếp phần benchmark và lựa chọn model theo cấu hình VPS sau khi bạn cung cấp kết quả.