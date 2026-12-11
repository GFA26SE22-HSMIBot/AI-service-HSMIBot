import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status, WebSocket
from fastapi.responses import JSONResponse

from .camera_stream import MjpegClient
from .config import Settings, get_settings
from .engine import FaceEngine, cosine_similarity
from .enrollment import EnrollmentRejected, embedding_for_slot
from .fire import FireSmokeEngine
from .live_fire import FireLiveWorker
from .live_stream import LiveStreamWorker
from .person_runtime import PersonRuntime
from .event_dispatcher import EventDispatcher
from .vision_realtime import VisionRealtime
from .rgbd import assess_modalities, decode_depth, decode_ir
from .schemas import DetectionFace, DetectionResponse, EnrollmentResponse, FaceTemplate, RecognitionMetadata, RecognitionResponse
from .security import service_token_dependency

logger = logging.getLogger(__name__)

# Photos per enrollment request: 3 for a visitor (front/left/right), 5 for a household member.
ENROLLMENT_SET_SIZES = (3, 5)


def build_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    require_service_token = service_token_dependency(settings)

    def model_fingerprint() -> str:
        engine = getattr(app.state, "engine", None)
        return getattr(engine, "model_fingerprint", settings.effective_model_fingerprint)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = FaceEngine(settings)
        try:
            app.state.engine.load()
            logger.info("face model loaded: %s", settings.face_model_version)
        except Exception:
            logger.exception("face model failed to load")
        app.state.fire_engine = FireSmokeEngine(settings)
        if settings.fire_enabled:
            try:
                app.state.fire_engine.load()
                logger.info("fire model loaded: %s", settings.fire_model_version)
            except Exception:
                logger.exception("fire model failed to load; face service remains available")
        # Separate ONNX session for live so /v1/fire/analyze can keep REST letterbox settings.
        app.state.live_fire_engine = FireSmokeEngine(settings)
        if settings.live_fire_enabled:
            live_name = (settings.live_fire_model_filename or "").strip() or settings.fire_model_filename
            try:
                app.state.live_fire_engine.load(model_filename=live_name)
                logger.info(
                    "live fire model loaded: %s input_size=%d mode=%s native_pipeline=%s dynamic=%s",
                    live_name,
                    settings.live_fire_input_size,
                    settings.live_fire_input_mode,
                    settings.live_fire_native_pipeline,
                    app.state.live_fire_engine.supports_native,
                )
            except Exception:
                logger.exception("live fire model failed to load; face service remains available")
        app.state.inference_semaphore = asyncio.Semaphore(settings.max_concurrent_inferences)
        emergency = None
        if settings.live_fire_enabled and settings.live_fire_mqtt_host:
            try:
                from .fire_emergency_mqtt import FireEmergencyPublisher
                emergency = FireEmergencyPublisher(settings)
                emergency.start()
            except Exception:
                logger.exception("Fire emergency MQTT unavailable; HTTP fire alerts remain active")
                emergency = None
        vision = VisionRealtime(settings.live_robot_id, settings.vision_ws_signing_key)
        app.state.vision = vision
        dispatch = None
        if settings.live_stream_enabled and settings.live_backend_url and settings.live_gateway_key:
            dispatch = EventDispatcher(settings.live_event_db, settings.live_gateway_key)
            dispatch.start()
        camera = None
        if dispatch is not None and settings.live_stream_url and settings.live_robot_id > 0:
            camera = MjpegClient(settings.live_stream_url, settings.live_stream_key, settings.live_reconnect_sec)
            camera.start()
        buffer = camera.buffer if camera is not None else None
        live = LiveStreamWorker(settings, app.state.engine, vision=vision, dispatch=dispatch, frame_buffer=buffer)
        app.state.live_worker = live
        if buffer is not None and app.state.engine.loaded:
            live.start()
        fire_live = None
        if buffer is not None and settings.live_fire_enabled and app.state.live_fire_engine.loaded:
            fire_live = FireLiveWorker(settings, app.state.live_fire_engine, buffer, emergency,
                                       vision=vision, dispatch=dispatch)
            fire_live.start()
        app.state.fire_live_worker = fire_live
        person = None
        if buffer is not None:
            try:
                person = PersonRuntime(settings, buffer, vision=vision, dispatch=dispatch)
                person.start()
            except Exception:
                logger.exception("person runtime failed; face and fire remain available")
        app.state.person_runtime = person
        try:
            yield
        finally:
            if person is not None:
                person.stop()
            if fire_live is not None:
                fire_live.stop()
            if emergency is not None:
                emergency.stop()
            live.stop()
            if camera is not None:
                camera.stop()
            if dispatch is not None:
                dispatch.stop()

    app = FastAPI(title="HSMIBot Face AI", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings

    @app.websocket("/ws/robots/{robot_id}/vision")
    async def vision_stream(socket: WebSocket, robot_id: int):
        await app.state.vision.connect(socket, robot_id)

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "UP", "service": settings.app_name}

    @app.get("/ready", tags=["system"])
    def ready() -> dict[str, str]:
        engine = getattr(app.state, "engine", None)
        if not engine or not engine.loaded:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="model is not ready")
        return {"status": "READY", "modelVersion": settings.face_model_version}

    @app.get("/internal/v1/person/status", tags=["system"], dependencies=[Depends(require_service_token)])
    def person_status() -> dict[str, object]:
        runtime = getattr(app.state, "person_runtime", None)
        return runtime.status() if runtime is not None else {"status": "UNAVAILABLE", "enabled": False}

    @app.get("/internal/v1/models", tags=["system"], dependencies=[Depends(require_service_token)])
    def models() -> dict[str, object]:
        return {
            "models": [{
                "name": settings.model_name,
                "detector": settings.detector_model,
                "detectorFile": settings.detector_filename,
                "recognizer": settings.recognizer_model,
                "recognizerFile": settings.recognizer_filename,
                "version": settings.face_model_version,
                "fingerprint": model_fingerprint(),
                "loaded": app.state.engine.loaded,
                "fire": {
                    "name": settings.fire_model_name,
                    "version": settings.fire_model_version,
                    "filename": settings.fire_model_filename,
                    "loaded": app.state.fire_engine.loaded,
                },
            }]
        }

    async def read_image(upload: UploadFile) -> bytes:
        if upload.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=415, detail="only JPEG, PNG and WebP images are supported")
        image = await upload.read(settings.max_image_bytes + 1)
        if len(image) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="image exceeds configured size limit")
        if not image:
            raise HTTPException(status_code=400, detail="image is empty")
        return image

    def parse_metadata(raw: str) -> RecognitionMetadata:
        try:
            return RecognitionMetadata.model_validate_json(raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="metadata must be valid JSON with requestId") from exc

    async def extract(image: bytes):
        if not app.state.engine.loaded:
            raise HTTPException(status_code=503, detail="face model is not ready")
        async with app.state.inference_semaphore:
            return await asyncio.to_thread(app.state.engine.extract, image)

    async def extract_with_timeout(image: bytes):
        try:
            return await asyncio.wait_for(extract(image), timeout=settings.request_timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail="face inference timed out") from exc

    @app.post("/v1/faces/enroll", tags=["enrollment"], dependencies=[Depends(require_service_token)])
    async def enroll_set(request: Request):
        """BE compatibility: five base64 JPEG/PNG images, all-or-nothing validation.

        No photo, template or enrollment state is retained by this service.
        """
        limit = 5 * ((settings.max_image_bytes + 2) // 3 * 4) + 4096
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(status_code=413, detail="enrollment exceeds configured size limit")
            body.extend(chunk)
        skip = settings.enrollment_skip_validation or settings.enrollment_relaxed
        try:
            payload = json.loads(body)
            images = payload.get("images") if isinstance(payload, dict) else None
            # A visitor is enrolled from three photos; a household member from the full set of five.
            if not isinstance(images, list) or len(images) not in ENROLLMENT_SET_SIZES:
                if skip:
                    logger.warning("enrollment_skip: pad/truncate images to 5 (got %s)",
                                   len(images) if isinstance(images, list) else None)
                    images = list(images or [])[:5]
                    while len(images) < 5:
                        images.append("")
                else:
                    raise EnrollmentRejected(
                        "FACE_ENROLLMENT_COUNT", 0,
                        "Cần đúng 3 ảnh (visitor: chính diện, trái, phải) hoặc 5 ảnh (thành viên).",
                    )
            encoded, seen = [], set()
            fingerprint = model_fingerprint()
            set_size = len(images)
            for slot, value in enumerate(images, 1):
                data = b""
                try:
                    if isinstance(value, str) and value:
                        data = base64.b64decode(value, validate=False)
                except Exception:  # noqa: BLE001
                    data = b""
                if not skip:
                    try:
                        if not isinstance(value, str) or len(value) > (settings.max_image_bytes + 2) // 3 * 4:
                            raise ValueError()
                        data = base64.b64decode(value, validate=True)
                        if not data or len(data) > settings.max_image_bytes or not (
                                data.startswith(b"\xff\xd8") or data.startswith(b"\x89PNG\r\n\x1a\n")):
                            raise ValueError()
                    except ValueError:
                        raise EnrollmentRejected("FACE_IMAGE_INVALID", slot, "Cần ảnh JPEG/PNG hợp lệ.") from None
                faces = []
                try:
                    if data:
                        faces = await extract_with_timeout(data)
                except HTTPException:
                    # Service/model/timeouts are retryable infrastructure failures, not bad photos.
                    raise
                except ValueError:
                    if not skip:
                        raise EnrollmentRejected("FACE_IMAGE_INVALID", slot, "Không đọc được ảnh.") from None
                    faces = []
                vector, digest = embedding_for_slot(data, faces, slot, settings, set_size=set_size)
                if not skip:
                    if vector is None:
                        raise EnrollmentRejected("FACE_COUNT_INVALID", slot, "Cần đúng một khuôn mặt rõ ràng.")
                    if digest in seen:
                        raise EnrollmentRejected("FACE_DUPLICATE", slot, "Ảnh bị trùng, hãy chọn ảnh khác.")
                    # Compare only against the first real embedding in the set.
                    first = next((v for v in encoded if v is not None), None)
                    if first is not None and cosine_similarity(vector, first) < settings.match_threshold:
                        raise EnrollmentRejected("FACE_IDENTITY_MISMATCH", slot, "Các ảnh phải cùng một người.")
                seen.add(digest)
                encoded.append(vector)
            if fingerprint != model_fingerprint():
                raise HTTPException(status_code=503, detail="face model changed during enrollment")
            # null slot = NO_FACE (skip mode); BE maps null → status NO_FACE, never a fake vector.
            return {
                "ok": True,
                "model": {"fingerprint": fingerprint},
                "embeddings": [
                    None if v is None else base64.b64encode(v.astype("<f4").tobytes()).decode("ascii")
                    for v in encoded
                ],
            }
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(status_code=400, detail="enrollment must be valid JSON") from None
        except EnrollmentRejected as rejected:
            return JSONResponse(status_code=400, content=rejected.body)

    @app.post("/internal/v1/detections", response_model=DetectionResponse, tags=["detection"], dependencies=[Depends(require_service_token)])
    async def detect(image: UploadFile = File(...)) -> DetectionResponse:
        started = time.perf_counter()
        data = await read_image(image)
        try:
            faces = await extract_with_timeout(data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return DetectionResponse(
            status="COMPLETED",
            modelVersion=settings.face_model_version,
            faces=[DetectionFace(bbox=list(face.bbox), detectionScore=face.detection_score, quality=face.quality) for face in faces],
            faceCount=len(faces),
            processingTimeMs=int((time.perf_counter() - started) * 1000),
        )

    @app.post("/v1/faces/analyze", tags=["compatibility"], dependencies=[Depends(require_service_token)])
    async def analyze(request: Request) -> dict[str, object]:
        """Compatibility contract consumed by BE-HSMIBot FaceAiClient."""
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=415, detail="only JPEG, PNG and WebP images are supported")
        data = await request.body()
        if len(data) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="image exceeds configured size limit")
        try:
            faces = await extract_with_timeout(data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=422, detail="image is not a valid JPEG/PNG/WebP image")
        response_faces = []
        for face in faces:
            passed = face.quality >= settings.min_quality_score
            response_faces.append({
                "bbox": list(face.bbox),
                "det_score": face.detection_score,
                "quality": {"passed": passed, "score": face.quality, "reasons": [] if passed else ["LOW_QUALITY"]},
                "embedding": base64.b64encode(face.embedding.astype("<f4").tobytes()).decode("ascii") if passed else None,
            })
        return {
            "model": {
                "detector": settings.detector_model,
                "recognizer": settings.recognizer_model,
                "fingerprint": model_fingerprint(),
                "provider": settings.provider_list[0] if settings.provider_list else "CPUExecutionProvider",
            },
            "image": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
            "faces": response_faces,
        }

    @app.post("/v1/faces/analyze-rgbd", tags=["rgbd"], dependencies=[Depends(require_service_token)])
    async def analyze_rgbd(
        rgb: UploadFile = File(...),
        depth: UploadFile = File(...),
        ir: UploadFile = File(...),
    ) -> dict[str, object]:
        """Aurora 930 endpoint: aligned RGB + 16-bit depth + IR capture gates."""
        started = time.perf_counter()
        rgb_data = await read_image(rgb)
        depth_data = await depth.read(settings.max_image_bytes + 1)
        ir_data = await ir.read(settings.max_image_bytes + 1)
        if len(depth_data) > settings.max_image_bytes or len(ir_data) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="depth or ir image exceeds configured size limit")
        try:
            depth_frame = decode_depth(depth_data)
            ir_frame = decode_ir(ir_data)
            faces = await extract_with_timeout(rgb_data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        rgb_frame = cv2.imdecode(np.frombuffer(rgb_data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if rgb_frame is None:
            raise HTTPException(status_code=422, detail="rgb image is not valid")
        if depth_frame.shape != rgb_frame.shape[:2] or ir_frame.shape != rgb_frame.shape[:2]:
            raise HTTPException(status_code=422, detail="rgb, depth and ir must have identical aligned dimensions")
        output_faces = []
        for face in faces:
            modality = assess_modalities(depth_frame, ir_frame, face.bbox, settings)
            quality_passed = face.quality >= settings.min_quality_score
            passed = quality_passed and bool(modality["passed"])
            reasons = ([] if quality_passed else ["LOW_QUALITY"]) + list(modality["reasons"])
            output_faces.append({
                "bbox": list(face.bbox),
                "det_score": face.detection_score,
                "quality": {"passed": passed, "score": face.quality, "reasons": reasons},
                "depth": {key: value for key, value in modality.items() if key not in {"passed", "reasons", "method", "calibrated"}},
                "liveness": {"passed": passed, "score": round((float(modality["depthScore"]) + float(modality["irScore"])) / 2, 4), "reasons": reasons, "method": modality["method"], "calibrated": modality["calibrated"]},
                "embedding": base64.b64encode(face.embedding.astype("<f4").tobytes()).decode("ascii") if passed else None,
            })
        return {
            "model": {"detector": settings.detector_model, "recognizer": settings.recognizer_model,
                      "fingerprint": model_fingerprint(), "provider": settings.provider_list[0] if settings.provider_list else "CPUExecutionProvider"},
            "image": {"width": int(rgb_frame.shape[1]), "height": int(rgb_frame.shape[0])},
            "faces": output_faces,
            "faceCount": len(output_faces),
            "processingTimeMs": int((time.perf_counter() - started) * 1000),
        }

    @app.post("/v1/fire/analyze", tags=["fire"], dependencies=[Depends(require_service_token)])
    async def analyze_fire(image: UploadFile = File(...)) -> dict[str, object]:
        if not settings.fire_enabled or not app.state.fire_engine.loaded:
            raise HTTPException(status_code=503, detail="fire model is not ready")
        started = time.perf_counter()
        data = await read_image(image)
        try:
            detections, (width, height) = await asyncio.to_thread(app.state.fire_engine.detect, data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        fire_detected = any(item.label == "fire" for item in detections)
        if settings.fire_debug:
            logger.debug("Final fireDetected=%s", fire_detected)
        return {
            "status": "COMPLETED",
            "model": {"name": settings.fire_model_name, "version": settings.fire_model_version, "provider": settings.provider_list[0] if settings.provider_list else "CPUExecutionProvider"},
            "image": {"width": width, "height": height},
            "detections": [{"label": item.label, "classId": item.class_id, "confidence": item.confidence, "bbox": list(item.bbox)} for item in detections],
            "fireDetected": fire_detected,
            # Kept for API compatibility; vision product no longer emits smoke boxes.
            "smokeDetected": False,
            "processingTimeMs": int((time.perf_counter() - started) * 1000),
        }

    @app.post("/internal/v1/recognitions", response_model=RecognitionResponse, tags=["recognition"], dependencies=[Depends(require_service_token)])
    async def recognize(
        image: UploadFile = File(...),
        metadata: str = Form(..., description="JSON: requestId, modelVersion, templateSetVersion"),
        templates: str = Form(..., description="JSON array of FaceTemplate objects"),
    ) -> RecognitionResponse:
        started = time.perf_counter()
        request = parse_metadata(metadata)
        try:
            parsed_templates = [FaceTemplate.model_validate(item) for item in json.loads(templates)]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="templates must be a valid JSON array") from exc
        if len(parsed_templates) > settings.max_templates_per_request:
            raise HTTPException(status_code=413, detail="too many templates")
        active_templates = [item for item in parsed_templates if item.active]
        data = await read_image(image)
        try:
            faces = await extract_with_timeout(data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed = lambda: int((time.perf_counter() - started) * 1000)
        if not faces:
            return RecognitionResponse(requestId=request.requestId, status="COMPLETED", result="NO_FACE", modelVersion=settings.face_model_version, templateSetVersion=request.templateSetVersion, processingTimeMs=elapsed(), reason="no face passed detection and quality checks")
        if len(faces) > 1:
            return RecognitionResponse(requestId=request.requestId, status="COMPLETED", result="UNCERTAIN", modelVersion=settings.face_model_version, templateSetVersion=request.templateSetVersion, processingTimeMs=elapsed(), faceCount=len(faces), reason="multiple faces detected")
        if not active_templates:
            return RecognitionResponse(requestId=request.requestId, status="COMPLETED", result="UNKNOWN", modelVersion=settings.face_model_version, templateSetVersion=request.templateSetVersion, processingTimeMs=elapsed(), faceCount=1, reason="template set is empty")
        face = faces[0]
        candidates = [(cosine_similarity(face.embedding, np.asarray(item.embedding, dtype="float32")), item) for item in active_templates if len(item.embedding) == len(face.embedding)]
        if not candidates:
            raise HTTPException(status_code=422, detail="template embedding dimensions do not match model")
        score, best = max(candidates, key=lambda item: item[0])
        result = "MATCHED" if score >= settings.match_threshold else ("UNCERTAIN" if score >= settings.uncertain_threshold else "UNKNOWN")
        return RecognitionResponse(requestId=request.requestId, status="COMPLETED", result=result, personId=best.personId if result == "MATCHED" else None, templateId=best.templateId if result == "MATCHED" else None, score=round(score, 6), modelVersion=settings.face_model_version, templateSetVersion=request.templateSetVersion, processingTimeMs=elapsed(), faceCount=1)

    @app.post("/internal/v1/enrollments", response_model=EnrollmentResponse, tags=["enrollment"], dependencies=[Depends(require_service_token)])
    async def enroll(image: UploadFile = File(...), metadata: str = Form(...)) -> EnrollmentResponse:
        started = time.perf_counter()
        request = parse_metadata(metadata)
        data = await read_image(image)
        try:
            faces = await extract_with_timeout(data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if len(faces) != 1:
            raise HTTPException(status_code=422, detail="enrollment requires exactly one face")
        return EnrollmentResponse(requestId=request.requestId, status="COMPLETED", modelVersion=settings.face_model_version, embedding=faces[0].embedding.astype(float).tolist(), faceCount=1, processingTimeMs=int((time.perf_counter() - started) * 1000))

    return app


app = build_app()
