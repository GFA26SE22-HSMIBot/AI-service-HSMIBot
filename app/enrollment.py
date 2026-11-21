"""Validate one complete FE registration set using the loaded local face model."""

import hashlib
import logging

import cv2
import numpy as np

log = logging.getLogger("hsmibot.enrollment")


class EnrollmentRejected(ValueError):
    def __init__(self, code, slot, reason):
        super().__init__(reason)
        self.body = {"ok": False, "slot": slot, "code": code,
                     "message": f"Ảnh {slot}: {reason}" if slot else reason}


def embedding_for_slot(data: bytes, faces, slot, settings, set_size: int = 5):
    """Return (vector|None, digest). Skip/relaxed mode never rejects; missing face → None (NO_FACE)."""
    digest = hashlib.sha256(data or b"").digest()
    if getattr(settings, "enrollment_relaxed", False) or getattr(settings, "enrollment_skip_validation", False):
        usable = [f for f in (faces or []) if getattr(f, "embedding", None) is not None]
        if usable:
            face = max(usable, key=lambda f: float(getattr(f, "detection_score", 0.0) or 0.0))
            values = np.asarray(face.embedding, dtype=np.float32)
            if values.shape == (512,) and np.isfinite(values).all():
                norm = float(np.linalg.norm(values))
                if norm > 0:
                    log.info("enrollment_skip: slot=%s using detected face det=%.3f", slot, float(face.detection_score))
                    return (values / norm).astype(np.float32), digest
        log.warning("enrollment_skip: slot=%s no usable face; NO_FACE (no seeded vector)", slot)
        return None, digest
    return validate_photo(data, faces, slot, settings, set_size=set_size)


def _angle_slots(set_size: int) -> tuple[int | None, int | None]:
    """Return (left_slot, right_slot) for the enrollment set size."""
    if set_size == 3:
        return 2, 3  # visitor: front / left / right
    return 4, 5      # member: slots 4–5 are the required yaw pair


def validate_photo(data, faces, slot, settings, set_size: int = 5):
    if len(faces) != 1:
        raise EnrollmentRejected("FACE_COUNT_INVALID", slot, "Cần đúng một khuôn mặt rõ ràng.")
    face = faces[0]
    if not np.isfinite(face.detection_score) or face.detection_score < 0.65:
        raise EnrollmentRejected("FACE_DET_SCORE_LOW", slot, "Khuôn mặt chưa đủ rõ.")
    if min(face.bbox[2] - face.bbox[0], face.bbox[3] - face.bbox[1]) < settings.min_face_size:
        raise EnrollmentRejected("FACE_TOO_SMALL", slot, "Khuôn mặt quá nhỏ.")
    if not np.isfinite(face.quality) or face.quality < settings.min_quality_score:
        raise EnrollmentRejected("FACE_BLURRY", slot, "Ảnh chưa đủ rõ nét.")
    points = np.asarray(face.landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", slot, "Không xác định được điểm khuôn mặt.")
    eyes = points[1] - points[0]
    distance = float(np.linalg.norm(eyes))
    if distance < 5:
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", slot, "Điểm mắt không hợp lệ.")
    signed_offset = float(np.dot(points[2] - (points[0] + points[1]) / 2, eyes / distance) / distance)
    offset = abs(signed_offset)
    left_slot, right_slot = _angle_slots(set_size)
    if slot == 1 and offset > 0.18:
        raise EnrollmentRejected("FACE_NOT_FRONTAL", slot, "Ảnh gốc phải chính diện, nhìn thẳng.")
    if slot in (left_slot, right_slot) and not 0.10 <= offset <= 0.65:
        raise EnrollmentRejected("FACE_ANGLE_MISSING", slot, "Cần ảnh nghiêng nhẹ sang trái hoặc phải.")
    if slot == left_slot and signed_offset <= 0:
        raise EnrollmentRejected("FACE_ANGLE_MISSING", slot, "Cần ảnh nghiêng theo hướng trái đã chỉ dẫn.")
    if slot == right_slot and signed_offset >= 0:
        raise EnrollmentRejected("FACE_ANGLE_MISSING", slot, "Cần ảnh nghiêng theo hướng phải đã chỉ dẫn.")
    values = np.asarray(face.embedding, dtype=np.float32)
    if values.shape != (512,) or not np.isfinite(values).all() or not 0.99 <= np.linalg.norm(values) <= 1.01:
        raise EnrollmentRejected("FACE_EMBEDDING_INVALID", slot, "Không tạo được embedding hợp lệ.")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise EnrollmentRejected("FACE_IMAGE_INVALID", slot, "Ảnh JPEG/PNG không hợp lệ.")
    x1, y1, x2, y2 = face.bbox
    height, width = frame.shape[:2]
    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        raise EnrollmentRejected("FACE_IMAGE_INVALID", slot, "Vùng khuôn mặt không hợp lệ.")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Check the face crop, not the background. Configurable starting points, not calibrated accuracy.
    mean = float(gray.mean())
    if mean < settings.enrollment_min_brightness:
        raise EnrollmentRejected("FACE_TOO_DARK", slot, "Khuôn mặt quá tối, hãy tăng ánh sáng.")
    if mean > settings.enrollment_max_brightness:
        raise EnrollmentRejected("FACE_OVEREXPOSED", slot, "Khuôn mặt quá sáng, hãy giảm ánh sáng.")
    return values, hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).digest()
