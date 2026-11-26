"""Validate one complete FE registration set using the loaded local face model."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("hsmibot.enrollment")

# InsightFace / SCRFD-10G-KPS five-point order (image coordinates):
#   0 = eye on the viewer's left, 1 = eye on the viewer's right,
#   2 = nose tip, 3 = mouth left, 4 = mouth right.
# When the subject turns their head toward their LEFT shoulder, the nose moves
# toward the RIGHT of the image → signed_yaw > 0. Subject's RIGHT → signed_yaw < 0.


class EnrollmentRejected(ValueError):
    def __init__(self, code, slot, reason):
        super().__init__(reason)
        self.body = {"ok": False, "slot": slot, "code": code,
                     "message": f"Ảnh {slot}: {reason}" if slot else reason}


@dataclass(frozen=True)
class YawMeasure:
    """Nose offset along the inter-eye axis, normalized by eye distance."""

    signed: float
    magnitude: float
    eye_distance: float


def measure_yaw(landmarks: np.ndarray) -> YawMeasure:
    """Return signed yaw proxy from 5 SCRFD landmarks.

    signed > 0 → nose shifted toward image-right → subject's head turned LEFT.
    signed < 0 → subject's head turned RIGHT.
    Magnitude grows with yaw and also as inter-eye distance foreshortens, so
    near-profile faces can exceed ~0.8–1.0 even when the visual angle is only
    moderate-to-strong.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", 0, "Không xác định được điểm khuôn mặt.")
    eyes = points[1] - points[0]
    distance = float(np.linalg.norm(eyes))
    if distance < 5:
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", 0, "Điểm mắt không hợp lệ.")
    signed = float(np.dot(points[2] - (points[0] + points[1]) / 2.0, eyes / distance) / distance)
    return YawMeasure(signed=signed, magnitude=abs(signed), eye_distance=distance)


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
    """Return (left_slot, right_slot) for the enrollment set size.

    Left/right mean the SUBJECT's left/right (not the camera operator's).
    """
    if set_size == 3:
        return 2, 3  # visitor: front / left / right
    return 4, 5      # member: slots 4–5 are the required yaw pair


def _yaw_thresholds(settings) -> tuple[float, float, float]:
    """(frontal_max, yaw_min, yaw_max) — configurable, with safe defaults."""
    frontal = float(getattr(settings, "enrollment_frontal_max", 0.18) or 0.18)
    yaw_min = float(getattr(settings, "enrollment_yaw_min", 0.08) or 0.08)
    yaw_max = float(getattr(settings, "enrollment_yaw_max", 0.80) or 0.80)
    return frontal, yaw_min, yaw_max


def _reject_yaw(slot: int, left_slot: int | None, right_slot: int | None, yaw: YawMeasure,
                yaw_min: float, yaw_max: float) -> None:
    """Reject yaw slots with distinct codes: too small / wrong side / too large.

    Order matters: report wrong side before "too large" so a strong turn the
    wrong way is not mislabeled as a vague magnitude failure.
    """
    if slot not in (left_slot, right_slot):
        return
    want = "left" if slot == left_slot else "right"
    if yaw.magnitude < yaw_min:
        log.info(
            "enrollment_reject slot=%s code=FACE_ANGLE_TOO_SMALL want=%s signed=%+.3f abs=%.3f "
            "eye_d=%.1f band=[%.2f,%.2f]",
            slot, want, yaw.signed, yaw.magnitude, yaw.eye_distance, yaw_min, yaw_max,
        )
        raise EnrollmentRejected(
            "FACE_ANGLE_TOO_SMALL", slot,
            "Xoay mặt còn quá ít (~20–40°). Vẫn nhìn gần về phía camera và giữ thấy cả hai mắt.",
        )
    if slot == left_slot and yaw.signed <= 0:
        log.info(
            "enrollment_reject slot=%s code=FACE_ANGLE_WRONG_SIDE want=left signed=%+.3f abs=%.3f eye_d=%.1f",
            slot, yaw.signed, yaw.magnitude, yaw.eye_distance,
        )
        raise EnrollmentRejected(
            "FACE_ANGLE_WRONG_SIDE", slot,
            "Sai hướng: cần xoay mặt sang TRÁI của người trong ảnh (vai trái), không phải trái màn hình.",
        )
    if slot == right_slot and yaw.signed >= 0:
        log.info(
            "enrollment_reject slot=%s code=FACE_ANGLE_WRONG_SIDE want=right signed=%+.3f abs=%.3f eye_d=%.1f",
            slot, yaw.signed, yaw.magnitude, yaw.eye_distance,
        )
        raise EnrollmentRejected(
            "FACE_ANGLE_WRONG_SIDE", slot,
            "Sai hướng: cần xoay mặt sang PHẢI của người trong ảnh (vai phải), không phải phải màn hình.",
        )
    if yaw.magnitude > yaw_max:
        log.info(
            "enrollment_reject slot=%s code=FACE_ANGLE_TOO_LARGE want=%s signed=%+.3f abs=%.3f "
            "eye_d=%.1f band=[%.2f,%.2f]",
            slot, want, yaw.signed, yaw.magnitude, yaw.eye_distance, yaw_min, yaw_max,
        )
        raise EnrollmentRejected(
            "FACE_ANGLE_TOO_LARGE", slot,
            "Xoay mặt quá nhiều (gần nghiêng ngang). Chỉ cần nghiêng nhẹ ~20–40°, vẫn thấy cả hai mắt.",
        )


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
    if face.landmarks is None:
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", slot, "Không xác định được điểm khuôn mặt.")
    try:
        yaw = measure_yaw(face.landmarks)
    except EnrollmentRejected as rejected:
        # Re-bind slot onto landmark failures measured before slot context.
        raise EnrollmentRejected(rejected.body["code"], slot, rejected.body["message"].split(": ", 1)[-1]) from None

    frontal_max, yaw_min, yaw_max = _yaw_thresholds(settings)
    left_slot, right_slot = _angle_slots(set_size)
    role = (
        "front" if slot == 1
        else "left" if slot == left_slot
        else "right" if slot == right_slot
        else "free"
    )
    log.info(
        "enrollment_yaw slot=%s role=%s signed=%+.3f abs=%.3f eye_d=%.1f "
        "frontal_max=%.2f yaw_band=[%.2f,%.2f] det=%.3f quality=%.3f",
        slot, role, yaw.signed, yaw.magnitude, yaw.eye_distance,
        frontal_max, yaw_min, yaw_max, float(face.detection_score), float(face.quality),
    )

    if slot == 1 and yaw.magnitude > frontal_max:
        log.info(
            "enrollment_reject slot=%s code=FACE_NOT_FRONTAL signed=%+.3f abs=%.3f frontal_max=%.2f",
            slot, yaw.signed, yaw.magnitude, frontal_max,
        )
        raise EnrollmentRejected("FACE_NOT_FRONTAL", slot, "Ảnh gốc phải chính diện, nhìn thẳng.")

    _reject_yaw(slot, left_slot, right_slot, yaw, yaw_min, yaw_max)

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
