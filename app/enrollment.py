"""Validate one complete FE registration set using the loaded local face model."""

import hashlib

import cv2
import numpy as np


class EnrollmentRejected(ValueError):
    def __init__(self, code, slot, reason):
        super().__init__(reason)
        self.body = {"ok": False, "slot": slot, "code": code,
                     "message": f"Ảnh {slot}: {reason}" if slot else reason}


def validate_photo(data, faces, slot, settings):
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
    # A scale/roll-independent five-landmark heuristic, not a calibrated yaw
    # measurement. FE's ~30 degree hint is guidance, not an asserted angle.
    eyes = points[1] - points[0]
    distance = float(np.linalg.norm(eyes))
    if distance < 5:
        raise EnrollmentRejected("FACE_LANDMARKS_INVALID", slot, "Điểm mắt không hợp lệ.")
    offset = abs(float(np.dot(points[2] - (points[0] + points[1]) / 2, eyes / distance) / distance))
    if slot == 1 and offset > 0.18:
        raise EnrollmentRejected("FACE_NOT_FRONTAL", slot, "Ảnh gốc phải chính diện, nhìn thẳng.")
    if slot in (4, 5) and not 0.10 <= offset <= 0.65:
        raise EnrollmentRejected("FACE_ANGLE_MISSING", slot, "Cần ảnh nghiêng nhẹ sang trái hoặc phải.")
    values = np.asarray(face.embedding, dtype=np.float32)
    if values.shape != (512,) or not np.isfinite(values).all() or not 0.99 <= np.linalg.norm(values) <= 1.01:
        raise EnrollmentRejected("FACE_EMBEDDING_INVALID", slot, "Không tạo được embedding hợp lệ.")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise EnrollmentRejected("FACE_IMAGE_INVALID", slot, "Ảnh JPEG/PNG không hợp lệ.")
    return values, hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).digest()
