"""Unit tests for SCRFD yaw measurement and slot 4/5 direction rules."""

import numpy as np
import pytest

from app.config import Settings
from app.engine import FaceEmbedding
from app.enrollment import (
    EnrollmentRejected,
    measure_yaw,
    validate_photo,
)


def landmarks(nose_offset: float, eye_span: float = 80.0) -> np.ndarray:
    """Build 5-point landmarks with nose shifted along the inter-eye axis.

    nose_offset is the signed yaw proxy itself when eye_span is the eye distance:
    signed = (nose - mid) · unit_eyes / eye_distance.
    """
    mid = 100.0
    half = eye_span / 2.0
    left_eye = (mid - half, 60.0)
    right_eye = (mid + half, 60.0)
    nose = (mid + nose_offset * eye_span, 100.0)
    return np.array(
        [left_eye, right_eye, nose, (mid - half * 0.5, 140.0), (mid + half * 0.5, 140.0)],
        dtype=np.float32,
    )


def face_at(nose_offset: float, eye_span: float = 80.0) -> FaceEmbedding:
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    return FaceEmbedding(
        vector,
        (20, 20, 180, 180),
        0.9,
        0.99,
        landmarks(nose_offset, eye_span=eye_span),
    )


def settings(**overrides) -> Settings:
    base = dict(
        service_token="test",
        fire_enabled=False,
        enrollment_frontal_max=0.18,
        enrollment_yaw_min=0.08,
        enrollment_yaw_max=0.80,
    )
    base.update(overrides)
    return Settings(**base)


def png_bytes(color=(128, 128, 128)) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "nose_offset,expected_sign",
    [
        (0.0, 0.0),
        (0.15, 1.0),   # subject LEFT → image-right nose → positive
        (-0.15, -1.0),  # subject RIGHT → negative
        (0.35, 1.0),
        (-0.35, -1.0),
        (0.9, 1.0),
        (-0.9, -1.0),
    ],
)
def test_measure_yaw_is_symmetric_for_left_and_right(nose_offset, expected_sign):
    yaw = measure_yaw(landmarks(nose_offset))
    assert yaw.magnitude == pytest.approx(abs(nose_offset), abs=1e-6)
    if expected_sign == 0.0:
        assert yaw.signed == pytest.approx(0.0, abs=1e-6)
    else:
        assert np.sign(yaw.signed) == expected_sign
        assert yaw.signed == pytest.approx(nose_offset, abs=1e-6)


def test_measure_yaw_inflates_when_eyes_foreshorten():
    """Same nose pixel shift with smaller eye distance → larger |signed|."""
    wide = measure_yaw(landmarks(0.2, eye_span=80.0))
    # Rebuild with smaller span but same absolute nose pixel displacement (16 px).
    narrow_pts = landmarks(0.0, eye_span=40.0)
    narrow_pts[2, 0] = 100.0 + 16.0
    narrow = measure_yaw(narrow_pts)
    assert narrow.magnitude > wide.magnitude
    assert narrow.magnitude == pytest.approx(16.0 / 40.0, abs=1e-6)


@pytest.mark.parametrize("slot,offset,code", [
    (4, 0.03, "FACE_ANGLE_TOO_SMALL"),
    (5, -0.03, "FACE_ANGLE_TOO_SMALL"),
    (4, -0.25, "FACE_ANGLE_WRONG_SIDE"),  # turned right when left required
    (5, 0.25, "FACE_ANGLE_WRONG_SIDE"),   # turned left when right required
    (4, 0.95, "FACE_ANGLE_TOO_LARGE"),
    (5, -0.95, "FACE_ANGLE_TOO_LARGE"),
])
def test_slot_4_and_5_reject_with_specific_codes(slot, offset, code):
    with pytest.raises(EnrollmentRejected) as raised:
        validate_photo(png_bytes(), [face_at(offset)], slot, settings(), set_size=5)
    assert raised.value.body["code"] == code
    assert raised.value.body["slot"] == slot
    assert raised.value.body["message"].startswith(f"Ảnh {slot}:")


@pytest.mark.parametrize("slot,offset", [(4, 0.25), (5, -0.25), (4, 0.55), (5, -0.55)])
def test_slot_4_and_5_accept_mild_to_moderate_correct_yaw(slot, offset):
    vector, digest = validate_photo(png_bytes(), [face_at(offset)], slot, settings(), set_size=5)
    assert vector.shape == (512,)
    assert digest


def test_wrong_side_reported_before_too_large():
    """Strong yaw the wrong way must not be labeled as a vague magnitude miss."""
    with pytest.raises(EnrollmentRejected) as raised:
        validate_photo(png_bytes(), [face_at(-0.95)], 4, settings(), set_size=5)
    assert raised.value.body["code"] == "FACE_ANGLE_WRONG_SIDE"


def test_visitor_slots_2_and_3_use_same_left_right_convention():
    validate_photo(png_bytes(), [face_at(0.3)], 2, settings(), set_size=3)
    validate_photo(png_bytes(), [face_at(-0.3)], 3, settings(), set_size=3)
    with pytest.raises(EnrollmentRejected) as raised:
        validate_photo(png_bytes(), [face_at(-0.3)], 2, settings(), set_size=3)
    assert raised.value.body["code"] == "FACE_ANGLE_WRONG_SIDE"


def test_upper_band_accepts_values_between_old_065_and_new_080():
    """Regression: former 0.65 ceiling rejected moderate turns that foreshorten eyes."""
    validate_photo(png_bytes(), [face_at(0.72)], 4, settings(), set_size=5)
    validate_photo(png_bytes(), [face_at(-0.72)], 5, settings(), set_size=5)
