"""Depth/IR gates for the Aurora 930 RGB-D stream.

These checks are conservative capture gates, not a certified anti-spoof system.
Depth is expected to be an aligned 16-bit image in millimetres; IR is an aligned
8-bit grayscale image.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Settings


def decode_depth(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError("depth must be an aligned 16-bit PNG")
    return image


def decode_ir(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise ValueError("ir must be an aligned grayscale image")
    return image


def _inner_crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    height, width = image.shape[:2]
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(width, x2), min(height, y2)
    if right <= left or bottom <= top:
        return image[:0, :0]
    margin_x = max(1, int((right - left) * 0.15))
    margin_y = max(1, int((bottom - top) * 0.15))
    return image[top + margin_y:bottom - margin_y, left + margin_x:right - margin_x]


def assess_modalities(depth: np.ndarray, ir: np.ndarray, bbox: tuple[int, int, int, int], settings: Settings) -> dict[str, object]:
    depth_crop = _inner_crop(depth, bbox)
    ir_crop = _inner_crop(ir, bbox)
    if depth_crop.size == 0 or ir_crop.size == 0:
        return {"passed": False, "distanceMm": None, "depthValid": False, "depthScore": 0.0,
                "irValid": False, "irScore": 0.0, "reasons": ["MODALITY_CROP_EMPTY"]}

    valid = depth_crop[(depth_crop >= settings.depth_min_mm) & (depth_crop <= settings.depth_max_mm)]
    valid_ratio = float(valid.size / depth_crop.size)
    depth_valid = valid_ratio >= settings.depth_min_valid_ratio
    distance = float(np.median(valid)) if valid.size else None
    distance_score = 0.0
    if distance is not None:
        distance_score = min(1.0, valid_ratio * min(
            (distance - settings.depth_min_mm) / max(1.0, settings.depth_min_mm * 0.25),
            (settings.depth_max_mm - distance) / max(1.0, settings.depth_max_mm * 0.25),
            1.0,
        ))

    ir_valid = float(np.count_nonzero(ir_crop >= settings.ir_min_value) / ir_crop.size) >= settings.ir_min_valid_ratio
    ir_mean = float(ir_crop.mean())
    ir_score = min(1.0, ir_valid * min(1.0, ir_mean / max(1.0, settings.ir_target_mean)))
    passed = depth_valid and ir_valid
    reasons = []
    if not depth_valid:
        reasons.append("DEPTH_INVALID_OR_OUT_OF_RANGE")
    if not ir_valid:
        reasons.append("IR_SIGNAL_TOO_LOW")
    return {
        "passed": passed,
        "distanceMm": round(distance, 1) if distance is not None else None,
        "depthValid": depth_valid,
        "depthScore": round(distance_score, 4),
        "depthValidRatio": round(valid_ratio, 4),
        "irValid": ir_valid,
        "irScore": round(float(ir_score), 4),
        "irMean": round(ir_mean, 2),
        "reasons": reasons,
        "method": "DEPTH_IR_HEURISTIC",
        "calibrated": False,
    }
