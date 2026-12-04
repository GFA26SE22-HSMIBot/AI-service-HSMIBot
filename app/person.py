"""Independent COCO YOLOv8 person inference on CPU.

The exported model is provisioned separately. Class 0 is the COCO ``person``
class; no face identity or fire output is consulted here.
"""
from __future__ import annotations

from dataclasses import dataclass
import ast
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class PersonDetection:
    confidence: float
    bbox: tuple[int, int, int, int]


class PersonDetector:
    def __init__(self, path: str | Path, *, input_size: int = 320,
                 confidence: float = 0.5, iou: float = 0.45, threads: int = 1):
        if input_size < 160 or input_size > 1280 or input_size % 32:
            raise ValueError("input_size must be a multiple of 32 in [160, 1280]")
        if not 0 < confidence <= 1 or not 0 < iou <= 1 or threads < 1:
            raise ValueError("invalid person inference settings")
        self.path = Path(path)
        self.input_size = input_size
        self.confidence = confidence
        self.iou = iou
        self.threads = threads
        self.session = None
        self.input_name = ""

    def load(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(self.path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        shape = session.get_inputs()[0].shape
        if len(shape) != 4 or (isinstance(shape[2], int) and shape[2] != self.input_size) or (
                isinstance(shape[3], int) and shape[3] != self.input_size):
            raise ValueError(f"person model input {shape} does not match {self.input_size}x{self.input_size}")
        names = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get("names", "{}"))
        if not isinstance(names, dict) or names.get(0) != "person" or len(names) != 80:
            raise ValueError("person model must have COCO 80-class metadata with class 0 = person")
        self.input_name = session.get_inputs()[0].name
        self.session = session

    def detect(self, frame: np.ndarray) -> tuple[list[PersonDetection], float]:
        if self.session is None:
            raise RuntimeError("person model is not loaded")
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected BGR image")
        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        canvas = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        pad_x = (self.input_size - resized.shape[1]) // 2
        pad_y = (self.input_size - resized.shape[0]) // 2
        canvas[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        started = time.perf_counter()
        raw = np.asarray(self.session.run(None, {self.input_name: blob})[0])
        latency_ms = (time.perf_counter() - started) * 1000
        if raw.ndim != 3 or raw.shape[0] != 1:
            raise ValueError(f"unexpected YOLO output shape {raw.shape}")
        rows = raw[0]
        if rows.shape[0] == 84:
            rows = rows.T
        if rows.ndim != 2 or rows.shape[1] != 84:
            raise ValueError(f"expected COCO YOLOv8 84-channel output, got {raw.shape}")
        boxes: list[list[int]] = []
        scores: list[float] = []
        for row in rows:
            score = float(row[4])
            if not np.isfinite(score) or score < self.confidence:
                continue
            cx, cy, bw, bh = map(float, row[:4])
            if not all(np.isfinite((cx, cy, bw, bh))):
                continue
            x1 = max(0, min(width, round((cx - bw / 2 - pad_x) / scale)))
            y1 = max(0, min(height, round((cy - bh / 2 - pad_y) / scale)))
            x2 = max(0, min(width, round((cx + bw / 2 - pad_x) / scale)))
            y2 = max(0, min(height, round((cy + bh / 2 - pad_y) / scale)))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
        if not boxes:
            return [], latency_ms
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, self.iou)
        return [PersonDetection(scores[int(i)], (boxes[int(i)][0], boxes[int(i)][1],
                                                 boxes[int(i)][0] + boxes[int(i)][2],
                                                 boxes[int(i)][1] + boxes[int(i)][3]))
                for i in np.asarray(indices).reshape(-1)], latency_ms
