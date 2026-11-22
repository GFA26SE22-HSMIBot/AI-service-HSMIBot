from dataclasses import dataclass
import ast
import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass
class FireDetection:
    label: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]


class FireSmokeEngine:
    """Small ONNX Runtime adapter for the exported YOLOv8n fire/smoke model."""

    default_labels = ("smoke", "fire")

    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = None
        self.input_name = ""
        self.labels = self.default_labels

    def load(self, model_filename: str | None = None) -> None:
        filename = model_filename or self.settings.fire_model_filename
        model_path = Path(self.settings.fire_model_root) / "models" / self.settings.fire_model_name / filename
        if not model_path.is_file():
            raise FileNotFoundError(f"fire model is missing: {model_path}")
        options = ort.SessionOptions()
        threads = max(0, int(self.settings.fire_onnx_threads))
        if threads > 0:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=self.settings.provider_list,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.model_path = str(model_path)
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.labels = self._read_labels(metadata.get("names"))
        if self.settings.fire_debug:
            logger.debug("fire model input=%s output=%s names=%s metadata=%s", self.session.get_inputs()[0].shape, [item.shape for item in self.session.get_outputs()], self.labels, metadata)

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def detect(self, image: bytes, input_size: int | None = None) -> tuple[list[FireDetection], tuple[int, int]]:
        if not self.loaded:
            raise RuntimeError("fire model is not ready")
        frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("image is not a valid JPEG/PNG/WebP image")
        return self.detect_frame(frame, input_size=input_size)

    def detect_frame(self, frame: np.ndarray, input_size: int | None = None) -> tuple[list[FireDetection], tuple[int, int]]:
        if not self.loaded:
            raise RuntimeError("fire model is not ready")
        if frame is None or frame.size == 0:
            raise ValueError("image frame is empty")
        height, width = frame.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(frame, input_size=input_size)
        raw = self.session.run(None, {self.input_name: blob})[0]
        if self.settings.fire_debug:
            logger.debug("fire model output shape: %s", np.asarray(raw).shape)
        predictions = np.asarray(raw)
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise RuntimeError(f"unexpected fire model output shape: {predictions.shape}")
        # Raw YOLOv8 may be [channels, candidates] or [candidates, channels].
        # The channel count is 4 box values plus one score per class.
        channels = 4 + len(self.labels)
        if predictions.shape[0] == channels and predictions.shape[1] != channels:
            predictions = predictions.T

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        for row in predictions:
            if row.size < 6:
                continue
            # YOLOv8 raw detect output is [cx, cy, w, h, class_0, ...].
            # There is no YOLOv5-style objectness field at index 4.
            class_scores = row[4:4 + len(self.labels)]
            if class_scores.size != len(self.labels):
                continue
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < self.settings.fire_confidence_threshold or class_id >= len(self.labels):
                continue
            cx, cy, box_width, box_height = [float(value) for value in row[:4]]
            x1 = int(round((cx - box_width / 2 - pad_x) / scale))
            y1 = int(round((cy - box_height / 2 - pad_y) / scale))
            x2 = int(round((cx + box_width / 2 - pad_x) / scale))
            y2 = int(round((cy + box_height / 2 - pad_y) / scale))
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(confidence)
            class_ids.append(class_id)

        detections: list[FireDetection] = []
        for class_id in sorted(set(class_ids)):
            indices = [index for index, value in enumerate(class_ids) if value == class_id]
            nms_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in (boxes[index] for index in indices)]
            kept = cv2.dnn.NMSBoxes(
                nms_boxes,
                [scores[index] for index in indices],
                self.settings.fire_confidence_threshold,
                self.settings.fire_iou_threshold,
            )
            for kept_index in np.asarray(kept).reshape(-1).tolist() if len(kept) else []:
                index = indices[int(kept_index)]
                detections.append(FireDetection(self.labels[class_id], class_id, round(scores[index], 6), tuple(boxes[index])))
        detections.sort(key=lambda item: item.confidence, reverse=True)
        if self.settings.fire_debug:
            for item in detections:
                logger.debug("Detected: %s, confidence=%.6f, bbox=%s", item.label, item.confidence, item.bbox)
        return detections, (width, height)

    @classmethod
    def _read_labels(cls, raw_names: str | None) -> tuple[str, ...]:
        if not raw_names:
            return cls.default_labels
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                labels = tuple(str(parsed[index]) for index in sorted(parsed))
            elif isinstance(parsed, (list, tuple)):
                labels = tuple(str(item) for item in parsed)
            else:
                return cls.default_labels
            return labels or cls.default_labels
        except (ValueError, SyntaxError, TypeError):
            logger.warning("unable to parse fire model class names; using defaults")
            return cls.default_labels

    def _preprocess(self, frame: np.ndarray, input_size: int | None = None) -> tuple[np.ndarray, float, int, int]:
        size = int(input_size or self.settings.fire_input_size)
        if size < 160 or size > 1280:
            raise ValueError(f"fire input_size out of range: {size}")
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - resized.shape[1]) // 2
        pad_y = (size - resized.shape[0]) // 2
        canvas[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
        tensor = canvas[:, :, ::-1].astype(np.float32) / 255.0
        return np.transpose(tensor, (2, 0, 1))[None, ...], scale, pad_x, pad_y
