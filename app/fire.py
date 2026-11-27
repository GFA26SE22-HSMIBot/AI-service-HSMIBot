from dataclasses import dataclass
import ast
import logging
import math
import time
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


@dataclass(frozen=True)
class FireDetectStats:
    """Per-frame decode/filter counts for debug + offline A/B (not used by alerts)."""
    input_size: int
    scale: float
    pad_x: int
    pad_y: int
    conf_threshold: float
    iou_threshold: float
    raw_candidates: int
    after_conf: int
    after_nms: int
    inference_ms: float
    model_name: str
    class_names: tuple[str, ...]
    # Top raw scores before conf filter (label, score) for diagnosing near-misses.
    top_raw: tuple[tuple[str, float], ...]
    input_mode: str = "letterbox"
    src_width: int = 0
    src_height: int = 0
    tensor_width: int = 0
    tensor_height: int = 0


class FireSmokeEngine:
    """Small ONNX Runtime adapter for the exported YOLOv8n fire/smoke model."""

    default_labels = ("smoke", "fire")

    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = None
        self.input_name = ""
        self.labels = self.default_labels
        self.model_name = ""
        self.model_path = ""
        self._input_dynamic = False
        self._fixed_hw: tuple[int, int] | None = None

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
        self.model_name = filename
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.labels = self._read_labels(metadata.get("names"))
        self._inspect_input_shape()
        if self.settings.fire_debug:
            logger.debug(
                "fire model input=%s dynamic=%s fixed_hw=%s output=%s names=%s",
                self.session.get_inputs()[0].shape,
                self._input_dynamic,
                self._fixed_hw,
                [item.shape for item in self.session.get_outputs()],
                self.labels,
            )

    def _inspect_input_shape(self) -> None:
        """Detect dynamic vs fixed NCHW input. Never invent a 320 fallback."""
        shape = list(self.session.get_inputs()[0].shape)
        # Expected [N,C,H,W]
        if len(shape) < 4:
            self._input_dynamic = True
            self._fixed_hw = None
            return
        h, w = shape[2], shape[3]
        h_dyn = not isinstance(h, int) or h <= 0
        w_dyn = not isinstance(w, int) or w <= 0
        self._input_dynamic = h_dyn or w_dyn
        self._fixed_hw = None if self._input_dynamic else (int(h), int(w))

    @property
    def loaded(self) -> bool:
        return self.session is not None

    @property
    def supports_native(self) -> bool:
        return bool(self._input_dynamic)

    def detect(self, image: bytes, input_size: int | None = None, *, input_mode: str | None = None):
        if not self.loaded:
            raise RuntimeError("fire model is not ready")
        frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("image is not a valid JPEG/PNG/WebP image")
        return self.detect_frame(frame, input_size=input_size, input_mode=input_mode)

    def detect_frame(
        self,
        frame: np.ndarray,
        input_size: int | None = None,
        *,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        return_stats: bool = False,
        input_mode: str | None = None,
    ):
        """Run YOLO on a BGR frame.

        ``input_mode``: ``letterbox`` (square imgsz) or ``native`` (pad-only to stride).
        Native requires a dynamic-input ONNX; mismatch raises — never falls back to 320.
        """
        if not self.loaded:
            raise RuntimeError("fire model is not ready")
        if frame is None or frame.size == 0:
            raise ValueError("image frame is empty")
        height, width = frame.shape[:2]
        conf_thr = float(self.settings.fire_confidence_threshold if conf_threshold is None else conf_threshold)
        iou_thr = float(self.settings.fire_iou_threshold if iou_threshold is None else iou_threshold)
        mode = (input_mode or "letterbox").strip().lower()
        if mode not in ("letterbox", "native"):
            raise ValueError(f"unknown fire input_mode: {mode}")

        if mode == "native":
            blob, scale, pad_x, pad_y, tensor_w, tensor_h = self._preprocess_native(frame)
            size = max(tensor_w, tensor_h)
        else:
            size = int(input_size or self.settings.fire_input_size)
            blob, scale, pad_x, pad_y = self._preprocess_letterbox(frame, input_size=size)
            tensor_w = tensor_h = size

        t0 = time.perf_counter()
        raw = self.session.run(None, {self.input_name: blob})[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0
        if self.settings.fire_debug:
            logger.debug("fire model output shape: %s", np.asarray(raw).shape)
        predictions = np.asarray(raw)
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise RuntimeError(f"unexpected fire model output shape: {predictions.shape}")
        channels = 4 + len(self.labels)
        if predictions.shape[0] == channels and predictions.shape[1] != channels:
            predictions = predictions.T

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        raw_candidates = 0
        top_raw: list[tuple[str, float]] = []
        for row in predictions:
            if row.size < 6:
                continue
            class_scores = row[4:4 + len(self.labels)]
            if class_scores.size != len(self.labels):
                continue
            raw_candidates += 1
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            label = self.labels[class_id] if class_id < len(self.labels) else f"cls{class_id}"
            top_raw.append((label, confidence))
            if confidence < conf_thr or class_id >= len(self.labels):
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

        top_raw.sort(key=lambda item: item[1], reverse=True)
        top_raw = top_raw[:5]
        after_conf = len(scores)

        detections: list[FireDetection] = []
        for class_id in sorted(set(class_ids)):
            indices = [index for index, value in enumerate(class_ids) if value == class_id]
            nms_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in (boxes[index] for index in indices)]
            kept = cv2.dnn.NMSBoxes(
                nms_boxes,
                [scores[index] for index in indices],
                conf_thr,
                iou_thr,
            )
            for kept_index in np.asarray(kept).reshape(-1).tolist() if len(kept) else []:
                index = indices[int(kept_index)]
                detections.append(
                    FireDetection(self.labels[class_id], class_id, round(scores[index], 6), tuple(boxes[index]))
                )
        # Vision product is fire-only: keep ONNX class table for scoring, drop smoke boxes.
        detections = [item for item in detections if item.label.strip().lower() == "fire"]
        detections.sort(key=lambda item: item.confidence, reverse=True)
        stats = FireDetectStats(
            input_size=size,
            scale=float(scale),
            pad_x=int(pad_x),
            pad_y=int(pad_y),
            conf_threshold=conf_thr,
            iou_threshold=iou_thr,
            raw_candidates=raw_candidates,
            after_conf=after_conf,
            after_nms=len(detections),
            inference_ms=round(inference_ms, 2),
            model_name=self.model_name or self.settings.fire_model_filename,
            class_names=tuple(self.labels),
            top_raw=tuple(top_raw),
            input_mode=mode,
            src_width=width,
            src_height=height,
            tensor_width=tensor_w,
            tensor_height=tensor_h,
        )
        if self.settings.fire_debug:
            for item in detections:
                logger.debug("Detected: %s, confidence=%.6f, bbox=%s", item.label, item.confidence, item.bbox)
            logger.info(
                "fire_debug mode=%s src=%dx%d tensor=%dx%d scale=%.4f pad=(%d,%d) raw=%s after_conf=%s "
                "after_nms=%s conf=%.3f iou=%.3f infer_ms=%.1f top_raw=%s",
                mode, width, height, tensor_w, tensor_h, scale, pad_x, pad_y,
                stats.raw_candidates, stats.after_conf, stats.after_nms,
                conf_thr, iou_thr, inference_ms, list(stats.top_raw),
            )
        if return_stats:
            return detections, (width, height), stats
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

    def _preprocess_letterbox(self, frame: np.ndarray, input_size: int | None = None) -> tuple[np.ndarray, float, int, int]:
        size = int(input_size or self.settings.fire_input_size)
        if size < 160 or size > 1280:
            raise ValueError(f"fire input_size out of range: {size}")
        if self._fixed_hw is not None and self._fixed_hw != (size, size):
            # Fixed export must match requested letterbox size — never silently switch to 320.
            raise RuntimeError(
                f"fire model fixed input {self._fixed_hw} incompatible with letterbox size {size}x{size}; "
                f"export matching imgsz or use LIVE_FIRE_INPUT_MODE=native with dynamic ONNX"
            )
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - resized.shape[1]) // 2
        pad_y = (size - resized.shape[0]) // 2
        canvas[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
        tensor = canvas[:, :, ::-1].astype(np.float32) / 255.0
        return np.transpose(tensor, (2, 0, 1))[None, ...], scale, pad_x, pad_y

    def _preprocess_native(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int, int, int]:
        """Pad-only to stride multiples. Content scale is always 1.0 (no resize/crop)."""
        if not self._input_dynamic:
            raise RuntimeError(
                f"native fire input requires dynamic ONNX; model {self.model_name!r} has fixed "
                f"shape {self._fixed_hw}. Export fire_smoke_yolov8n_dyn.onnx (dynamic=True). "
                f"Refusing automatic fallback to 320/letterbox."
            )
        stride = max(1, int(self.settings.live_fire_stride or 32))
        height, width = frame.shape[:2]
        if width < 32 or height < 32 or width > 4096 or height > 4096:
            raise ValueError(f"fire native frame size out of range: {width}x{height}")
        out_w = int(math.ceil(width / stride) * stride)
        out_h = int(math.ceil(height / stride) * stride)
        canvas = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
        # Top-left place content (pad right/bottom only) so bbox math stays simple: scale=1, pad=0,0
        # for content origin. Remaining pad is empty border.
        pad_x = 0
        pad_y = 0
        canvas[0:height, 0:width] = frame
        tensor = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(tensor, (2, 0, 1))[None, ...]
        return blob, 1.0, pad_x, pad_y, out_w, out_h

    # Back-compat alias used by older tests/scripts.
    def _preprocess(self, frame: np.ndarray, input_size: int | None = None) -> tuple[np.ndarray, float, int, int]:
        return self._preprocess_letterbox(frame, input_size=input_size)
