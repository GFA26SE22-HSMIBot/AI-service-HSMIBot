"""Optional third AI core; no face/fire inference or camera control dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading

import time
from typing import Callable

import cv2
import numpy as np

from .camera_stream import MjpegClient, received_at
from .person import PersonDetector
from .person_event import PersonEvent, PersonEventManager
from .person_source import ImageSourceSelector, brightness
from .fire_evidence_ring import EvidenceFrameRing

log = logging.getLogger("hsmibot.person")


@dataclass(frozen=True)
class PersonConfig:
    enabled: bool = False
    version: int = 0
    source_mode: str = "AUTO"
    sampling_fps: float = 1.0
    max_frame_age_seconds: float = 2.0

    def __post_init__(self):
        if self.version < 0:
            raise ValueError("invalid configuration version")
        if self.source_mode not in {"AUTO", "RGB", "IR"} or not .2 <= self.sampling_fps <= 5:
            raise ValueError("invalid person configuration")
        if not .1 <= self.max_frame_age_seconds <= 10:
            raise ValueError("invalid frame age")


class PersonWorker:
    def __init__(self, detector: PersonDetector, rgb,
                 *, ir_url: str = "", ir_key: str = "",
                 on_event: Callable[[PersonEvent, bytes, int, list[bytes]], None] | None = None, vision=None):
        self.detector = detector
        self.rgb = rgb
        self.ir_url = ir_url
        self.ir_key = ir_key
        self.on_event = on_event
        self._vision = vision
        self.selector = ImageSourceSelector()
        self.events = PersonEventManager()
        self._lock = threading.Lock()
        self._config = PersonConfig()
        self._generation = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ir_client = None
        self._last_seq = {"RGB": 0, "IR": 0}
        self._last_inference = 0.0
        self._status = "DISABLED"
        self._source = "RGB"
        self._last_latency_ms: float | None = None
        self._rings = {"RGB": EvidenceFrameRing(fps=5, seconds=8),
                       "IR": EvidenceFrameRing(fps=5, seconds=8)}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="person-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._stop_ir()

    def configure(self, config: PersonConfig) -> int:
        if config.enabled and getattr(self.detector, "session", True) is None:
            # A missing or incompatible artifact must not switch the worker ON.
            self.detector.load()
        with self._lock:
            self._generation += 1
            self._config = config
            self.events.reset()
            self.selector = ImageSourceSelector(max_age_seconds=config.max_frame_age_seconds)
            self._last_seq = {"RGB": 0, "IR": 0}
            self._rings = {"RGB": EvidenceFrameRing(fps=5, seconds=8),
                           "IR": EvidenceFrameRing(fps=5, seconds=8)}
            self._status = "STARTING" if config.enabled else "DISABLED"
            generation = self._generation
        if not config.enabled:
            self._stop_ir()
        return generation

    def status(self) -> dict[str, object]:
        with self._lock:
            return {"status": self._status, "source": self._source,
                    "enabled": self._config.enabled, "generation": self._generation,
                    "inferenceMs": self._last_latency_ms}

    def accepts_generation(self, generation: int) -> bool:
        """Event senders must recheck this immediately before network delivery."""
        with self._lock:
            return self._config.enabled and generation == self._generation

    def _start_ir(self) -> None:
        if self._ir_client is None and self.ir_url:
            client = MjpegClient(self.ir_url, self.ir_key, 3.0)
            self._ir_client = client
            client.start()

    def _stop_ir(self) -> None:
        client, self._ir_client = self._ir_client, None
        if client is not None:
            client.stop()

    def _run(self) -> None:
        while not self._stop.wait(.1):
            with self._lock:
                config, generation = self._config, self._generation
            if not config.enabled:
                continue
            now = time.monotonic()
            # Evidence capture continues between inference samples, with separate
            # source rings so a source switch can never mix color and IR frames.
            rgb_sample, _, rgb_sample_at = self.rgb.take_latest()
            if rgb_sample and now - rgb_sample_at <= config.max_frame_age_seconds:
                self._rings["RGB"].offer(rgb_sample, now)
            if self._ir_client is not None:
                ir_sample, _, ir_sample_at = self._ir_client.buffer.take_latest()
                if ir_sample and now - ir_sample_at <= config.max_frame_age_seconds:
                    self._rings["IR"].offer(ir_sample, now)
            if now - self._last_inference < 1 / config.sampling_fps:
                continue
            rgb_jpeg, rgb_seq, rgb_at = self.rgb.take_latest()
            if rgb_jpeg is None or now - rgb_at > config.max_frame_age_seconds:
                self._set_status(generation, "DEGRADED", "RGB")
                continue
            rgb_frame = cv2.imdecode(np.frombuffer(rgb_jpeg, np.uint8), cv2.IMREAD_COLOR)
            if rgb_frame is None:
                self._set_status(generation, "DEGRADED", "RGB")
                continue
            # Request IR only while it may be needed. The Pi endpoint itself must
            # avoid frame encode when there is no connected consumer.
            levels = brightness(rgb_frame)
            need_ir = (config.source_mode == "IR" or
                       (config.source_mode == "AUTO" and
                        sum((levels.mean < 40, levels.median < 30, levels.dark_ratio > .70)) >= 2))
            if need_ir:
                self._start_ir()
            elif self.selector.source != "IR":
                self._stop_ir()
            ir_jpeg, ir_seq, ir_at = (self._ir_client.buffer.take_latest() if self._ir_client
                                      else (None, 0, 0.0))
            choice = self.selector.choose(rgb_frame, now, rgb_at=rgb_at,
                                          ir_at=ir_at if ir_jpeg else None,
                                          mode=config.source_mode)
            source = choice.source
            jpeg, seq = (ir_jpeg, ir_seq) if source == "IR" else (rgb_jpeg, rgb_seq)
            if jpeg is None or seq == self._last_seq[source]:
                self._set_status(generation, "DEGRADED" if choice.degraded else "RUNNING", source)
                continue
            self._last_seq[source] = seq
            frame = (cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                     if source == "IR" else rgb_frame)
            if frame is None:
                self._set_status(generation, "DEGRADED", source)
                continue
            try:
                found, latency = self.detector.detect(frame)
            except Exception:
                log.exception("person inference failed")
                self._set_status(generation, "DEGRADED", source)
                continue
            self._last_inference = time.monotonic()
            with self._lock:
                if generation != self._generation or not self._config.enabled:
                    continue  # inference completed after an OFF/configuration change
                self._status = "DEGRADED" if choice.degraded else "RUNNING"
                self._source = source
                self._last_latency_ms = latency
                event = self.events.observe(self._last_inference, source, found)
            if self._vision is not None:
                height, width = frame.shape[:2]
                detections = []
                for index, detection in enumerate(found):
                    x1, y1, x2, y2 = detection.bbox
                    detections.append({
                        "type": "PERSON", "trackId": f"person-{index}", "confidence": detection.confidence,
                        "bbox": [x1 / width, y1 / height, x2 / width, y2 / height],
                    })
                captured_at = received_at(ir_at if source == "IR" else rgb_at)
                self._vision.publish("PERSON", source, f"{source.lower()}-{seq}", captured_at, detections)
            if event and self.on_event:
                # The callback must check the generation again at delivery time.
                # A queued network request may otherwise outlive OFF.
                try:
                    self.on_event(event, jpeg, generation, self._rings[source].snapshot(5))
                except Exception:
                    log.exception("person event delivery failed")

    def _set_status(self, generation: int, state: str, source: str) -> None:
        with self._lock:
            if generation == self._generation and self._config.enabled:
                self._status, self._source = state, source
