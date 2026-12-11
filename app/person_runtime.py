"""Backend-controlled Person core with bounded, fail-closed configuration sync."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import queue
import threading
import time
import uuid

import requests

from .config import Settings
from .person import PersonDetector
from .person_event import PersonEvent
from .person_worker import PersonConfig, PersonWorker
from .fire_evidence_ring import encode_mp4_from_jpegs

log = logging.getLogger("hsmibot.person_runtime")


class PersonRuntime:
    def __init__(self, settings: Settings, rgb_buffer, *, vision=None, dispatch=None):
        self._dispatch = dispatch
        self.settings = settings
        self._stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._send_thread: threading.Thread | None = None
        self._pending: queue.Queue[tuple[PersonEvent, bytes, int, list[bytes], dict | None]] = queue.Queue(maxsize=1)
        self._last_sync = 0.0
        self._sync_error: str | None = None
        self._version = -1
        detector = PersonDetector(settings.person_model_path)
        self.worker = PersonWorker(detector, rgb_buffer,
                                   ir_url=settings.person_ir_stream_url,
                                   ir_key=settings.person_ir_stream_key or settings.live_stream_key,
                                   on_event=self._enqueue, vision=vision)

    @property
    def _endpoint(self) -> str:
        return (f"{self.settings.live_backend_url.rstrip('/')}/api/gateway/robots/"
                f"{self.settings.live_robot_id}/person")

    @property
    def _headers(self) -> dict[str, str]:
        return {"X-Robot-Gateway-Key": self.settings.live_gateway_key}

    def start(self) -> None:
        self.worker.start()  # OFF until a valid Backend response arrives
        if not self.settings.live_backend_url or not self.settings.live_gateway_key or self.settings.live_robot_id <= 0:
            self._sync_error = "PERSON_CONFIG_UNAVAILABLE"
            return
        self._poll_thread = threading.Thread(target=self._poll, name="person-config", daemon=True)
        self._send_thread = threading.Thread(target=self._send, name="person-event", daemon=True)
        self._poll_thread.start()
        self._send_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.worker.configure(PersonConfig())
        self.worker.stop()
        for thread in (self._poll_thread, self._send_thread):
            if thread is not None:
                thread.join(timeout=5)

    def status(self) -> dict[str, object]:
        return {**self.worker.status(), "configVersion": self._version,
                "syncError": self._sync_error,
                "lastSyncAgeSeconds": round(time.monotonic() - self._last_sync, 1) if self._last_sync else None}

    def apply(self, payload: dict) -> None:
        if not isinstance(payload, dict) or payload.get("robotId") != self.settings.live_robot_id:
            raise ValueError("person config robot scope mismatch")
        version = payload.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise ValueError("invalid person config version")
        enabled = payload.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError("invalid person enabled state")
        config = PersonConfig(enabled=enabled, version=version,
                              source_mode=payload.get("sourceMode", "AUTO"),
                              sampling_fps=float(payload.get("samplingFps", 1)))
        if version < self._version:
            raise ValueError("stale person config version")
        if version != self._version:
            previous = self._version
            self._version = version
            try:
                self.worker.configure(config)
            except Exception:
                self._version = previous
                raise
        self._last_sync = time.monotonic()
        self._sync_error = None

    def _poll(self) -> None:
        interval = max(1.0, float(self.settings.person_config_poll_seconds))
        while not self._stop.is_set():
            try:
                response = requests.get(self._endpoint + "/config", headers=self._headers, timeout=(3, 5))
                response.raise_for_status()
                body = response.json()
                self.apply(body.get("data", body))
                state = self.worker.status()
                requests.post(self._endpoint + "/status", headers=self._headers,
                              json={"configVersion": self._version, "status": state["status"],
                                    "source": state["source"] if state["enabled"] else "NONE",
                                    "inferenceMs": state["inferenceMs"]}, timeout=(3, 5)).raise_for_status()
            except Exception as exc:  # noqa: BLE001
                self._sync_error = type(exc).__name__
                if self._last_sync and time.monotonic() - self._last_sync > max(15.0, interval * 3):
                    if self.worker.status()["enabled"]:
                        self.worker.configure(PersonConfig())
                    self._version = -1
                log.warning("Person configuration sync failed: %s", type(exc).__name__)
            self._stop.wait(interval)

    def _enqueue(self, event: PersonEvent, jpeg: bytes, generation: int, clip: list[bytes]) -> None:
        if not self.worker.accepts_generation(generation):
            return
        try:
            payload = self._payload(event) if self._dispatch is not None else None
            if payload is not None:
                files = {key: (None, value) for key, value in payload.items()}
                files["image"] = ("person.jpg", jpeg, "image/jpeg")
                self._dispatch.enqueue(payload["eventKey"], 3, self._endpoint + "/events", files,
                                       expected="imageStatus")
            self._pending.put_nowait((event, jpeg, generation, clip, payload))
        except queue.Full:
            log.warning("Person clip preparation queue full" if self._dispatch is not None
                        else "Person event send queue full; dropping event for retry on a new episode")

    def _payload(self, event: PersonEvent):
        return {
            "eventKey": str(uuid.uuid4()),
            "configVersion": str(self._version),
            "source": event.source,
            "confidence": str(event.detection.confidence),
            "bboxJson": json.dumps(event.detection.bbox),
            "detectedAt": datetime.now(timezone.utc).isoformat(),
        }

    def _send(self) -> None:
        while not self._stop.is_set():
            try:
                event, jpeg, generation, clip, payload = self._pending.get(timeout=.2)
            except queue.Empty:
                continue
            if not self.worker.accepts_generation(generation):
                continue
            if payload is not None:
                self._enqueue_video(payload, generation, clip)
                continue
            payload = self._payload(event)
            delivered = False
            for attempt in range(3):
                if not self.worker.accepts_generation(generation) or self._stop.is_set():
                    break
                try:
                    response = requests.post(self._endpoint + "/events", headers=self._headers,
                                             data=payload, files={"image": ("person.jpg", jpeg, "image/jpeg")},
                                             timeout=(3, 10))
                    response.raise_for_status()
                    result = response.json().get("data", {})
                    if result.get("imageStatus") != "AVAILABLE":
                        raise RuntimeError("person image evidence unavailable")
                    delivered = True
                    break
                except Exception as exc:  # noqa: BLE001
                    status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
                    log.warning("Person event delivery attempt %d failed: %s%s", attempt + 1,
                                type(exc).__name__, f" HTTP {status}" if status is not None else "")
                    if self._stop.wait(1):
                        break
            if delivered and len(clip) >= 2 and self.worker.accepts_generation(generation):
                try:
                    mp4 = encode_mp4_from_jpegs(clip, fps=5)
                    if mp4 and self.worker.accepts_generation(generation):
                        for attempt in range(3):
                            if not self.worker.accepts_generation(generation) or self._stop.is_set():
                                break
                            try:
                                response = requests.post(
                                    self._endpoint + "/events/" + payload["eventKey"] + "/video",
                                    headers=self._headers, data={"configVersion": payload["configVersion"]},
                                    files={"video": ("person.mp4", mp4, "video/mp4")}, timeout=(3, 20))
                                response.raise_for_status()
                                if response.json().get("data", {}).get("uploadStatus") != "AVAILABLE":
                                    raise RuntimeError("person video evidence unavailable")
                                break
                            except Exception:
                                if attempt == 2:
                                    raise
                                self._stop.wait(1)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Person video evidence upload failed: %s", type(exc).__name__)


    def _enqueue_video(self, payload, generation, clip):
        if len(clip) < 2:
            return
        try:
            mp4 = encode_mp4_from_jpegs(clip, fps=5)
            if mp4 and self.worker.accepts_generation(generation):
                event_key = payload["eventKey"]
                self._dispatch.enqueue(event_key + ":video", 4, self._endpoint + "/events/" + event_key + "/video", {
                    "configVersion": (None, payload["configVersion"]),
                    "video": ("person.mp4", mp4, "video/mp4"),
                }, expected="uploadStatus", dependency=event_key)
        except Exception:
            log.exception("Could not prepare person video")
