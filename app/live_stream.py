"""Continuous MJPEG live recognition — runs inside AI-service-HSMIBot (not a separate repo).

Pi stream → latest frame → FaceEngine → Backend gallery match → ingest events.
Opt-in via LIVE_STREAM_ENABLED=true. FACE-04 Mission evidence stays on Backend.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np
import requests

from .config import Settings
from .engine import FaceEngine
from .tracking import FaceTracker, TrackedFace

log = logging.getLogger("hsmibot.live_stream")
_TOKEN_PROJECTION = np.random.default_rng(490).standard_normal((64, 512), dtype=np.float32)


@dataclass(frozen=True)
class GalleryEntry:
    subject_kind: str
    subject_id: int
    display_name: str
    vector: np.ndarray
    valid_until: Optional[datetime] = None


@dataclass(frozen=True)
class MatchResult:
    status: str
    reason: str
    entry: Optional[GalleryEntry]
    similarity: Optional[float]
    margin: Optional[float]


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._seq = 0

    def offer(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._seq += 1

    def take_if_newer(self, after_seq: int) -> tuple[Optional[bytes], int]:
        with self._lock:
            if self._seq <= after_seq or self._jpeg is None:
                return None, after_seq
            return self._jpeg, self._seq


class MjpegClient:
    def __init__(self, url: str, secret: str, reconnect_sec: float) -> None:
        self._url = url
        self._secret = secret
        self._reconnect_sec = reconnect_sec
        self.buffer = LatestFrameBuffer()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="live-mjpeg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._consume_once()
            except Exception as exc:  # noqa: BLE001
                log.warning("MJPEG disconnected (%s); retry in %.1fs", type(exc).__name__, self._reconnect_sec)
            if self._stop.wait(self._reconnect_sec):
                return

    def _consume_once(self) -> None:
        headers = {"Accept": "multipart/x-mixed-replace"}
        if self._secret:
            headers["X-Robot-Camera-Key"] = self._secret
        with requests.get(self._url, headers=headers, stream=True, timeout=(5, 30)) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"stream HTTP {resp.status_code}")
            boundary = _boundary(resp.headers.get("Content-Type", ""))
            if not boundary:
                raise RuntimeError("not multipart/x-mixed-replace")
            marker = b"--" + boundary.encode("ascii", "ignore")
            buf = b""
            for chunk in resp.iter_content(chunk_size=65536):
                if self._stop.is_set():
                    return
                if not chunk:
                    time.sleep(0.01)
                    continue
                buf += chunk
                while True:
                    start = buf.find(marker)
                    if start < 0:
                        if len(buf) > 2_000_000:
                            buf = buf[-65536:]
                        break
                    next_start = buf.find(marker, start + len(marker))
                    if next_start < 0:
                        if start > 0:
                            buf = buf[start:]
                        break
                    part = buf[start + len(marker) : next_start]
                    buf = buf[next_start:]
                    jpeg = _jpeg_from_part(part)
                    if jpeg:
                        self.buffer.offer(jpeg)


def _boundary(content_type: str) -> Optional[str]:
    if "multipart/x-mixed-replace" not in content_type.lower():
        return None
    for piece in content_type.split(";"):
        piece = piece.strip()
        if piece.lower().startswith("boundary="):
            value = piece.split("=", 1)[1].strip().strip('"').strip("'")
            return value.lstrip("-") if value.startswith("--") else value
    return None


def _jpeg_from_part(part: bytes) -> Optional[bytes]:
    if part.startswith(b"\r\n"):
        part = part[2:]
    elif part.startswith(b"\n"):
        part = part[1:]
    header_end = part.find(b"\r\n\r\n")
    if header_end < 0:
        return None
    headers = part[:header_end].decode("latin-1", "replace")
    body = part[header_end + 4 :]
    length = None
    for line in headers.split("\r\n"):
        if line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    if length is None or length <= 0 or length > 4_000_000:
        soi = body.find(b"\xff\xd8")
        eoi = body.find(b"\xff\xd9")
        if soi < 0 or eoi < soi:
            return None
        return body[soi : eoi + 2]
    body = body[:length]
    return body if body.startswith(b"\xff\xd8") else None


def _parse_instant(value) -> Optional[datetime]:
    if value is None or value == "":
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("gallery expiry must include timezone")
    return parsed.astimezone(timezone.utc)


def match_gallery(
    embedding: np.ndarray,
    gallery: List[GalleryEntry],
    known_min: float,
    known_margin: float,
    unknown_max: float,
) -> MatchResult:
    if embedding is None or embedding.size != 512:
        return MatchResult("UNVERIFIED", "NO_USABLE_FACE", None, None, None)
    now = datetime.now(timezone.utc)
    gallery = [entry for entry in gallery if entry.valid_until is None or entry.valid_until > now]
    if not gallery:
        return MatchResult("UNVERIFIED", "GALLERY_EMPTY", None, None, None)
    best_by: dict[str, tuple[float, GalleryEntry]] = {}
    for entry in gallery:
        sim = float(np.dot(embedding, entry.vector))
        key = f"{entry.subject_kind}:{entry.subject_id}"
        prev = best_by.get(key)
        if prev is None or sim > prev[0]:
            best_by[key] = (sim, entry)
    ranked = sorted(best_by.values(), key=lambda x: x[0], reverse=True)
    best, winner = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    margin = best - second
    if best >= known_min and margin >= known_margin:
        status = "VISITOR" if winner.subject_kind == "VISITOR" else "KNOWN"
        return MatchResult(status, "MATCH", winner, round(best, 4), round(margin, 4))
    if best <= unknown_max:
        return MatchResult("UNKNOWN", "NO_MATCH", None, round(best, 4), round(margin, 4))
    return MatchResult("UNVERIFIED", "AMBIGUOUS", None, round(best, 4), round(margin, 4))


class LiveStreamWorker:
    """Background thread owned by the Face AI process."""

    def __init__(self, settings: Settings, engine: FaceEngine) -> None:
        self._settings = settings
        self._engine = engine
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mjpeg: Optional[MjpegClient] = None
        self._gallery: List[GalleryEntry] = []
        self._gallery_version = ""
        self._gallery_at = 0.0
        self._tracker = FaceTracker(
            settings.live_track_iou_threshold,
            settings.live_track_ttl_sec,
            settings.live_identity_vote_window,
        )
        self._outbound = ThreadPoolExecutor(max_workers=2, thread_name_prefix="face-outbound")

    def start(self) -> None:
        if not self._settings.live_stream_enabled:
            log.info("Live stream recognition off (LIVE_STREAM_ENABLED=false)")
            return
        if not self._settings.live_stream_url or not self._settings.live_backend_url:
            log.error("Live stream enabled but LIVE_STREAM_URL / LIVE_BACKEND_URL missing")
            return
        if self._settings.live_robot_id <= 0 or not self._settings.live_gateway_key:
            log.error("Live stream enabled but LIVE_ROBOT_ID / LIVE_GATEWAY_KEY missing")
            return
        self._mjpeg = MjpegClient(
            self._settings.live_stream_url,
            self._settings.live_stream_key,
            self._settings.live_reconnect_sec,
        )
        self._mjpeg.start()
        self._thread = threading.Thread(target=self._loop, name="live-recognition", daemon=True)
        self._thread.start()
        log.info(
            "Live recognition started robot=%s fps=%.2f stream=%s",
            self._settings.live_robot_id,
            self._settings.live_sample_fps,
            self._settings.live_stream_url,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._mjpeg is not None:
            self._mjpeg.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._outbound.shutdown(wait=False, cancel_futures=True)

    def _refresh_gallery(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._gallery_at < self._settings.live_gallery_refresh_sec:
            return
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/gallery"
        )
        try:
            resp = requests.get(
                url,
                headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key, "Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code != 200:
                log.warning("Gallery HTTP %s", resp.status_code)
                self._gallery = []
                self._gallery_version = ""
                self._gallery_at = now
                return
            body = resp.json()
            data = body.get("data") or body
            if int(data.get("robotId") or 0) != self._settings.live_robot_id:
                raise ValueError("gallery robot scope mismatch")
            version = data.get("version") or ""
            if data.get("modelFingerprint") != self._engine.model_fingerprint:
                raise ValueError("gallery model fingerprint mismatch")
            parsed: List[GalleryEntry] = []
            for item in data.get("entries") or []:
                raw = base64.b64decode(item["embeddingBase64"])
                vec = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                if vec.size != 512 or not np.isfinite(vec).all():
                    raise ValueError("invalid gallery embedding")
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-12:
                    raise ValueError("zero gallery embedding")
                vec /= norm
                parsed.append(GalleryEntry(
                    subject_kind=item["subjectKind"],
                    subject_id=int(item["subjectId"]),
                    display_name=item.get("displayName") or "",
                    vector=vec,
                    valid_until=_parse_instant(item.get("validUntil")),
                ))
            self._gallery = parsed
            self._gallery_version = version
            self._gallery_at = now
            log.info("Gallery synced version=%s entries=%d", (version or "-")[:8], len(parsed))
        except Exception as exc:  # noqa: BLE001
            log.warning("Gallery refresh failed: %s", type(exc).__name__)
            # A revoked identity must never survive indefinitely in a stale cache.
            self._gallery = []
            self._gallery_version = ""
            self._gallery_at = now

    def _ingest(
        self, result: MatchResult, evidence: Optional[bytes], bbox, fingerprint: str,
        track_id: Optional[str] = None, subject_token: Optional[str] = None,
    ) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/events"
        )
        subject = result.entry.subject_id if result.entry else "none"
        kind = result.entry.subject_kind if result.entry else "none"
        event_key = f"live:{result.status}:{kind}:{subject}:{int(time.time()) // 60}:{uuid.uuid4().hex[:8]}"
        data = {
            "eventKey": event_key,
            "status": result.status,
            "reason": result.reason,
            "modelFingerprint": fingerprint,
            "capturedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        if track_id:
            data["trackId"] = track_id
        if subject_token:
            data["subjectToken"] = subject_token
        if result.entry is not None:
            data["subjectKind"] = result.entry.subject_kind
            data["subjectId"] = str(result.entry.subject_id)
            data["displayName"] = result.entry.display_name
        if result.similarity is not None:
            data["similarity"] = str(result.similarity)
        if result.margin is not None:
            data["margin"] = str(result.margin)
        if bbox is not None:
            data["bboxJson"] = str(list(bbox)).replace("'", '"')
        # Always multipart: BE /events only consumes MULTIPART_FORM_DATA. Sending
        # application/x-www-form-urlencoded (files=None) falls through Security → 401.
        files = {key: (None, value) for key, value in data.items()}
        if evidence:
            files["evidence"] = ("evidence.jpg", evidence, "image/jpeg")
        resp = requests.post(
            url,
            headers={"X-Robot-Gateway-Key": self._settings.live_gateway_key},
            files=files,
            timeout=20,
        )
        if resp.status_code >= 300:
            log.warning("Ingest HTTP %s: %s", resp.status_code, resp.text[:200])
        else:
            log.info("Ingested %s (%s)", result.status, result.reason)

    def _relay_tracks(self, tracked: list[TrackedFace], width: int, height: int, captured_at: str) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/tracks"
        )
        items = []
        for item in tracked:
            face, result = item.face, item.result
            x1, y1, x2, y2 = [float(v) for v in face.bbox]
            track = {
                "trackId": item.track.track_id,
                "status": result.status,
                "reason": result.reason,
                "displayName": result.entry.display_name if result.entry else "",
                "similarity": result.similarity,
                "margin": result.margin,
                "bbox": [
                    max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, y1 / height)),
                    max(0.0, min(1.0, x2 / width)), max(0.0, min(1.0, y2 / height)),
                ],
                "quality": max(0.0, min(1.0, float(face.quality))),
            }
            if result.entry is not None:
                track["subjectKind"] = result.entry.subject_kind
                track["subjectId"] = result.entry.subject_id
            items.append(track)
        payload = {
            "capturedAt": captured_at,
            "frameId": uuid.uuid4().hex,
            "galleryVersion": self._gallery_version or "empty",
            "modelFingerprint": self._engine.model_fingerprint,
            "tracks": items,
        }
        resp = requests.post(url, json=payload, headers={
            "X-Robot-Gateway-Key": self._settings.live_gateway_key,
            "Content-Type": "application/json",
        }, timeout=5)
        if resp.status_code >= 300:
            log.warning("Track relay HTTP %s", resp.status_code)

    def _heartbeat(self, track_id: str, observed_at: str) -> None:
        url = (
            f"{self._settings.live_backend_url.rstrip('/')}"
            f"/api/gateway/robots/{self._settings.live_robot_id}/live-recognition/presence"
        )
        requests.post(url, json={"tracks": [{"trackId": track_id, "observedAt": observed_at}]}, headers={
            "X-Robot-Gateway-Key": self._settings.live_gateway_key,
            "Content-Type": "application/json",
        }, timeout=5).raise_for_status()

    def _loop(self) -> None:
        assert self._mjpeg is not None
        seq = 0
        interval = 1.0 / max(0.2, min(self._settings.live_sample_fps, 3.0))
        self._refresh_gallery(force=True)
        while not self._stop.is_set():
            started = time.monotonic()
            self._refresh_gallery()
            jpeg, seq = self._mjpeg.buffer.take_if_newer(seq)
            if jpeg is None:
                time.sleep(0.05)
                continue
            try:
                faces = self._engine.extract(jpeg)
            except Exception as exc:  # noqa: BLE001
                log.warning("Extract failed: %s", type(exc).__name__)
                _sleep_remaining(started, interval)
                continue

            fingerprint = self._engine.model_fingerprint
            detections = []
            for face in faces:
                if face.quality < self._settings.min_quality_score or face.embedding is None:
                    result = MatchResult("UNVERIFIED", "NO_USABLE_FACE", None, None, None)
                else:
                    result = match_gallery(
                        face.embedding, self._gallery,
                        self._settings.live_known_min_similarity,
                        self._settings.live_known_min_margin,
                        self._settings.live_unknown_max_similarity,
                    )
                detections.append((face, result))
            tracked = self._tracker.update(detections, jpeg)
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            if frame is not None:
                height, width = frame.shape[:2]
                self._outbound.submit(self._safe_relay, tracked, width, height, captured_at)
            now = time.monotonic()
            for item in tracked:
                stable = self._tracker.stable_for(item.track)
                unknown_ready = (item.result.status == "UNKNOWN"
                    and item.track.hits >= self._settings.live_unknown_min_hits
                    and stable >= self._settings.live_unknown_stable_sec)
                unverified_ready = (item.result.status == "UNVERIFIED"
                    and self._settings.live_report_unverified
                    and stable >= self._settings.live_unverified_stable_sec)
                if (unknown_ready or unverified_ready) and (
                    now - item.track.last_event_at >= self._settings.live_evidence_interval_sec
                ):
                    item.track.last_event_at = now
                    self._outbound.submit(
                        self._safe_ingest, item.result, item.track.best_evidence, item.face.bbox,
                        fingerprint, item.track.track_id, _subject_token(item.face.embedding)
                    )
                if unknown_ready and now - item.track.last_presence_at >= self._settings.live_presence_interval_sec:
                    item.track.last_presence_at = now
                    self._outbound.submit(self._safe_heartbeat, item.track.track_id, captured_at)
            _sleep_remaining(started, interval)

    def _safe_ingest(
        self, result: MatchResult, evidence, bbox, fingerprint: str,
        track_id: Optional[str] = None, subject_token: Optional[str] = None,
    ) -> None:
        try:
            self._ingest(result, evidence, bbox, fingerprint, track_id, subject_token)
        except Exception as exc:  # noqa: BLE001
            log.warning("Ingest failed: %s", type(exc).__name__)

    def _safe_relay(self, tracked, width: int, height: int, captured_at: str) -> None:
        try:
            self._relay_tracks(tracked, width, height, captured_at)
        except Exception as exc:  # noqa: BLE001
            log.warning("Track relay failed: %s", type(exc).__name__)

    def _safe_heartbeat(self, track_id: str, observed_at: str) -> None:
        try:
            self._heartbeat(track_id, observed_at)
        except Exception as exc:  # noqa: BLE001
            log.warning("Episode heartbeat failed: %s", type(exc).__name__)


def _should_emit(status: str, subject: str, last_key: str, last_at: float) -> bool:
    key = f"{status}:{subject}"
    return not (key == last_key and (time.monotonic() - last_at) < 5.0)


def _subject_token(embedding) -> Optional[str]:
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        return None
    # Stable one-way SimHash: useful for cooldown only, never identity matching.
    bits = np.packbits((_TOKEN_PROJECTION @ vector) >= 0)
    return hashlib.sha256(bits.tobytes()).hexdigest()


def _sleep_remaining(started: float, interval: float) -> None:
    left = interval - (time.monotonic() - started)
    if left > 0:
        time.sleep(left)
