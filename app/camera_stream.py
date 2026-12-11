"""Shared MJPEG input and latest-frame buffer for live vision workers."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
import time
from typing import Optional

import requests

log = logging.getLogger("hsmibot.camera_stream")


def received_at(monotonic_time: float) -> str:
    wall_time = time.time() - max(0, time.monotonic() - monotonic_time)
    return datetime.fromtimestamp(wall_time, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._offered_at = 0.0

    def offer(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._seq += 1
            self._offered_at = time.monotonic()

    def take_if_newer(self, after_seq: int) -> tuple[Optional[bytes], int]:
        with self._lock:
            if self._seq <= after_seq or self._jpeg is None:
                return None, after_seq
            return self._jpeg, self._seq

    def take_latest(self) -> tuple[Optional[bytes], int, float]:
        """Return the current frame and its receive time without accumulating work."""
        with self._lock:
            return self._jpeg, self._seq, self._offered_at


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
            for chunk in resp.iter_content(chunk_size=8192):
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
                    if start > 0:
                        buf = buf[start:]
                    part_start = len(marker)
                    headers_end = buf.find(b"\r\n\r\n", part_start)
                    if headers_end < 0:
                        if len(buf) > 8192:
                            raise ValueError("MJPEG header exceeds limit")
                        break
                    length = _content_length(buf[part_start:headers_end])
                    if length is None:
                        frame_end = buf.find(marker, headers_end + 4)
                        if frame_end < 0:
                            if len(buf) > 4_010_000:
                                raise ValueError("MJPEG frame exceeds limit")
                            break
                    else:
                        frame_end = headers_end + 4 + length
                        if len(buf) < frame_end:
                            break
                    jpeg = _jpeg_from_part(buf[part_start:frame_end])
                    buf = buf[frame_end:]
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
    body = part[header_end + 4 :]
    length = _content_length(part[:header_end])
    if length is None:
        soi = body.find(b"\xff\xd8")
        eoi = body.find(b"\xff\xd9")
        if soi < 0 or eoi < soi:
            return None
        return body[soi : eoi + 2]
    body = body[:length]
    return body if body.startswith(b"\xff\xd8") else None


def _content_length(headers: bytes) -> Optional[int]:
    for line in headers.splitlines():
        name, separator, value = line.partition(b":")
        if separator and name.lower() == b"content-length":
            length = int(value.strip())
            if not 0 < length <= 4_000_000:
                raise ValueError("Invalid MJPEG content length")
            return length
    return None
