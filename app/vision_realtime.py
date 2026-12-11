"""Bounded, in-memory camera overlays shared by the three live workers."""
import asyncio
import base64
import hashlib
import hmac
import threading
import time

from fastapi import WebSocket, WebSocketDisconnect

PROTOCOL = "hsmibot.vision.v1"
SESSION_SECONDS = 120


class VisionRealtime:
    def __init__(self, robot_id: int, signing_key: str):
        self.robot_id = robot_id
        self._key = signing_key.encode()
        self._lock = threading.Lock()
        self._latest = {}
        self._revision = 0
        self._viewers = 0

    def publish(self, kind, source, frame_id, captured_at, detections, **metadata):
        batch = {
            "robotId": self.robot_id, "kind": kind, "source": source,
            "frameId": frame_id, "capturedAt": captured_at,
            "detections": detections[:20], **metadata,
        }
        with self._lock:
            self._revision += 1
            self._latest[kind, source] = self._revision, time.monotonic(), batch

    def _authorize(self, robot_id, protocols):
        if len(self._key) < 32 or robot_id != self.robot_id or len(protocols) != 2 or protocols[0] != PROTOCOL:
            return None
        parts = protocols[1].split(".")
        if len(parts) != 4 or parts[0] != str(robot_id) or not parts[1].isascii() or not parts[1].isdigit():
            return None
        if len(parts[1]) > 12 or len(parts[2]) != 32 or len(parts[3]) != 43:
            return None
        expires = int(parts[1])
        now = time.time()
        if not now < expires <= now + SESSION_SECONDS + 5:
            return None
        signed = ".".join(parts[:3]).encode()
        expected = base64.urlsafe_b64encode(hmac.digest(self._key, signed, hashlib.sha256)).decode().rstrip("=")
        return expires if hmac.compare_digest(expected.encode(), parts[3].encode()) else None

    async def connect(self, socket: WebSocket, robot_id: int):
        expires = self._authorize(robot_id, socket.scope.get("subprotocols", []))
        if expires is None or self._viewers >= 24:
            await socket.close(code=1008)
            return
        self._viewers += 1
        try:
            await socket.accept(subprotocol=PROTOCOL)
            revision = 0
            while time.time() < expires:
                now = time.monotonic()
                with self._lock:
                    batches = sorted(
                        (item for item in self._latest.values() if item[0] > revision),
                        key=lambda item: item[0],
                    )
                for revision, offered, batch in batches:
                    if now - offered < 3:
                        await asyncio.wait_for(socket.send_json(batch), timeout=2)
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=.1)
                    if message["type"] == "websocket.disconnect":
                        return
                    await socket.close(code=1008)
                    return
                except TimeoutError:
                    continue
            await socket.close(code=1000)
        except (WebSocketDisconnect, TimeoutError, OSError):
            return
        finally:
            self._viewers -= 1
