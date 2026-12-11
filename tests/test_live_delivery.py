import base64
import hashlib
import hmac
import threading
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from app.camera_stream import MjpegClient
from app.event_dispatcher import EventDispatcher
from app.vision_realtime import PROTOCOL, VisionRealtime

KEY = "x" * 32


def ticket(robot_id, expires):
    data = f"{robot_id}.{expires}." + "b" * 32
    signature = base64.urlsafe_b64encode(hmac.digest(KEY.encode(), data.encode(), hashlib.sha256))
    return f"{data}.{signature.decode().rstrip('=')}"


def test_vision_stream_is_robot_scoped_and_retains_only_latest_per_model():
    server = VisionRealtime(7, KEY)
    app = FastAPI()
    app.websocket("/ws/robots/{robot_id}/vision")(server.connect)
    server.publish("FACE", "RGB", "rgb-1", "2026-12-10T00:00:00Z", [])
    server.publish("FACE", "RGB", "rgb-2", "2026-12-10T00:00:01Z", [])
    server.publish("PERSON", "IR", "ir-5", "2026-12-10T00:00:01Z", [])
    client = TestClient(app)
    expires = int(time.time()) + 100

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/robots/7/vision", subprotocols=[PROTOCOL, ticket(8, expires)]):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/robots/7/vision", subprotocols=[PROTOCOL, ticket(7, expires - 200)]):
            pass
    with client.websocket_connect("/ws/robots/7/vision", subprotocols=[PROTOCOL, ticket(7, expires)]) as socket:
        assert socket.accepted_subprotocol == PROTOCOL
        assert socket.receive_json()["frameId"] == "rgb-2"
        assert socket.receive_json()["source"] == "IR"


def test_outage_retry_uses_same_multipart_and_survives_restart(tmp_path, monkeypatch):
    calls = []

    class Response:
        status_code = 503

    def post(url, **kwargs):
        calls.append((url, kwargs["files"]))
        return Response()

    monkeypatch.setattr("app.event_dispatcher.requests.post", post)
    path = tmp_path / "queue.db"
    files = {"eventKey": (None, "fire-15"), "evidence": ("fire.jpg", b"jpeg", "image/jpeg")}
    queue = EventDispatcher(str(path), "gateway")
    queue.enqueue("fire-15", 1, "http://be/fire", files)
    queue.enqueue("fire-15:video", 4, "http://be/video", files, dependency="fire-15")
    queue._deliver(queue._next(1, 1))
    assert queue._next(4, 4) is None

    reopened = EventDispatcher(str(path), "gateway")
    Response.status_code = 200
    limit = time.monotonic() + 3
    while reopened._next(1, 1) is None and time.monotonic() < limit:
        time.sleep(.05)
    reopened._deliver(reopened._next(1, 1))
    assert calls == [("http://be/fire", files), ("http://be/fire", files)]
    assert reopened._next(1, 1) is None
    assert reopened._next(4, 4)[0] == "fire-15:video"


def test_fire_delivery_runs_while_face_http_is_blocked(tmp_path, monkeypatch):
    face_started, face_done, fire_sent = (threading.Event() for _ in range(3))

    class Response:
        status_code = 200

    def post(url, **_):
        if url.endswith("face"):
            face_started.set()
            face_done.wait(4)
        else:
            fire_sent.set()
        return Response()

    monkeypatch.setattr("app.event_dispatcher.requests.post", post)
    queue = EventDispatcher(str(tmp_path / "queue.db"), "gateway")
    queue.start()
    try:
        queue.enqueue("face-1", 2, "http://be/face", {"eventKey": (None, "face-1")})
        assert face_started.wait(2)
        queue.enqueue("fire-1", 1, "http://be/fire", {"eventKey": (None, "fire-1")})
        assert fire_sent.wait(2)
        assert not face_done.is_set()
    finally:
        face_done.set()
        queue.stop()



def test_mjpeg_releases_complete_jpeg_without_waiting_for_next_frame(monkeypatch):
    jpeg = bytes([255, 216, 1, 2, 255, 217])

    class Response:
        status_code = 200
        headers = {"Content-Type": "multipart/x-mixed-replace; boundary=frame"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_content(self, chunk_size):
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n"
            yield jpeg[:2]
            yield jpeg[2:]
            assert camera.buffer.take_latest()[0] == jpeg

    camera = MjpegClient("http://camera/stream", "key", 1)
    monkeypatch.setattr("app.camera_stream.requests.get", lambda *_args, **_kwargs: Response())
    camera._consume_once()
