"""Confirmed fire reaches MQTT before the existing HTTP event work is queued."""

from types import SimpleNamespace

import cv2
import numpy as np

from app.config import Settings
from app.fire import FireDetection
from app.live_fire import FireLiveWorker


def test_confirmed_fire_publishes_before_http_relay():
    class Engine:
        supports_native = False

        def detect_frame(self, frame, **_kwargs):
            return [FireDetection('fire', 1, 0.9, (2, 2, 12, 12))], (frame.shape[1], frame.shape[0])

    events = []
    jobs = []
    publisher = SimpleNamespace(publish=lambda event: events.append(event))
    settings = Settings(live_robot_id=7, _env_file=None)
    worker = FireLiveWorker(settings, Engine(), SimpleNamespace(), publisher)
    def relay(*_args):
        return True
    worker._relay_tracks = relay
    worker._legacy_relay = SimpleNamespace(
        submit=lambda _fn, *args: SimpleNamespace(done=lambda: True)
    )

    def queue_alert(fn, *args):
        assert len(events) == 1
        jobs.append((fn.__name__, args))

    worker._alert_outbound = SimpleNamespace(submit=queue_alert)
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    jpeg = cv2.imencode('.jpg', image)[1].tobytes()
    for _ in range(3):
        worker._process(jpeg)

    assert len(events) == 1
    assert events[0]['eventType'] == 'FIRE_DETECTED'
    assert events[0]['robotId'] == 7
    assert any(name == '_ingest' for name, _ in jobs)


def test_smoke_stays_in_overlay_without_enqueuing_alert_or_emergency():
    class SmokeEngine:
        supports_native = False

        def detect_frame(self, frame, **_kwargs):
            return [FireDetection("smoke", 0, .9, (2, 2, 12, 12))], (frame.shape[1], frame.shape[0])

    siren, overlays, alerts = [], [], []
    worker = FireLiveWorker(
        Settings(live_robot_id=7, live_fire_alert_labels="fire,smoke", vision_legacy_track_relay=False, _env_file=None),
        SmokeEngine(), SimpleNamespace(),
        SimpleNamespace(publish=siren.append),
        vision=SimpleNamespace(publish=lambda *args, **_kwargs: overlays.append(args)),
    )
    worker._alert_outbound = SimpleNamespace(submit=lambda *args: alerts.append(args))
    jpeg = cv2.imencode(".jpg", np.zeros((20, 20, 3), dtype=np.uint8))[1].tobytes()

    worker._process(jpeg)

    assert overlays[0][4][0]["type"] == "SMOKE"
    assert not siren
    assert not alerts
