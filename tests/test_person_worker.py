import threading
import time

import cv2
import numpy as np

from app.person import PersonDetection
from app.person_worker import PersonConfig, PersonWorker


class Buffer:
    def __init__(self):
        self.jpeg = cv2.imencode('.jpg', np.full((32, 32, 3), 180, np.uint8))[1].tobytes()
        self.at = time.monotonic()
        self.seq = 1

    def take_latest(self):
        return self.jpeg, self.seq, self.at


class SlowDetector:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def detect(self, _frame):
        self.calls += 1
        self.entered.set()
        self.release.wait(2)
        return [PersonDetection(.8, (0, 0, 10, 20))], 1.0


def test_off_discards_inflight_result_and_stops_inference():
    detector = SlowDetector()
    events = []
    worker = PersonWorker(detector, Buffer(), on_event=lambda *args: events.append(args))
    worker.start()
    try:
        assert worker.status()['status'] == 'DISABLED'
        assert detector.calls == 0
        worker.configure(PersonConfig(enabled=True, sampling_fps=5))
        assert detector.entered.wait(2)
        worker.configure(PersonConfig(enabled=False))
        detector.release.set()
        time.sleep(.35)
        assert detector.calls == 1
        assert events == []
        assert worker.status()['status'] == 'DISABLED'
    finally:
        detector.release.set()
        worker.stop()
