import numpy as np
import pytest

from app.person import PersonDetector


class FakeSession:
    def __init__(self, scores):
        self.scores = scores

    def run(self, _unused, inputs):
        assert inputs["images"].shape == (1, 3, 320, 320)
        output = np.zeros((1, 84, 2), dtype=np.float32)
        output[0, :4, :] = np.array([[160, 160], [160, 160], [80, 80], [80, 80]])
        output[0, 4, :] = self.scores
        return [output]


def test_person_only_and_nms():
    detector = PersonDetector("unused.onnx", input_size=320)
    detector.session = FakeSession([0.9, 0.8])
    detector.input_name = "images"
    found, elapsed = detector.detect(np.zeros((400, 640, 3), dtype=np.uint8))
    assert len(found) == 1 and found[0].bbox == (240, 120, 400, 280)
    assert elapsed >= 0


def test_bad_shape_fails_closed():
    detector = PersonDetector("unused.onnx", input_size=320)
    detector.session = FakeSession([0.9, 0.8])
    detector.input_name = "images"
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))
