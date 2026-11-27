import numpy as np
import pytest

from app.config import Settings
from app.fire import FireSmokeEngine


class FakeOutput:
    shape = [1, 6, 2]


class FakeInput:
    name = "images"
    shape = [1, 3, 640, 640]


class FakeMetadata:
    custom_metadata_map = {"names": "{0: 'smoke', 1: 'fire'}"}


class FakeSession:
    def __init__(self, output):
        self.output = output

    def get_inputs(self):
        return [FakeInput()]

    def get_outputs(self):
        return [FakeOutput()]

    def get_modelmeta(self):
        return FakeMetadata()

    def run(self, _outputs, _inputs):
        return [self.output]


@pytest.mark.parametrize("transposed", [False, True])
def test_yolov8_raw_output_keeps_fire_only_and_xyxy_boxes(transposed):
    # 64x32 image is letterboxed to 640x640: scale=10 and y padding=160.
    # Output is [1, 6, 2] => [cx, cy, w, h, smoke, fire]. Smoke class is discarded.
    output = np.array([[
        [320, 320], [320, 320], [640, 640], [320, 320],
        [0.90, 0.10], [0.10, 0.95],
    ]], dtype=np.float32)
    if transposed:
        output = output.transpose(0, 2, 1)
    engine = FireSmokeEngine(Settings(fire_confidence_threshold=0.35, _env_file=None))
    engine.session = FakeSession(output)
    engine.input_name = "images"
    engine.labels = engine._read_labels(FakeMetadata.custom_metadata_map["names"])

    detections, image_size = engine.detect(_image_bytes(64, 32))

    assert image_size == (64, 32)
    assert [(item.label, item.class_id) for item in detections] == [("fire", 1)]
    assert detections[0].bbox == (0, 0, 64, 32)


def test_names_metadata_falls_back_safely():
    assert FireSmokeEngine._read_labels("{0: 'smoke', 1: 'fire'}") == ("smoke", "fire")
    assert FireSmokeEngine._read_labels("not-a-mapping") == ("smoke", "fire")


def _image_bytes(width: int, height: int) -> bytes:
    import cv2

    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()
