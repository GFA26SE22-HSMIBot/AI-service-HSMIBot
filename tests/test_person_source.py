import numpy as np

from app.person_source import ImageSourceSelector


def test_dark_hysteresis_and_ir_loss():
    selector = ImageSourceSelector()
    dark = np.zeros((8, 8, 3), dtype=np.uint8)
    assert selector.choose(dark, 0, rgb_at=0, ir_at=0).source == "RGB"
    assert selector.choose(dark, 3.1, rgb_at=3.1, ir_at=3.1).source == "IR"
    result = selector.choose(dark, 6, rgb_at=6, ir_at=0)
    assert result.source == "RGB" and result.degraded and result.reason == "IR_LOST"


def test_offline_ir_does_not_block_rgb_and_bright_requires_dwell():
    selector = ImageSourceSelector()
    dark = np.zeros((8, 8, 3), dtype=np.uint8)
    bright = np.full((8, 8, 3), 200, dtype=np.uint8)
    assert selector.choose(dark, 0, rgb_at=0).degraded
    assert selector.choose(dark, 4, rgb_at=4, ir_at=4).source == "IR"
    assert selector.choose(bright, 5, rgb_at=5, ir_at=5).source == "IR"
    assert selector.choose(bright, 10.1, rgb_at=10.1, ir_at=10.1).source == "RGB"
