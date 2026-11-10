"""Model identity must describe the ONNX sessions actually used by inference."""

import hashlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from app.config import Settings
from app.engine import FaceEngine


@pytest.mark.parametrize('fault', [None, 'detection', 'recognition', 'prepare'])
def test_fingerprint_identifies_only_successfully_loaded_selected_weights(tmp_path, monkeypatch, fault):
    settings = Settings(model_root=str(tmp_path), model_fingerprint='configured-label-is-not-evidence')
    root = tmp_path / 'models' / settings.model_name
    root.mkdir(parents=True)
    paths = [root / settings.detector_filename, root / settings.recognizer_filename]
    for path, data in zip(paths, (b'detector-weights', b'recognizer-weights')):
        path.write_bytes(data)

    class Analysis:
        def __init__(self, **kwargs):
            self.models = {task: SimpleNamespace(model_file=str(path)) for task, path in
                           zip(('detection', 'recognition'), paths)}
            if fault in self.models:
                self.models[fault].model_file = str(root / 'other.onnx')

        def prepare(self, **kwargs):
            if fault == 'prepare':
                raise RuntimeError('session initialization failed')

    package, app = ModuleType('insightface'), ModuleType('insightface.app')
    app.FaceAnalysis = Analysis
    monkeypatch.setitem(sys.modules, 'insightface', package)
    monkeypatch.setitem(sys.modules, 'insightface.app', app)
    engine = FaceEngine(settings)
    if fault:
        with pytest.raises(RuntimeError):
            engine.load()
        assert engine.loaded is False
    else:
        engine.load()
        assert engine.loaded
        expected = '|'.join(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)
        assert engine.model_fingerprint == hashlib.sha256(expected.encode()).hexdigest()
