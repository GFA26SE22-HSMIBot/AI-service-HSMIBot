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


def _fake_pack(tmp_path, monkeypatch, **overrides):
    settings = Settings(model_root=str(tmp_path), **overrides)
    root = tmp_path / 'models' / settings.model_name
    root.mkdir(parents=True)
    paths = [root / settings.detector_filename, root / settings.recognizer_filename]
    for path in paths:
        path.write_bytes(path.name.encode())
    prepared = {}

    class Analysis:
        def __init__(self, **kwargs):
            self.models = {task: SimpleNamespace(model_file=str(path), session='default') for task, path in
                           zip(('detection', 'recognition'), paths)}

        def prepare(self, **kwargs):
            prepared.update(kwargs)

    package, app = ModuleType('insightface'), ModuleType('insightface.app')
    app.FaceAnalysis = Analysis
    monkeypatch.setitem(sys.modules, 'insightface', package)
    monkeypatch.setitem(sys.modules, 'insightface.app', app)
    return settings, prepared


def test_detector_input_size_comes_from_settings(tmp_path, monkeypatch):
    settings, prepared = _fake_pack(tmp_path, monkeypatch, det_size=320)
    engine = FaceEngine(settings)
    engine.load()
    assert prepared['det_size'] == (320, 320)
    assert all(model.session == 'default' for model in engine.app.models.values())


def test_thread_limit_rebuilds_both_sessions_from_verified_files(tmp_path, monkeypatch):
    settings, _ = _fake_pack(tmp_path, monkeypatch, onnx_intra_op_threads=2)
    created = []

    class Options:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    def session(path, sess_options, providers):
        created.append((path, sess_options.intra_op_num_threads, sess_options.inter_op_num_threads, providers))
        return f'limited:{path}'

    ort = ModuleType('onnxruntime')
    ort.SessionOptions, ort.InferenceSession = Options, session
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
    engine = FaceEngine(settings)
    engine.load()
    files = [model.model_file for model in engine.app.models.values()]
    assert [c[0] for c in created] == files
    assert all(c[1:] == (2, 1, settings.provider_list) for c in created)
    assert all(model.session == f'limited:{model.model_file}' for model in engine.app.models.values())
