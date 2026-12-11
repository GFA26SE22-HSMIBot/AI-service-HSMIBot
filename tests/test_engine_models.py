"""Model identity must describe the ONNX sessions actually used by inference."""

import hashlib
from pathlib import Path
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


def test_recognition_can_have_its_own_thread_share(tmp_path, monkeypatch):
    settings, _ = _fake_pack(tmp_path, monkeypatch, onnx_intra_op_threads=1, onnx_recognition_threads=3)
    created = {}

    class Options:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    def session(path, sess_options, providers):
        created[Path(path).name] = sess_options.intra_op_num_threads
        return 'limited'

    ort = ModuleType('onnxruntime')
    ort.SessionOptions, ort.InferenceSession = Options, session
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
    FaceEngine(settings).load()
    assert created == {settings.detector_filename: 1, settings.recognizer_filename: 3}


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


# ---- split pipeline: detection (cheap) and embedding (expensive) are separate calls

def _jpeg(width=160, height=120):
    import cv2
    import numpy as np
    ok, data = cv2.imencode('.jpg', np.full((height, width, 3), 128, dtype=np.uint8))
    assert ok
    return data.tobytes()


def _loaded_engine(boxes, kps, recognizer_output):
    import numpy as np
    calls = {'detect': 0, 'embed': 0, 'kps': []}

    class Detector:
        def detect(self, frame, max_num=0, metric='default'):
            calls['detect'] += 1
            return boxes, kps

    class Recognizer:
        def get(self, frame, face):
            calls['embed'] += 1
            calls['kps'].append(face.kps)
            face.embedding = recognizer_output
            return face.embedding

    engine = FaceEngine(Settings(min_face_size=20))
    engine.app = SimpleNamespace(models={'detection': Detector(), 'recognition': Recognizer()})
    return engine, calls


def test_detect_runs_only_the_detector_and_drops_faces_below_minimum_size():
    import numpy as np
    boxes = np.array([[10, 10, 70, 80, 0.93], [0, 0, 5, 5, 0.9]], dtype=np.float32)
    kps = np.zeros((2, 5, 2), dtype=np.float32)
    engine, calls = _loaded_engine(boxes, kps, None)
    frame, faces = engine.detect(_jpeg())
    assert frame.shape == (120, 160, 3)
    assert calls == {'detect': 1, 'embed': 0, 'kps': []}
    assert len(faces) == 1
    assert faces[0].bbox == (10, 10, 70, 80) and faces[0].detection_score == 0.93
    assert faces[0].landmarks.shape == (5, 2) and 0.0 <= faces[0].quality <= 1.0


def test_detect_without_landmarks_yields_no_faces_instead_of_unalignable_ones():
    import numpy as np
    engine, _ = _loaded_engine(np.array([[10, 10, 70, 80, 0.9]], dtype=np.float32), None, None)
    assert engine.detect(_jpeg())[1] == []


def test_embed_aligns_on_the_detected_landmarks_and_returns_a_unit_vector():
    import numpy as np
    boxes = np.array([[10, 10, 70, 80, 0.9]], dtype=np.float32)
    kps = np.arange(10, dtype=np.float32).reshape(1, 5, 2)
    engine, calls = _loaded_engine(boxes, kps, np.full(512, 2.0, dtype=np.float32))
    frame, faces = engine.detect(_jpeg())
    vector = engine.embed(frame, faces[0])
    assert calls['embed'] == 1 and np.array_equal(calls['kps'][0], kps[0])
    assert vector.shape == (512,) and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5


@pytest.mark.parametrize('bad', [None, 'nan', 'short'])
def test_embed_rejects_an_invalid_vector(bad):
    import numpy as np
    output = {None: np.zeros(512, dtype=np.float32),
              'nan': np.full(512, np.nan, dtype=np.float32),
              'short': np.ones(10, dtype=np.float32)}[bad]
    boxes = np.array([[10, 10, 70, 80, 0.9]], dtype=np.float32)
    engine, _ = _loaded_engine(boxes, np.zeros((1, 5, 2), dtype=np.float32), output)
    frame, faces = engine.detect(_jpeg())
    with pytest.raises(RuntimeError):
        engine.embed(frame, faces[0])


def test_detect_and_embed_refuse_to_run_before_the_model_is_loaded():
    engine = FaceEngine(Settings())
    with pytest.raises(RuntimeError):
        engine.detect(_jpeg())
    with pytest.raises(RuntimeError):
        engine.embed(None, None)


def test_detect_rejects_bytes_that_are_not_an_image():
    import numpy as np
    engine, _ = _loaded_engine(np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32), None)
    with pytest.raises(ValueError):
        engine.detect(b'not an image')
