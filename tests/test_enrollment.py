import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.engine import FaceEmbedding
from app.main import build_app


def photo(color):
    output = io.BytesIO()
    Image.new('RGB', (200, 200), color).save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode()


def face(offset=0):
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    return FaceEmbedding(vector, (20, 20, 180, 180), 0.9, 0.99,
                         np.array([[60, 60], [140, 60], [100 + offset * 80, 100],
                                   [80, 140], [120, 140]], dtype=np.float32))


@pytest.fixture
def service(monkeypatch):
    class Engine:
        loaded = True
        model_fingerprint = 'a' * 64

        def __init__(self):
            self.results = [[face(x)] for x in (0, 0, 0, 0.3, -0.3)]
            self.calls = 0

        def load(self):
            pass

        def extract(self, _):
            result = self.results[self.calls]
            self.calls += 1
            return result

    engine = Engine()
    monkeypatch.setattr('app.main.FaceEngine', lambda _: engine)
    with TestClient(build_app(Settings(service_token='test-token', fire_enabled=False))) as client:
        yield client, engine, {'images': [photo(c) for c in ('red', 'green', 'blue', 'yellow', 'purple')]}


def send(client, payload):
    return client.post('/v1/faces/enroll', json=payload, headers={'Authorization': 'Bearer test-token'})


def test_complete_registration_returns_be_compatible_model_and_five_vectors(service):
    client, engine, payload = service
    response = send(client, payload)
    assert response.status_code == 200
    body = response.json()
    assert body['ok'] is True and body['model']['fingerprint'] == 'a' * 64
    assert engine.calls == 5
    assert len(body['embeddings']) == 5
    for encoded in body['embeddings']:
        values = np.frombuffer(base64.b64decode(encoded), dtype='<f4')
        assert values.shape == (512,) and np.linalg.norm(values) == 1


def test_visitor_three_photos_returns_three_vectors(service):
    client, engine, payload = service
    # front / left / right — reuse member yaw fixtures for slots 4/5 landmarks.
    engine.results = [[face(0)], [face(0.3)], [face(-0.3)]]
    response = send(client, {'images': payload['images'][:3]})
    assert response.status_code == 200
    body = response.json()
    assert body['ok'] is True and engine.calls == 3
    assert len(body['embeddings']) == 3
    for encoded in body['embeddings']:
        values = np.frombuffer(base64.b64decode(encoded), dtype='<f4')
        assert values.shape == (512,) and np.linalg.norm(values) == 1


def test_visitor_front_photo_must_still_pass_frontal_rule(service):
    client, engine, payload = service
    engine.results = [[face(0.4)], [face(0.3)], [face(-0.3)]]
    body = send(client, {'images': payload['images'][:3]}).json()
    assert body['ok'] is False and body['slot'] == 1 and body['code'] == 'FACE_NOT_FRONTAL'


def test_visitor_requires_left_and_right_yaw(service):
    client, engine, payload = service
    engine.results = [[face(0)], [face()], [face(-0.3)]]  # slot 2 missing yaw
    body = send(client, {'images': payload['images'][:3]}).json()
    assert body['ok'] is False and body['slot'] == 2
    assert body['code'] in {'FACE_ANGLE_TOO_SMALL', 'FACE_ANGLE_MISSING'}


@pytest.mark.parametrize('count', [1, 2, 4, 6])
def test_only_three_or_five_photos_are_accepted(service, count):
    client, engine, payload = service
    response = send(client, {'images': (payload['images'] * 2)[:count]})
    assert response.status_code == 400 and response.json()['code'] == 'FACE_ENROLLMENT_COUNT'
    assert engine.calls == 0


@pytest.mark.parametrize('fault,slot,code', [
    ('no_face', 2, 'FACE_COUNT_INVALID'), ('multiple', 2, 'FACE_COUNT_INVALID'),
    ('score', 2, 'FACE_DET_SCORE_LOW'), ('quality', 2, 'FACE_BLURRY'),
    ('landmarks', 1, 'FACE_LANDMARKS_INVALID'), ('frontal', 1, 'FACE_NOT_FRONTAL'),
    ('angle_small', 4, 'FACE_ANGLE_TOO_SMALL'),
    ('angle_wrong', 4, 'FACE_ANGLE_WRONG_SIDE'),
    ('angle_large', 4, 'FACE_ANGLE_TOO_LARGE'),
    ('identity', 2, 'FACE_IDENTITY_MISMATCH'),
    ('embedding', 2, 'FACE_EMBEDDING_INVALID'), ('duplicate', 2, 'FACE_DUPLICATE'),
    ('base64', 2, 'FACE_IMAGE_INVALID'),
])
def test_invalid_photo_rejects_entire_set_with_slot_and_no_embeddings(service, fault, slot, code):
    client, engine, payload = service
    target = engine.results[slot - 1][0]
    if fault == 'no_face': engine.results[slot - 1] = []
    elif fault == 'multiple': engine.results[slot - 1] = [target, face()]
    elif fault == 'score': target.detection_score = 0.4
    elif fault == 'quality': target.quality = 0
    elif fault == 'landmarks': target.landmarks = None
    elif fault == 'frontal': target.landmarks = face(0.4).landmarks
    elif fault == 'angle_small': target.landmarks = face(0.0).landmarks
    elif fault == 'angle_wrong': target.landmarks = face(-0.3).landmarks
    elif fault == 'angle_large': target.landmarks = face(0.95).landmarks
    elif fault == 'identity': target.embedding = np.roll(target.embedding, 1)
    elif fault == 'embedding': target.embedding[0] = float('nan')
    elif fault == 'duplicate': payload['images'][1] = payload['images'][0]
    elif fault == 'base64': payload['images'][1] = '!!!'
    response = send(client, payload)
    assert response.status_code == 400
    body = response.json()
    assert body['ok'] is False and body['slot'] == slot and body['code'] == code
    assert body['message'].startswith(f'Ảnh {slot}:')
    assert 'embeddings' not in body and 'model' not in body


def test_auth_count_and_json_are_checked_without_running_inference(service):
    client, engine, _ = service
    assert client.post('/v1/faces/enroll', json={}).status_code == 401
    assert send(client, {'images': []}).json()['code'] == 'FACE_ENROLLMENT_COUNT'
    response = client.post('/v1/faces/enroll', content=b'bad json',
                           headers={'Authorization': 'Bearer test-token'})
    assert response.status_code == 400 and engine.calls == 0


def test_unloaded_model_never_produces_success(service):
    client, engine, payload = service
    engine.loaded = False
    assert send(client, payload).status_code == 503


def test_model_switch_during_set_never_returns_mixed_embeddings(service):
    client, engine, payload = service
    original = engine.extract

    def extract(data):
        result = original(data)
        engine.model_fingerprint = 'b' * 64
        return result

    engine.extract = extract
    assert send(client, payload).status_code == 503


def test_skip_validation_returns_null_embedding_for_missing_face_not_seeded(monkeypatch):
    class Engine:
        loaded = True
        model_fingerprint = 'a' * 64

        def load(self):
            pass

        def extract(self, _):
            return []

    monkeypatch.setattr('app.main.FaceEngine', lambda _: Engine())
    settings = Settings(
        service_token='test-token',
        fire_enabled=False,
        enrollment_skip_validation=True,
    )
    with TestClient(build_app(settings)) as client:
        response = send(client, {'images': [photo(c) for c in ('red', 'green', 'blue', 'yellow', 'purple')]})
    assert response.status_code == 200
    body = response.json()
    assert body['ok'] is True
    assert body['embeddings'] == [None, None, None, None, None]


@pytest.mark.parametrize('color,code', [('black', 'FACE_TOO_DARK'), ('white', 'FACE_OVEREXPOSED')])
def test_face_crop_exposure_is_rejected_with_slot(service, color, code):
    client, engine, payload = service
    payload['images'][0] = photo(color)
    response = send(client, payload)
    assert response.status_code == 400
    assert response.json()['code'] == code
    assert response.json()['slot'] == 1
    assert 'embeddings' not in response.json()


def test_inference_timeout_is_retryable_not_a_photo_rejection(service):
    from fastapi import HTTPException
    client, engine, payload = service
    def timeout(_):
        raise HTTPException(status_code=504, detail='face inference timed out')
    engine.extract = timeout
    response = send(client, payload)
    assert response.status_code == 504
    assert 'slot' not in response.json()
