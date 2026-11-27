import base64
from types import SimpleNamespace

import numpy as np
import pytest
from datetime import datetime, timedelta, timezone

from app.config import Settings
from app.live_stream import GalleryEntry, LiveStreamWorker, match_gallery


def worker():
    return LiveStreamWorker(Settings(live_robot_id=1), SimpleNamespace(model_fingerprint="a" * 64))


def gallery(fingerprint="a" * 64, vector=None):
    values = np.zeros(512, dtype="<f4") if vector is None else vector
    if vector is None:
        values[0] = 1
    return {"data": {"robotId": 1, "houseId": 1, "version": "v1", "modelFingerprint": fingerprint,
                     "entries": [{"subjectKind": "MEMBER", "subjectId": 1,
                                  "displayName": "Member", "embeddingBase64":
                                  base64.b64encode(values.tobytes()).decode()}]}}


def respond(monkeypatch, body, status=200):
    monkeypatch.setattr("app.live_stream.requests.get", lambda *a, **k:
                        SimpleNamespace(status_code=status, json=lambda: body))


def test_model_mismatch_invalidates_even_same_version(monkeypatch):
    w = worker()
    respond(monkeypatch, gallery())
    w._refresh_gallery(force=True)
    assert len(w._gallery) == 1
    respond(monkeypatch, gallery("b" * 64))
    w._refresh_gallery(force=True)
    assert w._gallery == []
    assert w._gallery_version == ""


@pytest.mark.parametrize("failure", [401, 403, 500, "network", "nan", "zero"])
def test_failed_refresh_never_keeps_previous_identity(monkeypatch, failure):
    w = worker()
    respond(monkeypatch, gallery())
    w._refresh_gallery(force=True)
    assert w._gallery
    if failure == "network":
        def down(*a, **k):
            raise OSError("unreachable")
        monkeypatch.setattr("app.live_stream.requests.get", down)
    elif failure in ("nan", "zero"):
        values = np.zeros(512, dtype="<f4")
        if failure == "nan":
            values[0] = np.nan
        respond(monkeypatch, gallery(vector=values))
    else:
        respond(monkeypatch, {}, failure)
    w._refresh_gallery(force=True)
    assert not w._gallery
    result = match_gallery(np.ones(512), w._gallery, .45, .08, .25)
    assert result.status == "UNVERIFIED"
    assert result.reason == "GALLERY_EMPTY"


def test_expired_visitor_is_not_matchable_even_before_next_gallery_refresh():
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    expired = GalleryEntry("VISITOR", 7, "Guest", vector,
                           datetime.now(timezone.utc) - timedelta(seconds=1))
    result = match_gallery(vector, [expired], .45, .08, .25)
    assert result.status == "UNVERIFIED"
    assert result.reason == "GALLERY_EMPTY"


def test_unavailable_gallery_is_not_unknown():
    vector = np.ones(512, dtype=np.float32)
    vector /= float(np.linalg.norm(vector))
    unavailable = match_gallery(vector, [], .45, .08, .25, gallery_available=False)
    assert unavailable.status == "UNVERIFIED" and unavailable.reason == "GALLERY_UNAVAILABLE"
    empty_ok = match_gallery(vector, [], .45, .08, .25, gallery_available=True)
    assert empty_ok.status == "UNVERIFIED" and empty_ok.reason == "GALLERY_EMPTY"
