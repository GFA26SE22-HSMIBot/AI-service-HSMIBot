from types import SimpleNamespace

import numpy as np

from app.live_stream import MatchResult
from app.tracking import FaceTracker


def face(x1, y1, x2, y2, quality=0.8):
    return SimpleNamespace(bbox=np.array([x1, y1, x2, y2], dtype=np.float32), quality=quality)


def result(status="UNKNOWN"):
    return MatchResult(status, "NO_MATCH", None, 0.1, 0.1)


def test_tracks_multiple_faces_independently_and_keeps_ids():
    tracker = FaceTracker(iou_threshold=0.2, ttl_sec=2, vote_window=3)
    first = tracker.update([(face(10, 10, 50, 50), result()), (face(100, 10, 140, 50), result())], b"one")
    second = tracker.update([(face(14, 10, 54, 50), result()), (face(104, 10, 144, 50), result())], b"two")
    assert [item.track.track_id for item in first] == ["t1", "t2"]
    assert [item.track.track_id for item in second] == ["t1", "t2"]
    assert all(item.track.hits == 2 for item in second)


def test_identity_vote_is_independent_from_track_id_and_best_evidence_wins():
    tracker = FaceTracker(vote_window=3)
    known = MatchResult("KNOWN", "MATCH", SimpleNamespace(subject_kind="MEMBER", subject_id=1), 0.8, 0.2)
    unknown = result()
    tracker.update([(face(0, 0, 40, 40, 0.5), known)], b"low")
    tracker.update([(face(1, 0, 41, 40, 0.9), unknown)], b"high")
    tracked = tracker.update([(face(2, 0, 42, 40, 0.7), known)], b"medium")[0]
    assert tracked.track.track_id == "t1"
    assert tracked.result.status == "KNOWN"
    assert tracked.track.best_evidence == b"high"
