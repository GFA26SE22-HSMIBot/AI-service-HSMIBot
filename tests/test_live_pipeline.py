"""Tracking thread + recognition thread wired together, with a fake engine (no models, no network)."""
from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.engine import DetectedFace
from app.identity import GalleryEntry
from app.live_stream import LiveStreamWorker


def unit(index):
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1
    return vector


class FakeEngine:
    model_fingerprint = "f" * 64

    def __init__(self):
        self.faces = []
        self.embedding = unit(0)
        self.detects = 0
        self.embeds = 0
        self.while_embedding = None

    def detect(self, jpeg):
        self.detects += 1
        return np.zeros((100, 200, 3), dtype=np.uint8), list(self.faces)

    def embed(self, frame, face):
        self.embeds += 1
        if self.while_embedding:
            self.while_embedding()
        return self.embedding


def face(x1=10, quality=0.9):
    return DetectedFace((x1, 10, x1 + 50, 60), quality, 0.9, np.zeros((5, 2), dtype=np.float32))


class Recorder:
    """Stands in for the HTTP thread pool and the ArcFace thread."""

    def __init__(self):
        self.outbound = []
        self.jobs = []

    def submit(self, fn, *args):
        self.outbound.append((fn.__name__, args))

    def submit_job(self, job):
        self.jobs.append(job)
        return True

    def relayed(self):
        return [args[0] for name, args in self.outbound if name == "_safe_relay"]

    def named(self, name):
        return [args for n, args in self.outbound if n == name]


def build(**settings):
    defaults = dict(live_robot_id=1, live_unknown_min_hits=1, live_unknown_stable_sec=0.0,
                    live_recognition_retry_sec=0.0, live_unknown_confirm_votes=1)
    defaults.update(settings)
    engine = FakeEngine()
    worker = LiveStreamWorker(Settings(**defaults), engine)
    recorder = Recorder()
    worker._outbound = SimpleNamespace(submit=recorder.submit)
    worker._recognizer = SimpleNamespace(submit=recorder.submit_job)
    return worker, engine, recorder


def member_gallery():
    return ([GalleryEntry("MEMBER", 24, "Thanh", unit(0))], "v1")


def run_next_job(worker, recorder):
    worker._recognize(recorder.jobs.pop(0))


def test_tracking_never_runs_arcface_and_asks_for_recognition_once_per_new_face():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    worker._track_frame(b"jpeg")
    assert engine.embeds == 0
    assert len(recorder.jobs) == 1 and recorder.jobs[0].priority == 0
    first = recorder.relayed()[0][0]
    assert (first.result.status, first.result.reason) == ("UNVERIFIED", "RECOGNITION_PENDING")


def test_label_arrives_from_the_cache_and_arcface_is_not_asked_again():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    run_next_job(worker, recorder)
    for _ in range(3):
        engine.faces = [face(x1=12)]  # the person moved a little
        worker._track_frame(b"jpeg")
    last = recorder.relayed()[-1][0]
    assert (last.result.status, last.result.entry.display_name) == ("KNOWN", "Thanh")
    assert last.bbox[0] == 12.0  # box follows the person while the name comes from the cache
    assert engine.embeds == 1 and recorder.jobs == []


def test_every_frame_is_relayed_even_when_no_face_is_present():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = []
    worker._track_frame(b"jpeg")
    assert recorder.relayed() == [[]]


def test_removed_visitor_loses_the_label_on_the_next_frame():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    run_next_job(worker, recorder)
    worker._track_frame(b"jpeg")
    assert recorder.relayed()[-1][0].result.status == "KNOWN"
    worker._gallery_state = ([], "v2")  # revoked: the gallery refresh dropped the entry
    worker._track_frame(b"jpeg")
    gone = recorder.relayed()[-1][0]
    assert (gone.result.status, gone.result.reason) == ("UNVERIFIED", "GALLERY_CHANGED")
    assert len(recorder.jobs) == 1


def test_answer_computed_across_a_gallery_change_is_thrown_away():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    engine.while_embedding = lambda: setattr(worker, "_gallery_state", ([], "v2"))
    run_next_job(worker, recorder)
    worker._track_frame(b"jpeg")
    assert recorder.relayed()[-1][0].result.status == "UNVERIFIED"
    assert len(recorder.jobs) == 1  # released, so the track can ask again


def test_failed_arcface_run_lets_the_track_ask_again():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    job = recorder.jobs.pop(0)
    worker._release(job)  # what the recognition thread does when embed() raised
    worker._track_frame(b"jpeg")
    assert len(recorder.jobs) == 1


def test_stranger_alert_on_one_trusted_unknown_arcface_and_is_sent_once():
    worker, engine, recorder = build()
    worker._gallery_state = member_gallery()
    engine.embedding = unit(7)  # nobody in the gallery
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    run_next_job(worker, recorder)
    # Alert-first: ingest fires as soon as ArcFace adopts UNKNOWN (no next-frame wait).
    ingests = recorder.named("_safe_ingest")
    assert len(ingests) == 1
    result, evidence, bbox, fingerprint, track_id, token = ingests[0]
    assert result.status == "UNKNOWN" and evidence is not None and track_id == "t1"
    assert bbox == [10, 10, 60, 60] and fingerprint == "f" * 64 and len(token) == 64
    worker._track_frame(b"jpeg")
    worker._track_frame(b"jpeg")
    assert len(recorder.named("_safe_ingest")) == 1  # evidence interval / once per episode
    assert len(recorder.named("_safe_heartbeat")) >= 1


def test_unverified_never_alerts_even_with_one_vote_gate():
    worker, engine, recorder = build(live_unknown_confirm_votes=1)
    worker._gallery_state = member_gallery()
    engine.faces = [face(quality=0.05)]
    worker._track_frame(b"jpeg")
    assert recorder.jobs == []
    assert recorder.named("_safe_ingest") == []


def test_pending_or_conflicting_states_are_never_reported_as_unverified_events():
    worker, engine, recorder = build(live_report_unverified=True, live_unverified_stable_sec=0.0)
    worker._gallery_state = member_gallery()
    engine.faces = [face()]
    for _ in range(3):
        worker._track_frame(b"jpeg")
    assert recorder.named("_safe_ingest") == []


def test_unusable_face_is_reported_only_when_enabled_and_never_sent_to_arcface():
    worker, engine, recorder = build(live_report_unverified=True, live_unverified_stable_sec=0.0)
    worker._gallery_state = member_gallery()
    engine.faces = [face(quality=0.05)]
    worker._track_frame(b"jpeg")
    assert recorder.jobs == []
    assert len(recorder.named("_safe_ingest")) == 1
    assert recorder.named("_safe_ingest")[0][0].reason == "NO_USABLE_FACE"


def test_frame_rate_drops_while_nobody_is_in_view_and_recovers_with_a_face():
    worker, engine, recorder = build(live_sample_fps=3.0, live_idle_fps=0.5, live_active_hold_sec=5.0)
    worker._gallery_state = member_gallery()
    assert worker._frame_interval() == 2.0          # empty camera: idle rate
    engine.faces = [face()]
    worker._track_frame(b"jpeg")
    assert abs(worker._frame_interval() - 1 / 3) < 1e-9   # a face: full rate


def test_adaptive_frame_rate_can_be_switched_off():
    worker, _, _ = build(live_sample_fps=2.0, live_idle_fps=0.0)
    assert worker._frame_interval() == 0.5
    worker, _, _ = build(live_sample_fps=2.0, live_idle_fps=5.0)  # idle faster than active: ignored
    assert worker._frame_interval() == 0.5
