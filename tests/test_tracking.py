import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from app.identity import MatchResult
from app.tracking import FaceTracker, PRIORITY_NEW, PRIORITY_RETRY, PRIORITY_REVERIFY


class Clock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def face(x1, y1, x2, y2, quality=0.8):
    return SimpleNamespace(bbox=np.array([x1, y1, x2, y2], dtype=np.float32), quality=quality)


def unknown(similarity=0.1):
    return MatchResult("UNKNOWN", "NO_MATCH", None, similarity, 0.1)


def known(subject_id=1, kind="MEMBER", valid_until=None):
    entry = SimpleNamespace(subject_kind=kind, subject_id=subject_id, display_name=f"P{subject_id}",
                            valid_until=valid_until)
    status = "VISITOR" if kind == "VISITOR" else "KNOWN"
    return MatchResult(status, "MATCH", entry, 0.8, 0.2)


def tracker(clock=None, **overrides):
    options = dict(iou_threshold=0.25, ttl_sec=100, reverify_sec=20, retry_sec=5, cache_ttl_sec=30,
                   identity_gap_sec=60, swap_iou=0.15, clock=clock or Clock())
    options.update(overrides)
    return FaceTracker(**options)


def one(tr, box=(10, 10, 50, 50), quality=0.8, evidence=b"frame"):
    return tr.update([face(*box, quality)], evidence)[0]


def recognize(tr, view, result, token=None):
    assert tr.begin_recognition(view.track_id, view.generation)
    return tr.apply_recognition(view.track_id, view.generation, result, token)


# ----------------------------------------------------------------- tracking

def test_tracks_multiple_faces_independently_and_keeps_ids():
    tr = tracker()
    first = tr.update([face(10, 10, 50, 50), face(100, 10, 140, 50)], b"one")
    second = tr.update([face(14, 10, 54, 50), face(104, 10, 144, 50)], b"two")
    assert [v.track_id for v in first] == ["t1", "t2"]
    assert [v.track_id for v in second] == ["t1", "t2"]
    assert all(v.hits == 2 for v in second)


def test_best_quality_frame_is_kept_as_evidence():
    tr = tracker()
    one(tr, quality=0.5, evidence=b"low")
    one(tr, (11, 10, 51, 50), quality=0.9, evidence=b"high")
    view = one(tr, (12, 10, 52, 50), quality=0.7, evidence=b"medium")
    assert view.best_evidence == b"high"


def test_each_face_matches_its_own_track_even_when_detections_arrive_reordered():
    tr = tracker()
    tr.update([face(10, 10, 50, 50), face(200, 10, 240, 50)])
    views = tr.update([face(204, 10, 244, 50), face(14, 10, 54, 50)])
    assert [(v.track_id, v.bbox[0]) for v in views] == [("t1", 14.0), ("t2", 204.0)]


# ---------------------------------------------------------- recognition cache

def test_new_track_is_unverified_and_asks_for_recognition_first():
    view = one(tracker())
    assert (view.result.status, view.result.reason) == ("UNVERIFIED", "RECOGNITION_PENDING")
    assert view.recognition_priority == PRIORITY_NEW


def test_low_quality_face_is_shown_unusable_and_not_sent_to_arcface():
    view = one(tracker(min_quality=0.35), quality=0.1)
    assert view.result.reason == "NO_USABLE_FACE"
    assert view.recognition_priority is None


def test_cache_hit_keeps_the_name_without_asking_arcface_again():
    clock = Clock()
    tr = tracker(clock)
    view = one(tr)
    assert recognize(tr, view, known(7, "VISITOR"))
    clock.advance(1)
    cached = one(tr, (12, 10, 52, 50))
    assert cached.result.status == "VISITOR"
    assert cached.result.entry.subject_id == 7
    assert cached.recognition_priority is None


def test_pending_job_is_not_requested_twice_until_released():
    tr = tracker()
    view = one(tr)
    assert tr.begin_recognition(view.track_id, view.generation)
    assert not tr.begin_recognition(view.track_id, view.generation)
    assert one(tr, (11, 10, 51, 50)).recognition_priority is None
    tr.release_recognition(view.track_id, view.generation)
    assert one(tr, (12, 10, 52, 50)).recognition_priority == PRIORITY_NEW


def test_identified_person_is_reverified_periodically_but_keeps_label_meanwhile():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), known())
    clock.advance(19)
    assert one(tr).recognition_priority is None
    clock.advance(2)
    due = one(tr)
    assert due.result.status == "KNOWN"
    assert due.recognition_priority == PRIORITY_REVERIFY


def test_name_not_reverified_within_cache_ttl_reverts_to_unverified():
    clock = Clock()
    tr = tracker(clock, ttl_sec=60, identity_gap_sec=60)
    recognize(tr, one(tr), known())
    clock.advance(31)
    view = one(tr)
    assert (view.result.status, view.result.reason) == ("UNVERIFIED", "RECOGNITION_EXPIRED")
    assert view.recognition_priority == PRIORITY_NEW


def test_unknown_is_retried_sooner_than_an_identified_person():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), unknown())
    clock.advance(4)
    assert one(tr).recognition_priority is None
    clock.advance(2)
    assert one(tr).recognition_priority == PRIORITY_RETRY


def test_unknown_needs_agreeing_results_before_it_counts_as_confirmed():
    clock = Clock()
    tr = tracker(clock)
    view = one(tr)
    recognize(tr, view, unknown())
    assert one(tr).confirmations == 1
    clock.advance(6)
    recognize(tr, one(tr), unknown())
    assert one(tr).confirmations == 2


def test_unknown_streak_is_broken_by_a_different_answer():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), unknown())
    clock.advance(6)
    recognize(tr, one(tr), MatchResult("UNVERIFIED", "AMBIGUOUS", None, 0.3, 0.0))
    clock.advance(6)
    recognize(tr, one(tr), unknown())
    assert one(tr).confirmations == 1


def test_unknown_person_recognised_later_is_labelled_immediately():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), unknown())
    clock.advance(6)
    recognize(tr, one(tr), known(3))
    assert one(tr).result.status == "KNOWN"


def test_contradicting_answer_hides_the_name_and_needs_two_agreeing_results():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), known(1))
    clock.advance(21)
    recognize(tr, one(tr), unknown())
    conflict = one(tr)
    assert (conflict.result.status, conflict.result.reason) == ("UNVERIFIED", "IDENTITY_CONFLICT")
    assert conflict.recognition_priority == PRIORITY_RETRY  # look again right away
    recognize(tr, conflict, unknown())
    assert one(tr).result.status == "UNKNOWN"


def test_contradiction_followed_by_original_person_is_not_adopted_on_one_vote():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), known(1))
    clock.advance(21)
    recognize(tr, one(tr), known(2))
    assert one(tr).result.reason == "IDENTITY_CONFLICT"
    recognize(tr, one(tr), known(1))
    assert one(tr).result.reason == "IDENTITY_CONFLICT"
    recognize(tr, one(tr), known(1))
    assert one(tr).result.entry.subject_id == 1


def test_inconclusive_answer_does_not_remove_or_refresh_a_known_name():
    clock = Clock()
    tr = tracker(clock)
    recognize(tr, one(tr), known(1))
    clock.advance(21)
    recognize(tr, one(tr), MatchResult("UNVERIFIED", "AMBIGUOUS", None, 0.3, 0.0))
    view = one(tr)
    assert view.result.status == "KNOWN"
    assert view.recognition_priority == PRIORITY_REVERIFY  # still overdue


def test_subject_token_stays_the_one_from_the_first_answer():
    tr = tracker()
    view = one(tr)
    recognize(tr, view, unknown(), token="a" * 64)
    assert one(tr).subject_token == "a" * 64
    tr.begin_recognition(view.track_id, view.generation)
    tr.apply_recognition(view.track_id, view.generation, unknown(), "b" * 64)
    assert one(tr).subject_token == "a" * 64


# ------------------------------------------------------------------- safety

def test_late_result_for_a_track_that_expired_is_discarded():
    clock = Clock()
    tr = tracker(clock, ttl_sec=5)
    view = one(tr)
    assert tr.begin_recognition(view.track_id, view.generation)
    clock.advance(6)
    assert tr.update([], None) == []
    assert not tr.apply_recognition(view.track_id, view.generation, known(), None)
    assert not tr.is_current(view.track_id, view.generation)


def test_result_from_before_a_gallery_change_is_discarded():
    tr = tracker()
    view = one(tr)
    assert tr.begin_recognition(view.track_id, view.generation)
    tr.invalidate_identities()
    assert not tr.apply_recognition(view.track_id, view.generation, known(), None)
    assert one(tr).result.status == "UNVERIFIED"


def test_gallery_change_forgets_cached_names_and_requests_recognition():
    tr = tracker()
    recognize(tr, one(tr), known())
    tr.invalidate_identities("GALLERY_CHANGED")
    view = one(tr)
    assert (view.result.status, view.result.reason) == ("UNVERIFIED", "GALLERY_CHANGED")
    assert view.recognition_priority == PRIORITY_NEW


def test_crossing_faces_lose_their_names_and_are_not_recognised_while_overlapping():
    clock = Clock()
    tr = tracker(clock)
    left, right = tr.update([face(10, 10, 50, 50), face(70, 10, 110, 50)])
    recognize(tr, left, known(1))
    recognize(tr, right, known(2))
    old_generations = {left.track_id: left.generation, right.track_id: right.generation}
    clock.advance(1)
    crossing = tr.update([face(30, 10, 70, 50), face(50, 10, 90, 50)])
    assert len(crossing) == 2
    for view in crossing:
        assert view.result.status == "UNVERIFIED"
        assert view.result.reason == "TRACK_AMBIGUOUS"
        assert view.recognition_priority is None
        assert view.generation != old_generations[view.track_id]


def test_result_computed_before_a_crossing_cannot_label_the_wrong_person():
    clock = Clock()
    tr = tracker(clock)
    left, right = tr.update([face(10, 10, 50, 50), face(70, 10, 110, 50)])
    assert tr.begin_recognition(left.track_id, left.generation)
    clock.advance(1)
    tr.update([face(30, 10, 70, 50), face(50, 10, 90, 50)])  # faces overlap: IDs may swap
    assert not tr.apply_recognition(left.track_id, left.generation, known(1), None)


def test_faces_that_separate_again_are_recognised_afresh():
    clock = Clock()
    tr = tracker(clock)
    tr.update([face(10, 10, 50, 50), face(70, 10, 110, 50)])
    clock.advance(1)
    tr.update([face(30, 10, 70, 50), face(50, 10, 90, 50)])
    clock.advance(1)
    apart = tr.update([face(10, 10, 50, 50), face(70, 10, 110, 50)])
    assert [v.recognition_priority for v in apart] == [PRIORITY_NEW, PRIORITY_NEW]


def test_a_ghost_track_that_left_long_ago_does_not_block_a_visible_person():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    tr.update([face(10, 10, 50, 50), face(50, 10, 90, 50)])
    clock.advance(1)
    tr.update([face(50, 10, 90, 50)])  # the left person walks out; their track lingers as a ghost
    clock.advance(5)
    # The remaining person leans toward where the ghost last stood (overlaps it, still matches itself).
    near_ghost = tr.update([face(38, 10, 78, 50)])[0]
    assert near_ghost.track_id == "t2"
    assert near_ghost.result.reason != "TRACK_AMBIGUOUS"
    assert near_ghost.recognition_priority == PRIORITY_NEW


def test_a_track_that_just_disappeared_still_counts_as_a_swap_risk():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    left, right = tr.update([face(10, 10, 50, 50), face(50, 10, 90, 50)])
    recognize(tr, right, known(2))
    clock.advance(1)
    # One frame later only one box is found, sitting between the two previous positions.
    only = tr.update([face(30, 10, 70, 50)])[0]
    assert only.result.reason == "TRACK_AMBIGUOUS"
    assert only.recognition_priority is None


def test_track_seen_again_after_a_long_gap_forgets_its_name():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    recognize(tr, one(tr), known(1))
    clock.advance(10)  # person left; someone else may now stand in the same place
    view = one(tr)
    assert view.result.status == "UNVERIFIED"
    assert view.recognition_priority == PRIORITY_NEW


def test_short_gap_between_frames_keeps_the_name():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    recognize(tr, one(tr), known(1))
    clock.advance(2)
    assert one(tr).result.status == "KNOWN"


def test_visitor_name_ends_when_its_validity_ends_even_if_cached():
    tr = tracker()
    soon = datetime.now(timezone.utc) + timedelta(milliseconds=150)
    recognize(tr, one(tr), known(9, "VISITOR", valid_until=soon))
    assert one(tr).result.status == "VISITOR"
    time.sleep(0.2)
    view = one(tr)
    assert (view.result.status, view.result.reason) == ("UNVERIFIED", "IDENTITY_EXPIRED")


def test_a_lost_job_does_not_block_recognition_forever():
    clock = Clock()
    tr = tracker(clock, job_timeout_sec=30, ttl_sec=100)
    view = one(tr)
    assert tr.begin_recognition(view.track_id, view.generation)
    clock.advance(10)
    assert one(tr).recognition_priority is None
    clock.advance(25)
    assert one(tr, (11, 10, 51, 50)).recognition_priority == PRIORITY_NEW


def test_event_and_presence_timestamps_are_recorded_on_the_track():
    clock = Clock()
    tr = tracker(clock)
    view = one(tr)
    assert view.last_event_at == float("-inf")
    tr.mark_event(view.track_id)
    tr.mark_presence(view.track_id)
    refreshed = one(tr)
    assert refreshed.last_event_at == tr.now() == refreshed.last_presence_at


# ---------------------------------------------- motion-aware matching (slow frame rate)

def walking(tr, clock, start_x, step, frames, width=90, height=120, y=50, dt=0.8):
    """One face moving `step` px per frame; returns the views of every frame."""
    views = []
    for index in range(frames):
        x = start_x + step * index
        views.append(tr.update([face(x, y, x + width, y + height + y)], b"f")[0])
        clock.advance(dt)
    return views


def test_a_walking_person_keeps_one_track_id_when_frames_are_far_apart():
    # 60 px per 0.8 s on a 90 px face: IoU is only 0.2, below the 0.25 gate that used to drop the ID.
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    views = walking(tr, clock, 100, 60, 12)
    assert {v.track_id for v in views} == {"t1"}
    assert views[-1].hits == 12


def test_a_fast_person_is_followed_by_the_predicted_position():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    # 110 px per 0.8 s is more than a face width: the plain distance rule alone would lose it.
    views = walking(tr, clock, 0, 110, 10)
    assert {v.track_id for v in views} == {"t1"}


def test_a_jump_beyond_the_gate_starts_a_new_track_instead_of_guessing():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    first = one(tr, (100, 50, 190, 170))
    clock.advance(0.8)
    second = one(tr, (600, 50, 690, 170))
    assert first.track_id != second.track_id


def test_a_much_larger_or_smaller_face_is_not_the_same_track():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    first = one(tr, (100, 50, 190, 170))
    clock.advance(0.8)
    bigger = one(tr, (60, 10, 330, 330))  # same place, about three times the size
    assert bigger.track_id != first.track_id


def test_walking_past_a_standing_person_keeps_both_names():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    standing = (400, 50, 490, 170)
    start = tr.update([face(0, 50, 90, 170), face(*standing)], b"f")
    a, b = sorted(start, key=lambda v: v.bbox[0])
    assert recognize(tr, a, known(1)) and recognize(tr, b, known(2))
    for step in range(1, 5):
        clock.advance(0.8)
        x = 50 * step
        views = sorted(tr.update([face(x, 50, x + 90, 170), face(*standing)], b"f"), key=lambda v: v.bbox[0])
        assert [v.track_id for v in views] == [a.track_id, b.track_id]
        assert [v.result.status for v in views] == ["KNOWN", "KNOWN"]
        assert [v.result.entry.subject_id for v in views] == [1, 2]


def test_two_people_crossing_lose_their_names_instead_of_swapping_them():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    start = tr.update([face(0, 50, 90, 170), face(300, 50, 390, 170)], b"f")
    a, b = sorted(start, key=lambda v: v.bbox[0])
    assert recognize(tr, a, known(1)) and recognize(tr, b, known(2))
    names = []
    for step in range(1, 7):
        clock.advance(0.8)
        views = tr.update([face(50 * step, 50, 50 * step + 90, 170), face(300 - 50 * step, 50, 390 - 50 * step, 170)], b"f")
        names.append({(v.track_id, v.result.status, getattr(v.result.entry, "subject_id", None)) for v in views})
    # While they overlap, no cached name may survive on a track that could have been swapped.
    overlapping = [snapshot for snapshot in names if any(status == "UNVERIFIED" for _, status, _ in snapshot)]
    assert overlapping, "crossing faces were never flagged as ambiguous"
    for snapshot in names:
        for track_id, status, subject in snapshot:
            if status == "KNOWN":
                assert (track_id, subject) in {(a.track_id, 1), (b.track_id, 2)}


def test_a_small_box_inside_a_big_face_does_not_unlabel_the_big_face():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    big = one(tr, (100, 50, 220, 200))
    assert recognize(tr, big, known(3))
    clock.advance(0.8)
    views = tr.update([face(100, 50, 220, 200), face(130, 80, 160, 115)], b"f")  # a fragment of the same face
    named = [v for v in views if v.track_id == big.track_id][0]
    assert named.result.status == "KNOWN" and named.result.entry.subject_id == 3


def test_a_duplicate_track_of_the_same_face_does_not_keep_the_real_one_unlabeled():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    first = one(tr, (100, 50, 190, 170))
    clock.advance(0.8)
    jumped = one(tr, (330, 50, 420, 170))   # too far: a new track for what is really the same face
    assert jumped.track_id != first.track_id
    clock.advance(0.8)
    back = one(tr, (340, 50, 430, 170))     # keeps following the new track only
    assert back.track_id == jumped.track_id
    assert back.result.reason != "TRACK_AMBIGUOUS"


def test_velocity_is_reset_after_a_long_gap_so_a_returning_face_is_not_extrapolated():
    clock = Clock()
    tr = tracker(clock, identity_gap_sec=3)
    walking(tr, clock, 100, 60, 5)      # last box at x=340, moving right
    assert np.linalg.norm(tr._tracks["t1"].velocity) > 0
    clock.advance(10)
    back = one(tr, (345, 50, 435, 170))
    assert back.track_id == "t1"
    assert tr._tracks["t1"].velocity.tolist() == [0.0, 0.0]


def test_has_recent_face_follows_the_last_sighting():
    clock = Clock()
    tr = tracker(clock)
    assert not tr.has_recent_face(5)
    one(tr)
    assert tr.has_recent_face(5)
    clock.advance(6)
    assert not tr.has_recent_face(5)
