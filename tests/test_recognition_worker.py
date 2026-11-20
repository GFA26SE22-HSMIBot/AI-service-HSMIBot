import threading
import time

from app.recognition_worker import RecognitionJob, RecognitionWorker


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


def job(track, priority=0, at=0.0, generation=1):
    return RecognitionJob(track, generation, priority, frame=None, face=None, created_at=at)


def build(capacity=3, max_age=10.0, stale=()):
    clock = Clock()
    processed, dropped = [], []
    worker = RecognitionWorker(
        processed.append, lambda track, generation: (track, generation) not in stale, dropped.append,
        capacity=capacity, max_age_sec=max_age, clock=clock,
    )
    return worker, clock, processed, dropped


def test_best_priority_runs_first_then_oldest():
    worker, _, _, _ = build(capacity=5)
    for item in (job("reverify", 2, 1), job("retry-old", 1, 2), job("new-late", 0, 5), job("retry-new", 1, 3)):
        assert worker.submit(item)
    order = []
    for _ in range(4):
        taken = worker._take(timeout=0)
        order.append(taken.track_id)
        worker._active = None
    assert order == ["new-late", "retry-old", "retry-new", "reverify"]


def test_fresher_frame_of_a_waiting_track_replaces_it_and_keeps_best_priority():
    worker, _, _, dropped = build()
    worker.submit(job("t1", 0, at=1))
    fresh = job("t1", 2, at=4)
    assert worker.submit(fresh)
    assert worker.waiting() == 1
    taken = worker._take(timeout=0)
    assert taken is fresh and taken.priority == 0
    assert dropped == []  # the track stays claimed by the replacement


def test_full_queue_makes_room_for_more_urgent_work_and_refuses_less_urgent():
    worker, _, _, dropped = build(capacity=2)
    worker.submit(job("old-reverify", 2, at=1))
    worker.submit(job("retry", 1, at=2))
    assert not worker.submit(job("another-reverify", 2, at=3))
    assert worker.submit(job("new-face", 0, at=4))
    assert [d.track_id for d in dropped] == ["old-reverify"]
    assert {worker._take(timeout=0).track_id, worker._take(timeout=0).track_id} == {"retry", "new-face"}


def test_job_older_than_max_age_is_dropped_not_run():
    worker, clock, _, dropped = build(max_age=10)
    worker.submit(job("old", 0, at=0))
    worker.submit(job("fresh", 1, at=95))
    clock.value = 100
    assert worker._take(timeout=0).track_id == "fresh"
    assert [d.track_id for d in dropped] == ["old"]


def test_job_for_a_track_that_changed_is_dropped_not_run():
    worker, _, _, dropped = build(stale={("t1", 1)})
    worker.submit(job("t1", 0, generation=1))
    worker.submit(job("t2", 1, generation=1))
    assert worker._take(timeout=0).track_id == "t2"
    assert [d.track_id for d in dropped] == ["t1"]


def test_track_being_recognised_is_not_queued_again():
    worker, _, _, _ = build()
    worker.submit(job("t1"))
    assert worker._take(timeout=0).track_id == "t1"
    assert not worker.submit(job("t1"))
    worker._active = None
    assert worker.submit(job("t1"))


def test_empty_queue_times_out_without_a_job():
    worker, _, _, _ = build()
    assert worker._take(timeout=0) is None


def test_thread_runs_jobs_one_at_a_time_and_survives_a_failing_job():
    done, dropped, running = threading.Event(), [], []
    peak = {"now": 0, "max": 0}
    lock = threading.Lock()

    def process(item):
        with lock:
            peak["now"] += 1
            peak["max"] = max(peak["max"], peak["now"])
        try:
            if item.track_id == "boom":
                raise RuntimeError("model failed")
            running.append(item.track_id)
            if item.track_id == "last":
                done.set()
        finally:
            with lock:
                peak["now"] -= 1

    worker = RecognitionWorker(process, lambda *_: True, dropped.append, capacity=5)
    now = time.monotonic()
    worker.submit(job("first", 0, at=now))
    worker.submit(job("boom", 1, at=now + 0.001))
    worker.submit(job("last", 2, at=now + 0.002))
    worker.start()
    assert done.wait(5)
    worker.stop()
    assert running == ["first", "last"]
    assert [d.track_id for d in dropped] == ["boom"]
    assert peak["max"] == 1
