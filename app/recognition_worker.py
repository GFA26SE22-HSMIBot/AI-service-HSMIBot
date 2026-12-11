"""Single-threaded ArcFace worker with a small prioritised queue.

ArcFace R100 is the expensive step (seconds per face on a CPU without AVX2), so
exactly one runs at a time and only a few requests may wait. Waiting jobs are
dropped, never run late, when they are too old or their track has changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Optional

log = logging.getLogger("hsmibot.recognition")


@dataclass
class RecognitionJob:
    track_id: str
    generation: int
    priority: int  # lower runs first (see tracking.PRIORITY_*)
    frame: Any
    face: Any
    created_at: float
    captured_at: Optional[str] = None


class RecognitionWorker:
    def __init__(
        self,
        process: Callable[[RecognitionJob], None],
        is_current: Callable[[str, int], bool],
        on_drop: Callable[[RecognitionJob], None],
        *,
        capacity: int = 4,
        max_age_sec: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._process = process
        self._is_current = is_current
        self._on_drop = on_drop
        self._capacity = max(1, capacity)
        self._max_age_sec = max_age_sec
        self._clock = clock
        self._cond = threading.Condition()
        self._queue: dict[str, RecognitionJob] = {}
        self._active: Optional[str] = None
        self._stopped = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="live-arcface", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def waiting(self) -> int:
        with self._cond:
            return len(self._queue)

    def submit(self, job: RecognitionJob) -> bool:
        """Queue a job; False if it was not accepted (caller must release the track)."""
        with self._cond:
            if self._stopped or job.track_id == self._active:
                return False
            queued = self._queue.get(job.track_id)
            if queued is not None:
                # A fresher frame of the same track replaces the waiting one.
                job.priority = min(job.priority, queued.priority)
                self._queue[job.track_id] = job
                self._cond.notify()
                return True
            if len(self._queue) >= self._capacity:
                worst = max(self._queue.values(), key=lambda item: (item.priority, -item.created_at))
                if job.priority >= worst.priority:
                    return False
                del self._queue[worst.track_id]
                self._drop(worst)
            self._queue[job.track_id] = job
            self._cond.notify()
            return True

    def _drop(self, job: RecognitionJob) -> None:
        try:
            self._on_drop(job)
        except Exception:  # noqa: BLE001
            log.exception("Recognition drop handler failed")

    def _take(self, timeout: Optional[float] = None) -> Optional[RecognitionJob]:
        """Next runnable job (best priority, then oldest), discarding stale ones."""
        deadline = None if timeout is None else self._clock() + timeout
        with self._cond:
            while True:
                if self._stopped:
                    return None
                if self._queue:
                    job = min(self._queue.values(), key=lambda item: (item.priority, item.created_at))
                    del self._queue[job.track_id]
                    stale = self._clock() - job.created_at > self._max_age_sec
                    if stale or not self._is_current(job.track_id, job.generation):
                        self._drop(job)
                        continue
                    self._active = job.track_id
                    return job
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def _run(self) -> None:
        while True:
            job = self._take()
            if job is None:
                return
            try:
                self._process(job)
            except Exception as exc:  # noqa: BLE001
                log.warning("Recognition failed: %s", type(exc).__name__)
                self._drop(job)
            finally:
                with self._cond:
                    self._active = None
