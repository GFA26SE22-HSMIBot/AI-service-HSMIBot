"""Face tracker with a per-track recognition cache for the live worker.

Tracking and recognition run on different threads. The tracker follows faces
between frames and remembers, per track, who ArcFace said the person was.
A face is matched to a track by box overlap (IoU) or by the distance between
box centres, normalised by face size and measured from the position predicted
from the track's velocity; a face whose size changed implausibly is never
matched. The distance rule keeps one ID for a moving person even when frames
are far apart, which IoU alone cannot. Track IDs describe motion in one camera session and are never
an identity by themselves: a cached identity is only trusted while the track
is continuous, unambiguous and recently verified, and an ArcFace result is
only accepted for the exact track generation it was computed for.

Safety rules, all enforced here so the worker cannot bypass them:

* A track without a verified identity is shown as UNVERIFIED, never guessed.
* Two overlapping faces (possible ID swap) lose their identities and are
  recognised again once they separate.
* A track seen again after a long gap (the person may have left and someone
  else taken the same spot) loses its identity.
* An identified person is re-verified periodically; a different answer first
  drops the label to UNVERIFIED and needs two agreeing results to change it.
* A result computed for an older generation (ID swap, gallery change, track
  expired) is discarded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import itertools
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from .identity import IDENTIFIED, MatchResult

PRIORITY_NEW = 0        # no identity yet: the person is waiting for a label
PRIORITY_RETRY = 1      # unknown/unverified/conflicting: look again soon
PRIORITY_REVERIFY = 2   # identified and still trusted: periodic confirmation only

_NEVER = float("-inf")


@dataclass
class Track:
    track_id: str
    generation: int
    bbox: np.ndarray
    quality: float
    first_seen: float
    last_seen: float
    hits: int = 1
    identity: Optional[MatchResult] = None
    verified_at: float = 0.0
    confirmations: int = 0
    candidate: Optional[MatchResult] = None
    candidate_count: int = 0
    note_reason: Optional[str] = None
    job_pending: bool = False
    pending_since: float = 0.0
    last_attempt_at: float = _NEVER
    last_event_at: float = _NEVER
    last_presence_at: float = _NEVER
    best_quality: float = -1.0
    best_evidence: Optional[bytes] = None
    subject_token: Optional[str] = None
    ambiguous: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))  # centre, px/s


@dataclass(frozen=True)
class TrackView:
    """Immutable snapshot of one track for the frame that was just processed."""

    track_id: str
    generation: int
    face: Any
    bbox: tuple[float, float, float, float]
    quality: float
    hits: int
    stable_sec: float
    result: MatchResult
    confirmations: int
    subject_token: Optional[str]
    best_evidence: Optional[bytes]
    last_event_at: float
    last_presence_at: float
    recognition_priority: Optional[int]


def _identity_key(result: MatchResult) -> tuple:
    if result.status in IDENTIFIED and result.entry is not None:
        return (result.status, result.entry.subject_kind, result.entry.subject_id)
    return (result.status, None, None)


class FaceTracker:
    def __init__(
        self,
        iou_threshold: float = 0.25,
        ttl_sec: float = 2.0,
        *,
        min_quality: float = 0.0,
        min_recognition_size: int = 0,
        reverify_sec: float = 20.0,
        retry_sec: float = 5.0,
        cache_ttl_sec: float = 30.0,
        identity_gap_sec: float = 3.0,
        swap_iou: float = 0.15,
        job_timeout_sec: float = 30.0,
        match_gate: float = 1.0,
        max_size_change: float = 2.0,
        max_predict_sec: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Centre distance, in face sizes, beyond which a face cannot continue a track.
        self._match_gate = max(0.1, match_gate)
        # A face may be at most this many times larger/smaller (linear) than the track.
        self._max_size_change = max(1.0, max_size_change)
        self._max_predict_sec = max_predict_sec
        self._iou_threshold = iou_threshold
        self._ttl_sec = ttl_sec
        self._min_quality = min_quality
        # 0 = no extra size gate beyond detection. Live uses 32 while detect keeps 24.
        self._min_recognition_size = max(0, int(min_recognition_size))
        self._reverify_sec = reverify_sec
        self._retry_sec = retry_sec
        self._cache_ttl_sec = cache_ttl_sec
        self._identity_gap_sec = identity_gap_sec
        self._swap_iou = swap_iou
        self._job_timeout_sec = job_timeout_sec
        self._clock = clock
        self._lock = threading.RLock()
        self._tracks: dict[str, Track] = {}
        self._next_id = 1
        self._generations = itertools.count(1)

    def now(self) -> float:
        return self._clock()

    def has_recent_face(self, within_sec: float) -> bool:
        """True if any face was seen in the last `within_sec` seconds (drives adaptive FPS)."""
        with self._lock:
            now = self._clock()
            return any(now - track.last_seen <= within_sec for track in self._tracks.values())

    # ------------------------------------------------------------------ frames

    def update(self, detections: list[Any], evidence: Optional[bytes] = None) -> list[TrackView]:
        """Match this frame's detections to tracks. Detections need `.bbox` and `.quality`."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            ordered = sorted(detections, key=lambda face: float(face.bbox[0]))
            boxes = [np.asarray(face.bbox, dtype=np.float32) for face in ordered]
            keys = list(self._tracks)
            affinity = [[self._affinity(box, self._tracks[key], now) for key in keys] for box in boxes]
            ambiguous = self._ambiguous_tracks(affinity, keys, now)
            assigned = self._assign(affinity, keys)

            touched: list[tuple[Track, Any]] = []
            for index, face in enumerate(ordered):
                key = assigned.get(index)
                if key is None:
                    track = Track(f"t{self._next_id}", next(self._generations), boxes[index], 0.0, now, now)
                    self._next_id += 1
                    self._tracks[track.track_id] = track
                else:
                    track = self._tracks[key]
                    if now - track.last_seen > self._identity_gap_sec:
                        self._reset_identity(track, "RECOGNITION_PENDING")
                    self._learn_motion(track, boxes[index], now)
                    track.bbox = boxes[index]
                    track.last_seen = now
                    track.hits += 1
                track.quality = float(face.quality)
                if evidence is not None and track.quality > track.best_quality:
                    track.best_quality = track.quality
                    track.best_evidence = evidence
                touched.append((track, face))

            # Overlapping faces can swap IDs; never keep a name across that.
            for left, right in itertools.combinations([track for track, _ in touched], 2):
                if self._iou(left.bbox, right.bbox) >= self._swap_iou and self._similar_size(left.bbox, right.bbox):
                    ambiguous.update((left.track_id, right.track_id))
            views = []
            for track, face in touched:
                track.ambiguous = track.track_id in ambiguous
                if track.ambiguous:
                    self._reset_identity(track, "TRACK_AMBIGUOUS")
                elif track.note_reason == "TRACK_AMBIGUOUS":
                    track.note_reason = None  # the faces separated; the track just awaits ArcFace
                self._expire_identity(track, now)
                views.append(self._view(track, face, now))
            return views

    def _ambiguous_tracks(self, affinity: list[list[float]], keys: list[str], now: float) -> set[str]:
        """Tracks that two faces, or two tracks and one face, compete for with similar claim.

        A clear winner (the runner-up has under `_COMPETITOR_SHARE` of its affinity) is a
        normal match, not an ambiguity: a person walking past another keeps their own ID.
        """
        # A track unseen for longer than the identity gap has already lost its name and can
        # no longer swap with anyone; counting it would keep a visible person unlabeled until
        # the ghost expires.
        live = [now - self._tracks[key].last_seen <= self._identity_gap_sec for key in keys]
        found: set[str] = set()
        for row in affinity:  # one face claimed by several tracks
            claims = [(value, column) for column, value in enumerate(row) if live[column] and value > 0]
            if len(claims) >= 2:
                best = max(value for value, _ in claims)
                close = [column for value, column in claims if value >= self._COMPETITOR_SHARE * best]
                if len(close) >= 2:
                    found.update(keys[column] for column in close)
        for column, key in enumerate(keys):  # several faces claiming one track
            if not live[column]:
                continue
            claims = [row[column] for row in affinity if row[column] > 0]
            if len(claims) >= 2 and sorted(claims)[-2] >= self._COMPETITOR_SHARE * max(claims):
                found.add(key)
        return found

    _COMPETITOR_SHARE = 0.6

    @staticmethod
    def _centre(box: np.ndarray) -> np.ndarray:
        return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float32)

    @staticmethod
    def _size(box: np.ndarray) -> float:
        return float(np.sqrt(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])))

    def _similar_size(self, left: np.ndarray, right: np.ndarray) -> bool:
        small, large = sorted((self._size(left), self._size(right)))
        return small > 0 and large / small <= self._max_size_change

    def _affinity(self, box: np.ndarray, track: Track, now: float) -> float:
        """How well `box` continues `track`: 0 means it cannot, up to 1 for a perfect match."""
        track_size, face_size = self._size(track.bbox), self._size(box)
        if track_size <= 1.0 or face_size <= 1.0:
            return 0.0
        if max(face_size / track_size, track_size / face_size) > self._max_size_change:
            return 0.0  # a face does not grow or shrink this much between two frames
        horizon = max(0.0, min(now - track.last_seen, self._max_predict_sec))
        shift = np.concatenate([track.velocity * horizon] * 2)
        predicted = track.bbox + shift
        overlap = max(self._iou(box, track.bbox), self._iou(box, predicted))
        if overlap < self._iou_threshold:
            overlap = 0.0
        centre = self._centre(box)
        distance = min(
            float(np.linalg.norm(centre - self._centre(predicted))),
            float(np.linalg.norm(centre - self._centre(track.bbox))),
        ) / track_size
        nearness = max(0.0, 1.0 - distance / self._match_gate)
        return max(overlap, nearness)

    def _learn_motion(self, track: Track, box: np.ndarray, now: float) -> None:
        elapsed = now - track.last_seen
        if elapsed <= 0.0 or elapsed > self._identity_gap_sec:
            track.velocity = np.zeros(2, dtype=np.float32)
            return
        velocity = (self._centre(box) - self._centre(track.bbox)) / elapsed
        limit = 3.0 * self._size(track.bbox)  # faster than 3 face sizes per second is noise
        speed = float(np.linalg.norm(velocity))
        if speed > limit > 0:
            velocity = velocity * (limit / speed)
        track.velocity = (0.5 * track.velocity + 0.5 * velocity).astype(np.float32)

    def _assign(self, affinity: list[list[float]], keys: list[str]) -> dict[int, str]:
        pairs = sorted(
            ((value, row, column) for row, values in enumerate(affinity)
             for column, value in enumerate(values) if value > 0),
            key=lambda item: (-item[0], item[1], item[2]),
        )
        assigned: dict[int, str] = {}
        taken: set[int] = set()
        for _, row, column in pairs:
            if row in assigned or column in taken:
                continue
            assigned[row] = keys[column]
            taken.add(column)
        return assigned

    def _expire(self, now: float) -> None:
        self._tracks = {
            key: track for key, track in self._tracks.items()
            if now - track.last_seen <= self._ttl_sec
        }

    # --------------------------------------------------------------- identity

    def _reset_identity(self, track: Track, reason: str, *, new_generation: bool = True) -> None:
        track.identity = None
        track.candidate = None
        track.candidate_count = 0
        track.confirmations = 0
        track.verified_at = 0.0
        track.note_reason = reason
        track.last_attempt_at = _NEVER
        if new_generation:
            # Results still being computed belong to the old identity.
            track.generation = next(self._generations)
            track.job_pending = False

    def _expire_identity(self, track: Track, now: float) -> None:
        identity = track.identity
        if identity is None or identity.status not in IDENTIFIED:
            return
        valid_until = getattr(identity.entry, "valid_until", None)
        if valid_until is not None and valid_until <= datetime.now(timezone.utc):
            self._reset_identity(track, "IDENTITY_EXPIRED")
        elif now - track.verified_at > self._cache_ttl_sec:
            self._reset_identity(track, "RECOGNITION_EXPIRED", new_generation=False)

    @staticmethod
    def _face_size(bbox: tuple[float, float, float, float]) -> float:
        return min(bbox[2] - bbox[0], bbox[3] - bbox[1])

    def _below_recognition_size(self, track: Track) -> bool:
        return (
            self._min_recognition_size > 0
            and self._face_size(track.bbox) < self._min_recognition_size
        )

    def _display(self, track: Track) -> MatchResult:
        if track.identity is not None:
            return track.identity
        if track.quality < self._min_quality:
            reason = "NO_USABLE_FACE"
        elif self._below_recognition_size(track):
            # Detected for overlay, but too small for ArcFace / stranger alerts.
            reason = "BELOW_RECOGNITION_SIZE"
        else:
            reason = track.note_reason or "RECOGNITION_PENDING"
        return MatchResult("UNVERIFIED", reason, None, None, None)

    def _priority(self, track: Track, now: float) -> Optional[int]:
        if track.ambiguous or track.quality < self._min_quality:
            return None
        if self._below_recognition_size(track):
            return None
        if track.job_pending and now - track.pending_since < self._job_timeout_sec:
            return None
        identity = track.identity
        if identity is None:
            return PRIORITY_NEW
        if identity.status in IDENTIFIED:
            return PRIORITY_REVERIFY if now - track.verified_at >= self._reverify_sec else None
        return PRIORITY_RETRY if now - track.last_attempt_at >= self._retry_sec else None

    def _view(self, track: Track, face: Any, now: float) -> TrackView:
        x1, y1, x2, y2 = (float(value) for value in track.bbox)
        return TrackView(
            track_id=track.track_id,
            generation=track.generation,
            face=face,
            bbox=(x1, y1, x2, y2),
            quality=track.quality,
            hits=track.hits,
            stable_sec=max(0.0, track.last_seen - track.first_seen),
            result=self._display(track),
            confirmations=track.confirmations,
            subject_token=track.subject_token,
            best_evidence=track.best_evidence,
            last_event_at=track.last_event_at,
            last_presence_at=track.last_presence_at,
            recognition_priority=self._priority(track, now),
        )

    # ------------------------------------------------------------ recognition

    def begin_recognition(self, track_id: str, generation: int) -> bool:
        """Claim the track for one ArcFace job; False if it is gone, stale or already claimed."""
        with self._lock:
            track = self._tracks.get(track_id)
            now = self._clock()
            if track is None or track.generation != generation:
                return False
            if track.job_pending and now - track.pending_since < self._job_timeout_sec:
                return False
            track.job_pending = True
            track.pending_since = now
            track.last_attempt_at = now
            return True

    def release_recognition(self, track_id: str, generation: int) -> None:
        """The claimed job produced no usable result (dropped, stale or failed); allow another."""
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None and track.generation == generation and track.job_pending:
                track.job_pending = False
                track.last_attempt_at = _NEVER

    def is_current(self, track_id: str, generation: int) -> bool:
        with self._lock:
            track = self._tracks.get(track_id)
            return track is not None and track.generation == generation

    def apply_recognition(
        self, track_id: str, generation: int, result: MatchResult, subject_token: Optional[str] = None,
        *, evidence: Optional[bytes] = None,
    ) -> bool:
        """Store an ArcFace result for the exact track generation it was computed for."""
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None or track.generation != generation:
                return False
            now = self._clock()
            track.job_pending = False
            track.last_attempt_at = now
            if track.subject_token is None:
                track.subject_token = subject_token
            if evidence:
                # Prefer the JPEG/frame used for this recognition over older track-quality picks.
                track.best_evidence = evidence
            self._expire_identity(track, now)
            self._merge(track, result, now)
            return True

    def _adopt(self, track: Track, result: MatchResult, confirmations: int, now: float) -> None:
        track.identity = result
        track.verified_at = now
        track.confirmations = confirmations
        track.candidate = None
        track.candidate_count = 0
        track.note_reason = None

    def _merge(self, track: Track, result: MatchResult, now: float) -> None:
        current = track.identity
        if track.candidate is not None:
            # Conflict pending: only two agreeing results may change the label.
            if _identity_key(result) == _identity_key(track.candidate):
                self._adopt(track, result, track.candidate_count + 1, now)
            else:
                track.candidate, track.candidate_count = result, 1
                track.last_attempt_at = _NEVER
            return
        if current is None:
            self._adopt(track, result, 1, now)
        elif _identity_key(result) == _identity_key(current):
            self._adopt(track, result, track.confirmations + 1, now)
        elif current.status in IDENTIFIED:
            if result.status == "UNVERIFIED":
                return  # inconclusive: keep the label, do not refresh its age
            # A trusted name is contradicted. Show nothing rather than the wrong thing.
            track.identity = MatchResult("UNVERIFIED", "IDENTITY_CONFLICT", None, None, None)
            track.candidate, track.candidate_count = result, 1
            track.confirmations = 0
            track.verified_at = now
            track.last_attempt_at = _NEVER
        else:
            # UNKNOWN/UNVERIFIED -> anything: same trust as a first answer.
            self._adopt(track, result, 1, now)

    def invalidate_identities(self, reason: str = "GALLERY_CHANGED") -> None:
        """Gallery changed (revoke, new member, model change): every cached name is stale."""
        with self._lock:
            for track in self._tracks.values():
                self._reset_identity(track, reason)

    # ----------------------------------------------------------------- events

    def peek(self, track_id: str) -> Optional[TrackView]:
        """Snapshot one track after ArcFace so ingest can fire without waiting for the next frame."""
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:
                return None
            face = type("PeekFace", (), {
                "bbox": track.bbox,
                "quality": track.quality,
                "detection_score": 1.0,
            })()
            return self._view(track, face, self._clock())

    def mark_event(self, track_id: str) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None:
                track.last_event_at = self._clock()

    def mark_presence(self, track_id: str) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is not None:
                track.last_presence_at = self._clock()

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return float(intersection / union) if union > 0 else 0.0
