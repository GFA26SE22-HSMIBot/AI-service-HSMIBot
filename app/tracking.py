"""Small in-process face tracker used by the live worker.

Track IDs describe motion in one camera session and are never treated as a
person identity. Identity is voted independently from gallery matches.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np


@dataclass
class Track:
    track_id: str
    bbox: np.ndarray
    first_seen: float
    last_seen: float
    hits: int = 1
    votes: list[Any] = field(default_factory=list)
    last_event_at: float = 0.0
    last_presence_at: float = 0.0
    best_quality: float = -1.0
    best_evidence: bytes | None = None


@dataclass(frozen=True)
class TrackedFace:
    track: Track
    face: Any
    result: Any


class FaceTracker:
    def __init__(self, iou_threshold: float = 0.25, ttl_sec: float = 2.0, vote_window: int = 5) -> None:
        self._iou_threshold = iou_threshold
        self._ttl_sec = ttl_sec
        self._vote_window = vote_window
        self._tracks: dict[str, Track] = {}
        self._next_id = 1

    def update(self, detections: list[tuple[Any, Any]], evidence: bytes | None) -> list[TrackedFace]:
        now = time.monotonic()
        self._expire(now)
        unmatched = set(self._tracks)
        output: list[TrackedFace] = []
        for face, result in sorted(detections, key=lambda item: float(item[0].bbox[0])):
            bbox = np.asarray(face.bbox, dtype=np.float32)
            candidates = [(self._iou(bbox, self._tracks[key].bbox), key) for key in unmatched]
            score, key = max(candidates, default=(0.0, ""))
            if score < self._iou_threshold:
                key = f"t{self._next_id}"
                self._next_id += 1
                track = Track(key, bbox, now, now)
                self._tracks[key] = track
            else:
                unmatched.remove(key)
                track = self._tracks[key]
                track.bbox = bbox
                track.last_seen = now
                track.hits += 1
            track.votes.append(result)
            if len(track.votes) > self._vote_window:
                del track.votes[:-self._vote_window]
            quality = float(face.quality)
            if evidence is not None and quality > track.best_quality:
                track.best_quality = quality
                track.best_evidence = evidence
            output.append(TrackedFace(track, face, self._stable_result(track)))
        return output

    def stable_for(self, track: Track) -> float:
        return max(0.0, track.last_seen - track.first_seen)

    def _stable_result(self, track: Track):
        # A known identity needs a majority in the current window. UNKNOWN and
        # UNVERIFIED are also smoothed so one poor frame never changes a label.
        groups: dict[tuple[str, str], list[Any]] = {}
        for result in track.votes:
            identity = ""
            if result.entry is not None:
                identity = f"{result.entry.subject_kind}:{result.entry.subject_id}"
            groups.setdefault((result.status, identity), []).append(result)
        winner = max(groups.values(), key=len)
        return max(winner, key=lambda r: r.similarity if r.similarity is not None else -1.0)

    def _expire(self, now: float) -> None:
        self._tracks = {
            key: track for key, track in self._tracks.items()
            if now - track.last_seen <= self._ttl_sec
        }

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return float(intersection / union) if union > 0 else 0.0
