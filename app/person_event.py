"""Scene-level person episode confirmation independent of camera source.

An episode stays open while any person remains in view. Changing source or
bbox coordinates cannot create a second event. A sustained empty interval
closes it; cooldown still bounds a subsequent event.
"""
from __future__ import annotations

from dataclasses import dataclass

from .person import PersonDetection


@dataclass(frozen=True)
class PersonEvent:
    observed_at: float
    source: str
    detection: PersonDetection


class PersonEventManager:
    def __init__(self, *, confirm_hits: int = 2, confirm_window: float = 4.0,
                 resolve_seconds: float = 8.0, cooldown_seconds: float = 60.0):
        if confirm_hits < 1 or min(confirm_window, resolve_seconds, cooldown_seconds) < 0:
            raise ValueError("invalid person episode settings")
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.resolve_seconds = resolve_seconds
        self.cooldown_seconds = cooldown_seconds
        self.reset()

    def reset(self) -> None:
        self._hits: list[float] = []
        self._last_seen: float | None = None
        self._last_alert = float("-inf")
        self._open = False

    def observe(self, now: float, source: str,
                detections: list[PersonDetection]) -> PersonEvent | None:
        if source not in {"RGB", "IR"}:
            raise ValueError("unknown source")
        if not detections:
            if self._last_seen is not None and now - self._last_seen >= self.resolve_seconds:
                self._open = False
                self._hits.clear()
            return None
        if self._last_seen is not None and now - self._last_seen >= self.resolve_seconds:
            self._open = False
            self._hits.clear()
        self._last_seen = now
        self._hits = [t for t in self._hits if now - t <= self.confirm_window]
        self._hits.append(now)
        if self._open or len(self._hits) < self.confirm_hits:
            return None
        self._open = True
        if now - self._last_alert < self.cooldown_seconds:
            return None
        self._last_alert = now
        best = max(detections, key=lambda item: item.confidence)
        return PersonEvent(now, source, best)
