"""Source selection for an optional person worker.

The selector only observes frames. It never changes camera configuration and
keeps the current source through short lighting changes or IR interruptions.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Brightness:
    mean: float
    median: float
    dark_ratio: float


def brightness(frame: np.ndarray) -> Brightness:
    if frame is None or frame.size == 0:
        raise ValueError("empty RGB frame")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return Brightness(float(np.mean(gray)), float(np.median(gray)), float(np.mean(gray < 40)))


@dataclass(frozen=True)
class SourceDecision:
    source: str
    degraded: bool
    reason: str | None = None


class ImageSourceSelector:
    """Hysteretic AUTO selection with explicit frame freshness.

    Call ``choose`` with monotonic time and the latest RGB frame. An absent or
    stale IR frame never replaces a usable RGB frame. The worker decides when
    to request IR; selection itself has no stream side effects.
    """

    def __init__(self, *, dark_seconds: float = 3.0, bright_seconds: float = 5.0,
                 min_switch_seconds: float = 5.0, max_age_seconds: float = 2.0):
        self.dark_seconds = dark_seconds
        self.bright_seconds = bright_seconds
        self.min_switch_seconds = min_switch_seconds
        self.max_age_seconds = max_age_seconds
        self.source = "RGB"
        self._candidate_since: float | None = None
        self._last_switch = float("-inf")

    def choose(self, frame: np.ndarray, now: float, *, rgb_at: float,
               ir_at: float | None = None, mode: str = "AUTO") -> SourceDecision:
        if mode not in {"AUTO", "RGB", "IR"}:
            raise ValueError("invalid source mode")
        rgb_ok = 0 <= now - rgb_at <= self.max_age_seconds
        ir_ok = ir_at is not None and 0 <= now - ir_at <= self.max_age_seconds
        if mode == "RGB":
            return SourceDecision("RGB", not rgb_ok, None if rgb_ok else "RGB_STALE")
        if mode == "IR":
            return SourceDecision("IR" if ir_ok else "RGB", not ir_ok,
                                  None if ir_ok else "IR_UNAVAILABLE")
        if not rgb_ok:
            return SourceDecision("IR" if ir_ok else "RGB", True, "RGB_STALE")

        levels = brightness(frame)
        dark = sum((levels.mean < 40, levels.median < 30, levels.dark_ratio > 0.70)) >= 2
        bright = levels.mean > 60 and levels.median > 45 and levels.dark_ratio < 0.40
        desired = "IR" if dark else "RGB" if bright else self.source
        if desired == self.source:
            self._candidate_since = None
        else:
            if self._candidate_since is None:
                self._candidate_since = now
            duration = self.dark_seconds if desired == "IR" else self.bright_seconds
            if now - self._candidate_since >= duration and now - self._last_switch >= self.min_switch_seconds:
                if desired == "IR" and not ir_ok:
                    return SourceDecision("RGB", True, "IR_UNAVAILABLE")
                self.source = desired
                self._last_switch = now
                self._candidate_since = None
        if self.source == "IR" and not ir_ok:
            self.source = "RGB"
            self._candidate_since = None
            self._last_switch = now
            return SourceDecision("RGB", True, "IR_LOST")
        return SourceDecision(self.source, dark and self.source == "RGB" and not ir_ok,
                              "IR_UNAVAILABLE" if dark and self.source == "RGB" and not ir_ok else None)
