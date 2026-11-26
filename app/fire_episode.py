"""Sliding-window confirm + spatial episode lifecycle for live fire/smoke.

FIRE can confirm on the first valid frame (fire_confirm_hits=1).
SMOKE keeps multi-frame confirm to limit false positives.
EpisodeTracker still owns episode id, cooldown/re-ingest interval, and RESOLVED
(= camera observation ended — not “fire extinguished”).
"""
from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Optional

from .fire import FireDetection

Lifecycle = str  # NORMAL | SUSPECTED | CONFIRMED | RESOLVED


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


@dataclass
class HitSample:
    ts: float
    frame_id: str
    jpeg: bytes
    detection: FireDetection
    captured_at: str


@dataclass
class FireEpisode:
    episode_id: str
    label: str
    lifecycle: Lifecycle = "SUSPECTED"
    samples: Deque[HitSample] = field(default_factory=deque)
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    best_conf: float = 0.0
    last_hit_at: float = 0.0
    confirmed_at: float = 0.0
    last_ingest_at: float = 0.0
    alerted: bool = False

    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class EpisodeTracker:
    """Manage NORMAL→SUSPECTED→CONFIRMED→RESOLVED with per-label K/N windows."""

    def __init__(
        self,
        *,
        confirm_hits: int = 3,
        fire_confirm_hits: int | None = None,
        smoke_confirm_hits: int | None = None,
        window_frames: int = 5,
        window_sec: float = 5.0,
        cluster_iou: float = 0.3,
        resolve_sec: float = 8.0,
        evidence_interval_sec: float = 60.0,
        sensor_confirm_hits: int = 2,
    ) -> None:
        fallback = max(1, int(confirm_hits))
        self.fire_confirm_hits = max(1, int(fire_confirm_hits if fire_confirm_hits is not None else 1))
        self.smoke_confirm_hits = max(
            1, int(smoke_confirm_hits if smoke_confirm_hits is not None else fallback)
        )
        self.confirm_hits = fallback  # legacy alias (smoke fallback)
        self.window_frames = max(
            max(self.fire_confirm_hits, self.smoke_confirm_hits), int(window_frames)
        )
        self.window_sec = max(0.5, float(window_sec))
        self.cluster_iou = max(0.05, float(cluster_iou))
        self.resolve_sec = max(1.0, float(resolve_sec))
        self.evidence_interval_sec = max(1.0, float(evidence_interval_sec))
        self.sensor_confirm_hits = max(1, int(sensor_confirm_hits))
        self._episodes: list[FireEpisode] = []
        self.lifecycle: Lifecycle = "NORMAL"
        self.active_episode_id: Optional[str] = None

    def _need_for(self, label: str, sensor_hint: bool) -> int:
        lab = (label or "").strip().lower()
        if lab == "fire":
            # First valid FIRE frame alerts; sensor hint does not raise the bar.
            return self.fire_confirm_hits
        # Smoke keeps multi-frame confirm; soft sensor can lower the need.
        base = self.smoke_confirm_hits
        if sensor_hint:
            return min(base, self.sensor_confirm_hits)
        return base

    def update(
        self,
        hits: Iterable[FireDetection],
        *,
        frame_id: str,
        jpeg: bytes,
        captured_at: str,
        now: Optional[float] = None,
        sensor_hint: bool = False,
    ) -> tuple[Lifecycle, Optional[FireEpisode], Optional[HitSample], str]:
        """Return (lifecycle, episode, hit_sample_for_ingest, drop_reason).

        ``hit_sample_for_ingest`` is set only when a new CONFIRMED ingest should fire.
        """
        ts = time.monotonic() if now is None else now
        hit_list = list(hits)
        self._expire(ts)

        if not hit_list:
            self._refresh_lifecycle(ts)
            return self.lifecycle, self._active(), None, "no_detection"

        ingest_episode: Optional[FireEpisode] = None
        ingest_sample: Optional[HitSample] = None
        drop = "confirm_pending"

        for det in hit_list:
            need = self._need_for(det.label, sensor_hint)
            ep = self._match(det)
            sample = HitSample(ts=ts, frame_id=frame_id, jpeg=jpeg, detection=det, captured_at=captured_at)
            if ep is None:
                ep = FireEpisode(
                    episode_id=f"ep-{uuid.uuid4().hex[:12]}",
                    label=det.label.lower(),
                    bbox=det.bbox,
                    best_conf=det.confidence,
                    last_hit_at=ts,
                )
                ep.samples.append(sample)
                self._episodes.append(ep)
            else:
                ep.samples.append(sample)
                ep.last_hit_at = ts
                ep.best_conf = max(ep.best_conf, det.confidence)
                ep.bbox = self._merge_bbox(ep.bbox, det.bbox)
            self._prune_samples(ep, ts)

            if ep.lifecycle == "RESOLVED":
                ep.lifecycle = "SUSPECTED"
                ep.alerted = False

            distinct_frames = {s.frame_id for s in ep.samples}
            if len(distinct_frames) >= need and ep.lifecycle != "CONFIRMED":
                ep.lifecycle = "CONFIRMED"
                ep.confirmed_at = ts

            if ep.lifecycle == "CONFIRMED":
                if not ep.alerted or (ts - ep.last_ingest_at) >= self.evidence_interval_sec:
                    if ingest_episode is None or det.confidence >= (
                        ingest_sample.detection.confidence if ingest_sample else 0
                    ):
                        ingest_episode = ep
                        ingest_sample = sample
                        drop = "none"
                else:
                    drop = f"episode_cooldown={self.evidence_interval_sec:.0f}s"
            elif ep.lifecycle == "SUSPECTED":
                drop = f"confirm_window={len(distinct_frames)}/{need}"

        if ingest_episode is not None and ingest_sample is not None:
            ingest_episode.alerted = True
            ingest_episode.last_ingest_at = ts

        self._refresh_lifecycle(ts)
        return self.lifecycle, ingest_episode or self._active(), ingest_sample, drop

    def mark_resolved_if_quiet(self, now: Optional[float] = None) -> list[FireEpisode]:
        """RESOLVED = observation ended (camera quiet), not fire extinguished."""
        ts = time.monotonic() if now is None else now
        resolved: list[FireEpisode] = []
        for ep in self._episodes:
            if ep.lifecycle in ("SUSPECTED", "CONFIRMED") and ts - ep.last_hit_at >= self.resolve_sec:
                ep.lifecycle = "RESOLVED"
                resolved.append(ep)
        self._refresh_lifecycle(ts)
        return resolved

    def _expire(self, ts: float) -> None:
        keep: list[FireEpisode] = []
        for ep in self._episodes:
            if ep.lifecycle == "RESOLVED" and ts - ep.last_hit_at > self.resolve_sec * 3:
                continue
            keep.append(ep)
        self._episodes = keep

    def _prune_samples(self, ep: FireEpisode, ts: float) -> None:
        while ep.samples and (ts - ep.samples[0].ts > self.window_sec or len(ep.samples) > self.window_frames * 2):
            ep.samples.popleft()
        seen: set[str] = set()
        kept: Deque[HitSample] = deque()
        for sample in reversed(ep.samples):
            if sample.frame_id in seen:
                continue
            seen.add(sample.frame_id)
            kept.appendleft(sample)
            if len(seen) >= self.window_frames:
                break
        ep.samples = kept

    def _match(self, det: FireDetection) -> Optional[FireEpisode]:
        """Spatial match within the same label only (fire/smoke stay separate episodes)."""
        label = det.label.lower()
        best: Optional[FireEpisode] = None
        best_iou = 0.0
        for ep in self._episodes:
            if ep.lifecycle == "RESOLVED":
                continue
            if ep.label != label:
                continue
            score = _iou(ep.bbox, det.bbox)
            if score >= self.cluster_iou and score > best_iou:
                best = ep
                best_iou = score
        return best

    @staticmethod
    def _merge_bbox(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

    def _active(self) -> Optional[FireEpisode]:
        for ep in reversed(self._episodes):
            if ep.lifecycle in ("SUSPECTED", "CONFIRMED"):
                return ep
        return None

    def _refresh_lifecycle(self, ts: float) -> None:
        for ep in self._episodes:
            if ep.lifecycle in ("SUSPECTED", "CONFIRMED") and ts - ep.last_hit_at >= self.resolve_sec:
                ep.lifecycle = "RESOLVED"
        active = self._active()
        if active is None:
            self.lifecycle = "NORMAL"
            self.active_episode_id = None
        else:
            self.lifecycle = active.lifecycle
            self.active_episode_id = active.episode_id
