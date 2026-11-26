"""Lightweight process CPU/RAM samples for live debug (no external deps)."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceSample:
    rss_mb: float
    cpu_percent: float
    num_threads: int


class ResourceMonitor:
    """Approximate process CPU% between samples using /proc/self/stat."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev_cpu: float | None = None
        self._prev_wall: float | None = None
        self._clk_tck = os.sysconf(os.sysconf_names.get("SC_CLK_TCK", "SC_CLK_TCK")) if hasattr(os, "sysconf") else 100

    def sample(self) -> ResourceSample:
        rss_mb = 0.0
        num_threads = 0
        cpu_percent = 0.0
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss_mb = float(line.split()[1]) / 1024.0
                    elif line.startswith("Threads:"):
                        num_threads = int(line.split()[1])
        except OSError:
            pass
        try:
            with open("/proc/self/stat", encoding="utf-8") as fh:
                parts = fh.read().split()
            # utime + stime (fields 14,15 in 1-indexed man proc; 13,14 zero-indexed after comm)
            utime = float(parts[13])
            stime = float(parts[14])
            total = (utime + stime) / float(self._clk_tck or 100)
            now = time.monotonic()
            with self._lock:
                if self._prev_cpu is not None and self._prev_wall is not None:
                    dt = max(1e-3, now - self._prev_wall)
                    cpu_percent = max(0.0, (total - self._prev_cpu) / dt * 100.0)
                self._prev_cpu = total
                self._prev_wall = now
        except (OSError, IndexError, ValueError):
            pass
        return ResourceSample(rss_mb=round(rss_mb, 1), cpu_percent=round(cpu_percent, 1), num_threads=num_threads)
