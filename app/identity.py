"""Identity value types shared by gallery matching, the tracker and the live workers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

# Statuses that name a person from the gallery. UNKNOWN and UNVERIFIED never do.
IDENTIFIED = frozenset({"KNOWN", "VISITOR"})


@dataclass(frozen=True)
class GalleryEntry:
    subject_kind: str
    subject_id: int
    display_name: str
    vector: np.ndarray
    valid_until: Optional[datetime] = None


@dataclass(frozen=True)
class MatchResult:
    status: str
    reason: str
    entry: Optional[GalleryEntry]
    similarity: Optional[float]
    margin: Optional[float]
