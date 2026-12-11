"""Persistent HTTP delivery for live alerts. Fire has a dedicated sender."""
import base64
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time

import requests

log = logging.getLogger(__name__)


class EventDispatcher:
    def __init__(self, path: str, gateway_key: str):
        database = Path(path)
        database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        database.touch(mode=0o600, exist_ok=True)
        self._path = database
        self._headers = {"X-Robot-Gateway-Key": gateway_key}
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._workers = []
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY, priority INTEGER NOT NULL, url TEXT NOT NULL,
                    files TEXT NOT NULL, expected TEXT, dependency TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0, due REAL NOT NULL,
                    rejected INTEGER NOT NULL DEFAULT 0
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS events_due ON events(rejected, priority, due)")

    def _connect(self):
        return sqlite3.connect(self._path, timeout=5)

    def start(self):
        for name, priorities in (("fire", (1, 1)), ("other", (2, 3)), ("evidence", (4, 4))):
            worker = threading.Thread(target=self._send, args=priorities, name=f"dispatch-{name}", daemon=True)
            worker.start()
            self._workers.append(worker)

    def stop(self):
        self._stop.set()
        self._wake.set()
        for worker in self._workers:
            worker.join(timeout=2)

    def enqueue(self, event_id, priority, url, files, *, expected=None, dependency=None):
        # Publish work only after its request and evidence can survive a worker restart.
        payload = {
            field: [part[0], base64.b64encode(part[1]).decode(), part[2]] if len(part) == 3 else list(part)
            for field, part in files.items()
        }
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                INSERT OR IGNORE INTO events (id, priority, url, files, expected, dependency, due)
                SELECT ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (SELECT 1 FROM events WHERE id = ? AND rejected = 1)
            """, (event_id, priority, url, json.dumps(payload), expected, dependency, time.time(), dependency))
        self._wake.set()

    def _next(self, first, last):
        with closing(self._connect()) as connection:
            return connection.execute("""
                SELECT id, url, files, expected, attempts
                FROM events e WHERE rejected = 0 AND priority BETWEEN ? AND ? AND due <= ?
                  AND NOT EXISTS (SELECT 1 FROM events parent WHERE parent.id = e.dependency)
                ORDER BY priority, due, rowid LIMIT 1
            """, (first, last, time.time())).fetchone()

    def _send(self, first, last):
        while not self._stop.is_set():
            try:
                row = self._next(first, last)
                if row is None:
                    self._wake.wait(.2)
                    self._wake.clear()
                    continue
                self._deliver(row)
            except (sqlite3.Error, ValueError):
                log.exception("Live event queue processing failed")
                self._stop.wait(1)

    def _deliver(self, row):
        event_id, url, encoded, expected, attempts = row
        files = {
            field: (part[0], base64.b64decode(part[1]), part[2]) if len(part) == 3 else tuple(part)
            for field, part in json.loads(encoded).items()
        }
        outcome = "retry"
        started = time.monotonic()
        try:
            response = requests.post(url, headers=self._headers, files=files, timeout=(3, 20), allow_redirects=False)
            if 200 <= response.status_code < 300:
                if expected is None or self._acknowledged(response, expected):
                    outcome = "delivered"
            elif 400 <= response.status_code < 500 and not self._retryable(response):
                outcome = "rejected"
            log.info("live_dispatch event=%s status=%d outcome=%s attempt=%d http_ms=%.0f",
                     event_id, response.status_code, outcome, attempts + 1, (time.monotonic() - started) * 1000)
        except requests.RequestException as error:
            log.warning("live_dispatch event=%s attempt=%d error=%s", event_id, attempts + 1, type(error).__name__)
        with closing(self._connect()) as connection, connection:
            if outcome == "delivered":
                connection.execute("DELETE FROM events WHERE id = ?", (event_id,))
            elif outcome == "rejected":
                connection.execute("UPDATE events SET rejected = 1, files = '{}' WHERE id = ?", (event_id,))
                connection.execute("DELETE FROM events WHERE dependency = ?", (event_id,))
            else:
                delay = min(60, 2 ** min(attempts, 6))
                connection.execute("UPDATE events SET attempts = ?, due = ? WHERE id = ?",
                                   (attempts + 1, time.time() + delay, event_id))

    @staticmethod
    def _retryable(response):
        if response.status_code in (401, 403, 408, 425, 429):
            return True
        if response.status_code == 409:
            try:
                return response.json().get("code") in ("MEDIA_OPERATION_PENDING", "MEDIA_ATTEMPT_STALE")
            except (ValueError, AttributeError):
                return True
        return False

    @staticmethod
    def _acknowledged(response, expected):
        try:
            data = response.json()["data"]
            if expected == "eventId":
                return isinstance(data.get(expected), int) and data[expected] > 0
            return data.get(expected) == "AVAILABLE"
        except (KeyError, TypeError, AttributeError, ValueError):
            return False
