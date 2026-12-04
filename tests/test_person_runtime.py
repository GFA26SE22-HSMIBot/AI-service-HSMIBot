from types import SimpleNamespace
import time

import pytest

from app.person_runtime import PersonRuntime


class Worker:
    def __init__(self):
        self.configs = []

    def configure(self, config):
        self.configs.append(config)


def runtime():
    r = object.__new__(PersonRuntime)
    r.settings = SimpleNamespace(live_robot_id=9)
    r.worker = Worker()
    r._version = -1
    r._last_sync = 0
    r._sync_error = 'OFFLINE'
    return r


def test_valid_config_applied_once_and_refreshed_without_restart():
    r = runtime()
    payload = {'robotId': 9, 'version': 3, 'enabled': True, 'sourceMode': 'AUTO', 'samplingFps': 1}
    r.apply(payload)
    first_sync = r._last_sync
    r.apply(payload)
    assert len(r.worker.configs) == 1
    assert r.worker.configs[0].enabled
    assert r._last_sync >= first_sync and r._last_sync <= time.monotonic()
    assert r._sync_error is None


def test_robot_scope_stale_version_and_bad_enabled_fail_closed():
    r = runtime()
    r.apply({'robotId': 9, 'version': 4, 'enabled': False})
    with pytest.raises(ValueError):
        r.apply({'robotId': 10, 'version': 5, 'enabled': True})
    with pytest.raises(ValueError):
        r.apply({'robotId': 9, 'version': 3, 'enabled': True})
    with pytest.raises(ValueError):
        r.apply({'robotId': 9, 'version': 5, 'enabled': 'true'})
    assert len(r.worker.configs) == 1
