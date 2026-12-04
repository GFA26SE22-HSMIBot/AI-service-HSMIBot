from app.person import PersonDetection
from app.person_event import PersonEventManager


def test_single_episode_survives_source_switch_and_movement():
    manager = PersonEventManager()
    first = PersonDetection(.7, (0, 0, 20, 40))
    moved = PersonDetection(.9, (100, 0, 120, 40))
    assert manager.observe(0, "RGB", [first]) is None
    event = manager.observe(1, "IR", [moved])
    assert event is not None and event.source == "IR"
    assert manager.observe(2, "RGB", [first]) is None
    assert manager.observe(3, "IR", [moved]) is None


def test_resolve_and_cooldown():
    manager = PersonEventManager(confirm_hits=1, resolve_seconds=3, cooldown_seconds=10)
    person = PersonDetection(.8, (0, 0, 20, 40))
    assert manager.observe(0, "RGB", [person]) is not None
    manager.observe(4, "RGB", [])
    assert manager.observe(5, "RGB", [person]) is None
    manager.observe(11, "RGB", [])
    assert manager.observe(12, "IR", [person]) is not None
