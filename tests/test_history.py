"""Snapshot merge rules: corrections, repairs, malformed rows, persistence, archive."""
from conftest import bar
from nvda.data.history import HistoryStore, archive_snapshot
from nvda.data.validate import validate_snapshot


def store(tmp_path):
    return HistoryStore(tmp_path / "state.db")


def test_overlapping_windows_do_not_duplicate(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows[:2]), "evt-1")
    s.apply_snapshot(validate_snapshot(spec_rows), "evt-2")
    assert [b.date for b in s.bars()] == ["2025-03-06", "2025-03-07", "2025-03-10"]


def test_valid_correction_replaces_stored_bar(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows), "evt-1")
    fixed = dict(spec_rows[1], close=124.5)
    change = s.apply_snapshot(validate_snapshot([spec_rows[0], fixed, spec_rows[2]]), "evt-2")
    assert change["corrected"] == ["2025-03-07"]
    assert s.get("2025-03-07").close == 124.5


def test_malformed_row_never_overwrites_valid_history(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows), "evt-1")
    broken = dict(spec_rows[2], close=None)
    change = s.apply_snapshot(validate_snapshot([spec_rows[0], spec_rows[1], broken]), "evt-2")
    assert change["kept_previous_valid"] == ["2025-03-10"]
    assert s.get("2025-03-10").close == 121.0


def test_malformed_new_row_not_stored_then_repaired(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows[:2] + [dict(spec_rows[2], volume=-3)]), "evt-1")
    assert s.get("2025-03-10") is None
    s.apply_snapshot(validate_snapshot(spec_rows), "evt-2")
    assert s.get("2025-03-10").volume == 250_000_000


def test_older_history_kept_outside_window(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows), "seed")
    s.apply_snapshot(validate_snapshot([bar("2025-03-11", 121, 122, 120, 121.5)]), "evt-3")
    assert s.count() == 4
    assert [b.date for b in s.bars(until="2025-03-07")] == ["2025-03-06", "2025-03-07"]


def test_survives_restart(tmp_path, spec_rows):
    s = store(tmp_path)
    s.apply_snapshot(validate_snapshot(spec_rows), "evt-1")
    s.close()
    assert store(tmp_path).count() == 3


def test_archive_is_immutable(tmp_path):
    p1 = archive_snapshot(tmp_path, "demo-01", "evt-7", b'{"a":1}')
    assert archive_snapshot(tmp_path, "demo-01", "evt-7", b'{"a":1}') == p1
    p2 = archive_snapshot(tmp_path, "demo-01", "evt-7", b'{"a":2}')
    assert p2 != p1 and p1.read_bytes() == b'{"a":1}'
