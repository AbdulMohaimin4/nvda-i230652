"""data_sha256 must match the contract's reference serialisation exactly."""
import hashlib
import json

from conftest import bar
from nvda.data.canonical import data_sha256, file_sha256


def reference(bars):
    ordered = sorted(bars, key=lambda b: b["date"])
    return hashlib.sha256(json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def test_matches_contract_reference(spec_rows):
    h = data_sha256(list(reversed(spec_rows)))
    assert h == reference(spec_rows)
    assert len(h) == 64 and h == h.lower()


def test_key_order_does_not_matter(spec_rows):
    shuffled = [dict(reversed(list(r.items()))) for r in spec_rows]
    assert data_sha256(shuffled) == data_sha256(spec_rows)


def test_stable_for_duplicate_dates():
    a, b = bar("2025-03-06", c=123.0), bar("2025-03-06", c=122.0)
    assert data_sha256([a, b]) != data_sha256([b, a])   # stable sort keeps received order


def test_nan_cannot_be_serialised():
    assert data_sha256([bar("2025-03-06", c=float("nan"))]) is None


def test_hash_of_received_malformed_rows_still_computed():
    assert data_sha256([{"date": None, "close": None}]) is not None


def test_file_sha256(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"abc")
    assert file_sha256(p) == hashlib.sha256(b"abc").hexdigest()
