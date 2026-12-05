"""Data-quality rules from spec section 4 and contract v1."""
import math

import pytest

from conftest import bar
from nvda.data.validate import read_csv_rows, validate_bar, validate_snapshot


def test_valid_spec_rows(spec_rows):
    report = validate_snapshot(spec_rows)
    assert report.n_invalid == 0
    assert list(report.valid) == ["2025-03-06", "2025-03-07", "2025-03-10"]


@pytest.mark.parametrize("field,value,reason", [
    ("close", None, "close_missing_or_non_numeric"),
    ("close", float("nan"), "close_not_finite"),
    ("open", math.inf, "open_not_finite"),
    ("close", "abc", "close_non_numeric"),
    ("volume", -5, "volume_negative"),
    ("volume", 10.5, "volume_fractional"),
    ("volume", True, "volume_missing_or_non_numeric"),
    ("date", "2025-02-30", "date_invalid_calendar"),
    ("date", "06/03/2025", "date_invalid_format"),
    ("date", None, "date_invalid_format"),
])
def test_malformed_fields_rejected(field, value, reason):
    raw = bar("2025-03-06")
    raw[field] = value
    result, reasons = validate_bar(raw)
    assert result is None
    assert reason in reasons


@pytest.mark.parametrize("kw,reason", [
    ({"o": 130.0}, "open_outside_low_high"),
    ({"c": 118.0}, "close_outside_low_high"),
    ({"lo": 125.0, "h": 124.0}, "low_above_high"),
    ({"o": 0.0, "lo": 0.0}, "price_not_positive"),
    ({"o": -1.0, "lo": -2.0, "c": -1.0, "h": -0.5}, "price_not_positive"),
])
def test_invalid_ohlc_relationships(kw, reason):
    _, reasons = validate_bar(bar("2025-03-06", **kw))
    assert reason in reasons


def test_zero_volume_allowed_and_integer_valued_float_accepted():
    assert validate_bar(bar("2025-03-06", v=0))[0] is not None
    assert validate_bar(bar("2025-03-06", v=210000000.0))[0].volume == 210000000


def test_missing_column_rejected():
    raw = bar("2025-03-06")
    del raw["high"]
    assert validate_bar(raw) == (None, ["missing_high"])


def test_identical_duplicate_collapses(spec_rows):
    report = validate_snapshot(spec_rows + [dict(spec_rows[1])])
    assert report.duplicate_dates == ["2025-03-07"]
    assert len(report.valid) == 3 and report.n_invalid == 0


def test_conflicting_duplicate_rejects_date(spec_rows):
    clash = dict(spec_rows[1], close=124.0)
    report = validate_snapshot(spec_rows + [clash])
    assert "2025-03-07" not in report.valid
    assert any(r["reasons"] == ["duplicate_date_conflicting"] for r in report.invalid)


def test_malformed_copy_of_valid_date_makes_date_ambiguous(spec_rows):
    bad = dict(spec_rows[2], volume=-1)
    report = validate_snapshot(spec_rows + [bad])
    assert "2025-03-10" not in report.valid


def test_out_of_order_flagged_and_sorted(spec_rows):
    report = validate_snapshot(list(reversed(spec_rows)))
    assert report.out_of_order
    assert list(report.valid) == sorted(report.valid)


def test_non_list_snapshot():
    assert validate_snapshot({"bad": 1}).invalid[0]["reasons"] == ["bars_not_list"]


def test_development_csv_is_clean(dataset_path):
    rows = read_csv_rows(dataset_path)
    report = validate_snapshot(rows)
    # Holds for every DVC version (v1: 1007 rows to 2017-02-07, v2: 1259 rows to 2018-02-07).
    assert report.total_rows >= 1000
    assert report.n_invalid == 0 and not report.duplicate_dates and not report.out_of_order
    assert list(report.valid)[0] == "2013-02-08"


def test_csv_with_extra_column_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,high,low,close,volume,Name\n2025-03-06,1,1,1,1,1,NVDA\n")
    with pytest.raises(ValueError):
        read_csv_rows(p)
