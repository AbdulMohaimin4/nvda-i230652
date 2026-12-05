from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "nvda.csv"


def bar(date, o=120.0, h=124.0, lo=119.0, c=123.0, v=210_000_000):
    return {"date": date, "open": o, "high": h, "low": lo, "close": c, "volume": v}


@pytest.fixture
def spec_rows():
    """The illustrative rows from the spec (section 4)."""
    return [
        bar("2025-03-06", 120.0, 124.0, 119.0, 123.0, 210_000_000),
        bar("2025-03-07", 123.0, 126.0, 122.0, 125.0, 230_000_000),
        bar("2025-03-10", 125.0, 126.0, 120.0, 121.0, 250_000_000),
    ]


@pytest.fixture
def dataset_path():
    if not DATASET.exists():
        pytest.skip("data/nvda.csv not present (run `uv run dvc pull`)")
    return DATASET
