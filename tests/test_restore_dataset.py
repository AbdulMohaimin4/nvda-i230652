"""The image build restores the dataset from the packaged DVC remote without DVC."""
from pathlib import Path

import pytest

from scripts.restore_dataset import md5_of, restore

ROOT = Path(__file__).resolve().parents[1]


def test_restores_the_tracked_version_byte_for_byte(tmp_path):
    out = tmp_path / "nvda.csv"
    md5 = restore(ROOT / "data" / "nvda.csv.dvc", ROOT / "dvc-storage", out)
    assert md5_of(out) == md5 == "42b763422347afac23e5491c4f9b03a7"


def test_corrupted_object_is_refused(tmp_path):
    md5 = "42b763422347afac23e5491c4f9b03a7"
    obj = tmp_path / "store" / "files" / "md5" / md5[:2] / md5[2:]
    obj.parent.mkdir(parents=True)
    obj.write_text("tampered\n")
    dvc = tmp_path / "nvda.csv.dvc"
    dvc.write_text(f"outs:\n- md5: {md5}\n  path: nvda.csv\n")
    with pytest.raises(ValueError, match="md5 mismatch"):
        restore(dvc, tmp_path / "store", tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()
