"""Restore a DVC-tracked file from the packaged remote (``dvc-storage/``) without DVC itself.

Used at image build time so a fresh clone builds without ``dvc pull``:

    python scripts/restore_dataset.py data/nvda.csv.dvc dvc-storage OUTPUT

Reads the md5 from the .dvc file, copies ``<storage>/files/md5/<2>/<30>`` to OUTPUT and checks the md5 of the
copy. Exits non-zero if the object is missing or the hash differs. Standard library only.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path


def dvc_md5(dvc_file: Path) -> str:
    for line in dvc_file.read_text().splitlines():
        line = line.strip().lstrip("- ").strip()
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no md5 in {dvc_file}")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore(dvc_file: Path, storage: Path, output: Path) -> str:
    md5 = dvc_md5(dvc_file)
    obj = storage / "files" / "md5" / md5[:2] / md5[2:]
    if not obj.exists():
        raise FileNotFoundError(f"{obj} not in the packaged DVC remote")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(obj, output)
    got = md5_of(output)
    if got != md5:
        output.unlink()
        raise ValueError(f"md5 mismatch: expected {md5}, got {got}")
    return md5


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        md5 = restore(Path(argv[0]), Path(argv[1]), Path(argv[2]))
    except (OSError, ValueError) as exc:
        print(f"restore failed: {exc}", file=sys.stderr)
        return 1
    print(f"restored {argv[2]} (md5 {md5})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
