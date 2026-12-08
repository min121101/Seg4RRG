"""Import the three offline feature assets and verify the intended variants."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


DIGESTS = {
    "symptom_f.h5": "91a82d33f5120ca160915ce7b113e4ea7eec68df98df2f4e0480fbd6c65ead8c",
    "symptom_pro.h5": "191b90d57afdee52b09ba633532e6a1f4c805e33db2d0f1462e81a0940b14d2e",
    "iu_symptom_pro.h5": "3289121ce2411ccd3eb03a73417aa58d31afd07f5113159fff7049969a7cdbe5",
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kiut-dir", type=Path, required=True)
    parser.add_argument("--iu-file", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parents[1] / "data/kiut")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, expected in DIGESTS.items():
        source = args.iu_file if name == "iu_symptom_pro.h5" else args.kiut_dir / name
        target = args.destination / name
        if target.exists() and digest(target) == expected:
            continue
        if digest(source) != expected:
            raise ValueError(f"Unexpected feature asset: {source}")
        with tempfile.NamedTemporaryFile(dir=args.destination, delete=False) as stream:
            temp = Path(stream.name)
        try:
            shutil.copyfile(source, temp)
            if digest(temp) != expected:
                raise IOError(f"Copy checksum mismatch: {source}")
            os.replace(temp, target)
        finally:
            if temp.exists():
                temp.unlink()


if __name__ == "__main__":
    main()
