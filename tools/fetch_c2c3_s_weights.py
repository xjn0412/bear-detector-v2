"""Fetch the selected BEAR v2 S EMA weights from this private GitHub repository."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REF = "refs/heads/weights/s-c2c3-20261210"
CHECKSUM = "5918d475faa6200d783875f7daabf77ed767b4bebcc510095ced3ead48beceec"
SIZE = 202352699
FILENAME = "bear-v2-s-c2c3-coco-ema.pt"


def verified(path):
    if path.stat().st_size != SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == CHECKSUM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "weights" / FILENAME)
    parser.add_argument("--remote", default="origin", help="Git remote for xjn0412/bear-detector-v2")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        if not verified(out):
            raise SystemExit(f"Different file already exists at {out}")
        print(out)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    # A dedicated local ref avoids racing another fetch that changes FETCH_HEAD.
    local_ref = "refs/bear-weights/s-c2c3-20261210"
    subprocess.run(["git", "fetch", "--no-tags", args.remote, REF + ":" + local_ref], cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", local_ref], cwd=ROOT, text=True).strip()
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            for index in range(65):
                blob = f"{commit}:checkpoint/part-{index:03d}"
                subprocess.run(["git", "cat-file", "blob", blob], cwd=ROOT, stdout=stream, check=True)
        if not verified(temporary):
            raise SystemExit("Checkpoint size or SHA-256 mismatch")
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    print(out)


if __name__ == "__main__":
    main()
