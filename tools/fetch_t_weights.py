"""Fetch and verify BEAR v2 T weights from this private repository."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BRANCH = "weights/t-coco-20261218"
FILES = {
    "bear-v2-t.pt": ("aa8fbd3fa9fb5767069c6881c531b65b8441ef88cb4dc077aefd33b10e4d5be5",
                     [f"checkpoint/part-{i:03d}" for i in range(24)]),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(remote, destination):
    pending = []
    for name, (checksum, parts) in FILES.items():
        out = destination / name
        if not out.exists():
            pending.append((out, checksum, parts))
        elif digest(out) != checksum:
            raise SystemExit(f"Refusing to replace a different checkpoint at {out}")
        else:
            print("Verified", out)
    if not pending:
        return
    destination.mkdir(parents=True, exist_ok=True)
    ref = "refs/bear-weights/t-coco-20261218"
    subprocess.run(["git", "fetch", "--no-tags", remote, f"refs/heads/{BRANCH}:{ref}"],
                   cwd=ROOT, check=True)
    revision = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    for out, checksum, parts in pending:
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("wb") as stream:
                for part in parts:
                    subprocess.run(["git", "cat-file", "blob", f"{revision}:{part}"],
                                   stdout=stream, cwd=ROOT, check=True)
            if digest(tmp) != checksum:
                raise SystemExit(f"Invalid SHA-256 for {out.name}")
            os.link(tmp, out)
            print("Verified", out)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--destination", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    fetch(args.remote, args.destination)
