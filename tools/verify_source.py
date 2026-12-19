"""Check the BEAR engine snapshot, optionally against a local DEIMv2 archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def snapshot(root, license_name):
    paths = {"LICENSE": root / license_name, "train.py": root / "train.py",
             "requirements.txt": root / "requirements.txt"}
    for item in (root / "engine").rglob("*"):
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
            paths[item.relative_to(root).as_posix()] = item
    return {key: sha256(path.read_bytes()).hexdigest() for key, path in sorted(paths.items())}


def verify(upstream=None):
    record = json.loads((ROOT / "licenses" / "source.json").read_text(encoding="utf-8"))
    current = snapshot(ROOT / "source", "LICENSE.md")
    baseline = record["upstream_sha256"]
    changes = record["bear_sha256"]
    if not changes.keys() <= baseline.keys():
        raise ValueError("Unexpected source paths in BEAR patch list")
    checks = [("BEAR", current, {**baseline, **changes})]
    if upstream is not None:
        checks.append(("DEIMv2", snapshot(upstream, "LICENSE"), baseline))
    for name, actual, expected in checks:
        diff = [k for k in sorted(actual.keys() | expected.keys()) if actual.get(k) != expected.get(k)]
        if diff:
            raise ValueError(f"{name} source mismatch for {', '.join(diff)}")
    return len(current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Root of the pinned upstream checkout")
    args = parser.parse_args()
    print(f"Verified {verify(args.upstream)} source files")
