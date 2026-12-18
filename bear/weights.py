"""Resolve official aliases and local fine-tuning checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent / "_project"
if not (ROOT / "tools").is_dir():
    ROOT = ROOT.parent.parent

MODELS = {
    "t": ("V2-T-ViT.yml", "weights/t-coco-20261218", 24,
          "aa8fbd3fa9fb5767069c6881c531b65b8441ef88cb4dc077aefd33b10e4d5be5"),
    "s": ("V2-S-CN33.yml", "weights/s-cn33-20261218", 66,
          "3b703c60d97ec0c9b9edb9ba27edcdd21547b416d2963d309cd96112c2c31fc3"),
}


def release_key(name):
    """Canonical filenames, with shorthand and older names retained for compatibility."""
    name = str(name).lower()
    for key in MODELS:
        if name in (key, f"bear2{key}.pt", f"bear-v2-{key}", f"bear-v2-{key}.pt"):
            return key
    return None


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside and retry.")


def download(variant, destination=None):
    """Fetch immutable model data without changing branches or overwriting files."""
    key = release_key(variant)
    if key is None:
        raise ValueError("Choose bear2t.pt or bear2s.pt")
    _, branch, count, checksum = MODELS[key]
    clone = (ROOT / ".git").exists()
    default = ROOT / "weights" if clone else Path.home() / ".cache" / "bear"
    folder = Path(destination or os.getenv("BEAR_WEIGHTS") or default).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"bear2{key}.pt"
    if path.exists():
        verify(path, checksum)
        return path
    legacy = folder / f"bear-v2-{key}.pt"
    if legacy.is_file():
        verify(legacy, checksum)
        # An old cache may be a symlink to a different filesystem.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            import shutil
            staged = Path(tmp) / path.name
            shutil.copyfile(legacy, staged)
            verify(staged, checksum)
            try:
                os.link(staged, path)
            except FileExistsError:
                verify(path, checksum)
        return path
    remote = os.getenv("BEAR_REMOTE") or (
        "origin" if clone else "https://github.com/xjn0412/bear-detector-v2.git")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        repo = ROOT if clone else Path(tmp)
        if not clone:
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        ref = f"refs/bear/{branch}"
        subprocess.run(["git", "fetch", "--no-tags", "--no-write-fetch-head",
                        remote, f"refs/heads/{branch}:{ref}"], check=True, cwd=repo)
        staged = Path(tmp) / path.name
        with staged.open("wb") as stream:
            for i in range(count):
                subprocess.run(["git", "cat-file", "blob", f"{ref}:checkpoint/part-{i:03d}"],
                               cwd=repo, stdout=stream, check=True)
        verify(staged, checksum)
        try:
            os.link(staged, path)
        except FileExistsError:
            verify(path, checksum)
    return path


def resolve(model, config=None, classes=None):
    path = Path(model).expanduser()
    key = release_key(model)
    if key is not None:
        if config is None:
            config = ROOT / "configs" / MODELS[key][0]
        if key == str(model).lower() or not path.is_file():
            path = download(key)
        else:
            verify(path, MODELS[key][3])
    if not path.is_file():
        raise FileNotFoundError(f"Expected bear2t.pt, bear2s.pt or a checkpoint path. Cannot open {path}")
    name = path.name
    path = path.resolve()
    run = path.parent.parent if path.parent.name == "training" else path.parent
    if config is None:
        if (run / "config.yml").is_file():
            config = run / "config.yml"
        else:
            key = release_key(name)
            if key is None:
                raise ValueError("Pass config=... for a standalone custom checkpoint")
            config = ROOT / "configs" / MODELS[key][0]
    config = Path(config).resolve(strict=True)
    if classes is None:
        classes = config.parent / "classes.json"
        if not classes.exists():
            if config.name not in {item[0] for item in MODELS.values()}:
                raise ValueError("Pass classes=... for a standalone custom config")
            classes = ROOT / "configs/coco-classes.json"
    classes = Path(classes).resolve(strict=True)
    schema = json.loads(classes.read_text(encoding="utf-8"))
    return path, config, classes, schema["classes"]
