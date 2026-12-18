"""Resolve official aliases and local fine-tuning checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from http.client import IncompleteRead
from urllib.error import URLError
from urllib.request import urlopen

RELEASE_URL = "https://github.com/xjn0412/bear-detector-v2/releases/download"


ROOT = Path(__file__).resolve().parent / "_project"
if not (ROOT / "tools").is_dir():
    ROOT = ROOT.parent.parent

MODELS = {
    "l": ("V2-L-Concat.yml", None, 0,
          "de3a85ae52685da50e0f9795ecf5deede82f760bda04e636918e6e91a6793f4e"),
    "t": ("V2-T-ViT.yml", "weights/bear2t-fp16", 12,
          "ad854dce042d5f9145bf783534b517d1d3ab7f770375e1e78d89aafdc87915ce"),
    "s": ("V2-S-CN33.yml", "weights/bear2s-fp16", 33,
          "3e20eb2363673052d0630da044125f916d6879d55687088e356fecef4b01ecc5"),
}

# Existing local copies may still contain the full-precision release.
ARCHIVED_FP32 = {
    "t": "aa8fbd3fa9fb5767069c6881c531b65b8441ef88cb4dc077aefd33b10e4d5be5",
    "s": "3b703c60d97ec0c9b9edb9ba27edcdd21547b416d2963d309cd96112c2c31fc3",
}


def release_key(name):
    """Canonical filenames, with shorthand and older names retained for compatibility."""
    name = str(name).lower()
    for key in MODELS:
        if name in (key, f"bear2{key}.pt", f"bear-v2-{key}", f"bear-v2-{key}.pt"):
            return key
    return None


def checksum_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if checksum_of(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside and retry.")


def _release_file(staged):
    """Stream a single release asset. Git is a fallback for unavailable assets."""
    tag = "v2.2.0" if staged.name == "bear2l.pt" else "v2.1.0"
    try:
        with urlopen(f"{RELEASE_URL}/{tag}/{staged.name}", timeout=60) as response, staged.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
    except (URLError, TimeoutError, ConnectionError, IncompleteRead):
        return False
    return True


def download(variant, destination=None):
    """Fetch immutable model data without changing branches or overwriting files."""
    key = release_key(variant)
    if key is None:
        raise ValueError("Choose bear2t.pt, bear2s.pt or bear2l.pt")
    _, branch, count, checksum = MODELS[key]
    clone = (ROOT / ".git").exists()
    default = ROOT / "weights" if clone else Path.home() / ".cache" / "bear"
    folder = Path(destination or os.getenv("BEAR_WEIGHTS") or default).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"bear2{key}.pt"
    if path.exists():
        actual = checksum_of(path)
        if actual == checksum:
            return path
        if actual != ARCHIVED_FP32.get(key):
            raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside and retry.")
        # Preserve a verified older cache. New downloads use a sibling directory.
        folder = folder / "fp16"
        folder.mkdir(exist_ok=True)
        path = folder / path.name
        if path.exists():
            verify(path, checksum)
            return path
    remote = os.getenv("BEAR_REMOTE") or (
        "origin" if clone else "https://github.com/xjn0412/bear-detector-v2.git")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / path.name
        if (branch and os.getenv("BEAR_REMOTE")) or not _release_file(staged):
            if not branch:
                raise RuntimeError(f"Could not download {path.name}. Download it from GitHub Releases and retry.")
            repo = ROOT if clone else Path(tmp)
            if not clone:
                subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            ref = f"refs/bear/{branch}"
            subprocess.run(["git", "fetch", "--no-tags", "--no-write-fetch-head",
                            remote, f"refs/heads/{branch}:{ref}"], check=True, cwd=repo)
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
        elif checksum_of(path) not in (MODELS[key][3], ARCHIVED_FP32.get(key)):
            raise ValueError(f"Unrecognized release checkpoint at {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Expected bear2t.pt, bear2s.pt, bear2l.pt or a checkpoint path. Cannot open {path}")
    name = path.name
    # A symlink can point into the original training folder. Prefer metadata
    # beside the supplied file over unrelated config.yml files at its target.
    supplied = path.absolute()
    path = path.resolve()

    def run_folder(file):
        return file.parent.parent if file.parent.name == "training" else file.parent

    run = run_folder(supplied)
    if config is None:
        if (run / "config.yml").is_file():
            config = run / "config.yml"
        else:
            key = release_key(name)
            if key is not None:
                config = ROOT / "configs" / MODELS[key][0]
            elif (run_folder(path) / "config.yml").is_file():
                config = run_folder(path) / "config.yml"
            else:
                raise ValueError("Pass config=... for a standalone custom checkpoint")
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
