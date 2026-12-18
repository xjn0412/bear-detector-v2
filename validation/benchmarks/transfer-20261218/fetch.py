"""Fetch pinned upstream assets. Run from the benchmark directory before starting Docker."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

odinw = "https://huggingface.co/GLIPModel/GLIP/resolve/main/odinw_35/"
urls = {
    "cr7": ("CR7-DET.zip", "https://zenodo.org/records/14264153/files/CR7-DET.zip?download=1"),
    "ksdd2": ("KSDD2.zip", "https://go.vicos.si/kolektorsdd2"),
    "pothole": ("pothole.zip", odinw+"pothole.zip"),
    "maritime": ("AerialMaritimeDrone.zip", odinw+"AerialMaritimeDrone.zip"),
    "raccoon": ("Raccoon.zip", odinw+"Raccoon.zip"),
    "smoke": ("WildfireSmoke.zip", odinw+"WildfireSmoke.zip"),
    "wildlife": ("wildlife.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"),
    "aquarium": ("aquarium.zip", "https://huggingface.co/GLIPModel/GLIP/resolve/main/odinw_35/Aquarium.zip"),
    "gc10": ("gc10.zip", "https://www.kaggle.com/api/v1/datasets/download/alex000kim/gc10det"),
    "bccd": ("BCCD.zip", "https://codeload.github.com/Shenggan/BCCD_Dataset/zip/refs/heads/master"),
    "pills": ("pills.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip"),
    "neu": ("neu.zip", "https://www.kaggle.com/api/v1/datasets/download/kaustubhdikshit/neu-surface-defect-database"),
    "penn": ("penn.zip", "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"),
    "pcb": ("pcb.zip", "https://www.kaggle.com/api/v1/datasets/download/akhatova/pcb-defects"),
}
drive = {
    "s":"1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z",
    "m":"1O-YpP4X-quuOXbi96y2TKkztbjroP5mX",
    "l":"1shO9EzZvXZyKedE2urLsN4dwEv8Jqa_8",
    "x":"19gnkMTgFveJsrOvSmEPQXCTG6v9oQHN3",
}


def fetch(name, url, expected):
    dest = Path(name)
    tmp = dest.with_suffix(dest.suffix + ".part")
    path = dest if dest.exists() else tmp
    if path == tmp:
        subprocess.run(["curl", "-fSL", "--retry", "3", url, "-o", str(tmp)], check=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Check upstream revision and file contents for {path}")
    if path == tmp:
        path.rename(dest)


def checkout(folder, url, revision):
    if not Path(folder).exists():
        subprocess.run(["git", "clone", "--no-checkout", url, folder], check=True)
        subprocess.run(["git", "-C", folder, "checkout", "--detach", revision], check=True)
    got = subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"], text=True).strip()
    if got != revision or not (Path(folder)/"engine").is_dir():
        raise ValueError(f"Use a clean {folder} checkout of {revision}")


def h2detr(records):
    checkout("H2-DETR", "https://github.com/Intellindust-AI-Lab/H2-DETR.git",
             "decdc730f7b0a711d5f36fcd1bb0b4713b73b694")
    Path("h2").mkdir(exist_ok=True)
    for size in "smlx":
        filename = f"h2detr_{size}.pth"
        fetch(Path("h2")/filename,
              f"https://github.com/capsule2077/H2-DETR/releases/download/v1/{filename}",
              records[f"h2detr{size}-speed"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h2-only", action="store_true",
                        help="Only fetch H2-DETR code and detection weights for an existing benchmark")
    args = parser.parse_args()
    records = json.loads(Path("measurements.json").read_text())
    h2detr(records)
    if args.h2_only:
        raise SystemExit
    for key, (name, url) in urls.items():
        fetch(name, url, records["splits"][key]["archive"])
    fetch("bear2l.pt", "https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt",
          records["bear2l-speed"]["sha256"])
    for size, file_id in drive.items():
        yolo = f"yolo26{size}"
        fetch(yolo+".pt", f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{yolo}.pt",
              records[yolo+"-speed"]["sha256"])
        fetch(f"rt{size}.pth", f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
              records["rtdetrv4"+size+"-speed"]["sha256"])
    checkout("RT-DETRv4-main", "https://github.com/RT-DETRs/RT-DETRv4.git",
             "55fefaaed7efe2a5f72d0a18fd4e05965e35c292")
