"""CPU regression tests for the shared CLI, downloads and tracker."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bear.cli import parse
from bear.model import BEAR, _run
from bear.weights import MODELS, download
from tools.tracking import Tracker


class Commands(unittest.TestCase):
    def test_both_syntaxes(self):
        _, a = parse(["track", "model=s", "source=movie 1.mp4", "max_age=4", "save=false"])
        _, b = parse(["track", "--model", "s", "--source", "movie 1.mp4", "--max-age", "4", "--save", "no"])
        self.assertEqual(a, b)
        self.assertFalse(a["save"])
        self.assertEqual(parse(["train", "data=data.yaml", "device=0,1"])[1]["device"], "0,1")
        self.assertEqual(parse(["export", "model=t"])[1]["format"], "onnx")

    @patch("bear.model.subprocess.run")
    def test_distributed_boundary(self, run):
        _run("train_custom.py", "--run", "output", devices=["1", "3"])
        command = run.call_args.args[0]
        self.assertLess(command.index("--"), command.index("--run"))
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1,3")

    def test_local_model_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "training").mkdir()
            path = run / "training/last.pth"
            path.touch()
            (run / "config.yml").touch()
            (run / "classes.json").write_text('{"classes":[{"name":"bear"}]}')
            self.assertEqual(BEAR(path).names[0]["name"], "bear")

    def test_association(self):
        tracker = Tracker(max_age=1)
        box = [[0, 0, 20, 20]]
        self.assertEqual(tracker.update(box, [.8], [1]), [(0, 1)])
        self.assertEqual(tracker.update(box, [.15], [1]), [(0, 1)])
        self.assertEqual(tracker.update(box, [.9], [2]), [(0, 2)])
        tracker.update([], [], [])
        tracker.update([], [], [])
        self.assertEqual(tracker.update(box, [.7], [2]), [(0, 3)])

    def test_fetch_reassembly_and_corruption_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "mock"
            parts = repo / "checkpoint"
            parts.mkdir(parents=True)
            def git(*args):
                subprocess.run(["git", *args], cwd=repo, check=True)
            git("init", "-q", "-b", "weights/mock")
            (parts / "part-000").write_bytes(b"abc")
            (parts / "part-001").write_bytes(b"def")
            git("add", "checkpoint")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "model")
            spec = ("test.yml", "weights/mock", 2, hashlib.sha256(b"abcdef").hexdigest())
            with patch.dict(MODELS, mock=spec), patch.dict(os.environ, BEAR_REMOTE=str(repo)), \
                    patch("bear.weights.ROOT", root):
                path = download("mock", root / "weights")
                self.assertEqual(path.read_bytes(), b"abcdef")
                path.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    download("mock", path.parent)
                self.assertEqual(path.read_bytes(), b"bad")


if __name__ == "__main__":
    unittest.main()
