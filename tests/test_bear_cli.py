"""CPU regression tests for the shared CLI, downloads and tracker."""
import hashlib
from io import BytesIO
from urllib.error import URLError
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bear.cli import parse
from bear.model import BEAR, _run
from bear.weights import ARCHIVED_FP32, MODELS, download, release_key
from tools.tracking import Tracker


class Commands(unittest.TestCase):
    def test_yolo_options(self):
        _, args = parse(["train", "data=data.yaml", "lr0=0.0002", "imgsz=640"])
        self.assertEqual(args["lr"], .0002)
        self.assertEqual(args["imgsz"], 640)
        self.assertEqual(parse(["predict", "source=a=b.jpg"])[1]["source"], "a=b.jpg")
        model = BEAR.__new__(BEAR)
        for operation, args in [(model.train, ["data.yaml"]), (model.predict, ["image.jpg"]),
                                (model.track, ["video.mp4"]), (model.export, [])]:
            with self.assertRaisesRegex(ValueError, "imgsz=640"):
                operation(*args, imgsz=320)
        with self.assertRaisesRegex(ValueError, "only one"):
            model.train("data.yaml", lr=.001, lr0=.001)
        with self.assertRaisesRegex(ValueError, "positive"):
            model.train("data.yaml", lr0=float("nan"))

    @patch("bear.model._run")
    @patch("torch.cuda.is_available", return_value=True)
    def test_python_lr0(self, available, run):
        with patch("bear.weights.download", return_value=Path(__file__)):
            model = BEAR("s")
        with tempfile.TemporaryDirectory() as tmp:
            model.train(__file__, lr0=.0002, output=Path(tmp) / "run")
        args = run.call_args_list[0].args
        self.assertEqual(args[args.index("--lr") + 1], .0002)

    def test_model_filenames(self):
        for key in ("s", "t", "l"):
            name = f"bear2{key}.pt"
            self.assertEqual(release_key(name), key)
            self.assertEqual(release_key(f"bear-v2-{key}.pt"), key)
            self.assertEqual(parse(["download", "model=" + name])[1]["model"], name)
            with patch("bear.weights.download", return_value=Path(__file__)) as fetch:
                model = BEAR(name)
                fetch.assert_called_once_with(key)
                self.assertEqual(model.config.name, MODELS[key][0])
        self.assertEqual(parse(["predict", "source=1.jpg"])[1]["model"], "bear2t.pt")
        self.assertTrue(parse(["export", "format=pt", "half=true"])[1]["half"])

    def test_half_bundle(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            path = run / "last.pth"
            tensors = {"x": torch.ones(3), "counter": torch.tensor(2)}
            torch.save({"model": tensors}, path)
            (run / "config.yml").touch()
            (run / "classes.json").write_text('{"classes":[{"name":"bear"}]}')
            result = BEAR(path).export(format="pt", half=True, output=run / "bundle")
            data = torch.load(result, weights_only=True)["model"]
            self.assertEqual(data["x"].dtype, torch.float16)
            self.assertEqual(data["counter"].dtype, torch.int64)
            self.assertEqual(BEAR(result).names[0]["name"], "bear")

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

    def test_symlink_release_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "original"
            target.mkdir()
            (target / "config.yml").touch()
            (target / "source.pt").touch()
            link = root / "bear2t.pt"
            try:
                link.symlink_to(target / "source.pt")
            except OSError as exc:
                self.skipTest(str(exc))
            self.assertEqual(BEAR(link).config.name, "V2-T-ViT.yml")
            (target / "classes.json").write_text('{"classes":[{"name":"custom"}]}')
            custom = root / "custom.pt"
            custom.symlink_to(target / "source.pt")
            self.assertEqual(BEAR(custom).names[0]["name"], "custom")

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

    def test_release_asset_and_cache(self):
        spec = ("test.yml", "weights/mock", 1, hashlib.sha256(b"good").hexdigest())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(MODELS, mock=spec), \
                patch.dict(os.environ, BEAR_REMOTE=""), patch("bear.weights.urlopen") as fetch, \
                patch("bear.weights.subprocess.run") as git:
            fetch.return_value = BytesIO(b"bad")
            with self.assertRaises(ValueError):
                download("mock", tmp)
            self.assertFalse((Path(tmp) / "bear2mock.pt").exists())
            fetch.return_value = BytesIO(b"good")
            path = download("mock", tmp)
            self.assertTrue(fetch.call_args.args[0].endswith("/v2.1.0/bear2mock.pt"))
            self.assertEqual(path.read_bytes(), b"good")
            self.assertEqual(download("mock", tmp), path)
            self.assertEqual(fetch.call_count, 2)
            git.assert_not_called()

    def test_large_release(self):
        with tempfile.TemporaryDirectory() as tmp, patch("bear.weights.urlopen") as fetch, \
                patch("bear.weights.subprocess.run") as git:
            fetch.side_effect = URLError("offline")
            with self.assertRaisesRegex(RuntimeError, "bear2l.pt"):
                download("bear2l.pt", tmp)
            self.assertTrue(fetch.call_args.args[0].endswith("/v2.2.0/bear2l.pt"))
            git.assert_not_called()

    def test_release_unavailable(self):
        from bear.weights import _release_file
        with patch("bear.weights.urlopen", side_effect=URLError("offline")):
            self.assertFalse(_release_file(Path("bear2s.pt")))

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
                path.write_bytes(b"legacy")
                with patch.dict(ARCHIVED_FP32, mock=hashlib.sha256(b"legacy").hexdigest()):
                    current = download("mock", path.parent)
                    self.assertEqual(current, path.parent / "fp16" / path.name)
                    self.assertEqual(current.read_bytes(), b"abcdef")
                    self.assertEqual(download("mock", path.parent), current)
                    self.assertEqual(path.read_bytes(), b"legacy")
                path.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    download("mock", path.parent)
                self.assertEqual(path.read_bytes(), b"bad")


if __name__ == "__main__":
    unittest.main()
