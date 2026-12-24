"""Validation metrics at a single global threshold. No GPU required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bear.validation import operating_point
from tools.transfer_monitor import diagnostics, append_epoch


class F1Tests(unittest.TestCase):
    def test_macro_global_threshold(self):
        # One rare target and five common targets. Pooled F1 would choose .9.
        scores = [.9]*5 + [.8]*4 + [.15]
        m, curve = operating_point(scores, [0]*9+[1], [1]*5+[0]*4+[1], [0]*5+[1],
                                   grid=[.15, .25, .9])
        self.assertAlmostEqual(m["confidence"], .15)
        self.assertAlmostEqual(m["precision"], (5/9 + 1)/2)
        self.assertAlmostEqual(m["recall"], 1.)
        self.assertAlmostEqual(m["f1"], (10/14 + 1)/2)
        np.testing.assert_allclose(curve, [m["f1"], 5/14, .5])
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (6, 4, 0))
        self.assertAlmostEqual(m["precision_micro_025"], 5/9)
        json.dumps(m, allow_nan=False)

    def test_ties_and_absent_classes(self):
        m, _ = operating_point([.88,.88,.6,.6,.6,.6,.99], [0]*6+[9], [1,0,1,0,0,0,0], [0,0,1])
        self.assertEqual(m["confidence"], .88)
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (.25,.25,.25))
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1,2,2))

    def test_empty(self):
        for labels in ([], [0]):
            m, _ = operating_point([], [], [], labels)
            self.assertEqual((m["confidence"], m["f1"], m["fn"]), (.25, 0., len(labels)))
        m, _ = operating_point([.8], [1], [False], [0])
        self.assertEqual((m["confidence"], m["fp"], m["fn"]), (.25, 1, 1))

    def test_matching(self):
        data = {"annotations": [dict(image_id=k,category_id=1,bbox=[0,0,4,4],iscrowd=k==3)
                                for k in (1,2,3)]}
        rows = [[2,0,0,4,4,.3,1], [1,0,0,4,4,.35,1], [1,0,0,2,4,.95,1],
                [2,0,0,4,4,.6,3], [3,0,0,4,4,.25,1], [1,0,0,0,4,.85,1]]
        m = diagnostics(rows, data)
        self.assertEqual((m["confidence"],m["tp"],m["fp"],m["fn"]), (.3,2,2,0))
        self.assertAlmostEqual(m["precision"], 2/3)
        self.assertEqual(m["precision_micro_025"], .4)
        self.assertEqual(m["recall_micro_025"], 1.)

    def test_resume_old_history(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            path.write_text("epoch,precision,recall,elapsed_s\n1,.5,.6,9\n")
            for i in (2,3):
                append_epoch(path,dict(epoch=i,precision=.8,recall=.9,confidence=.45,f1=.85,
                                       precision_micro_025=.6,recall_micro_025=.97,elapsed_s=10*i))
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["confidence"] for r in rows], ["0.25","0.45","0.45"])
            self.assertEqual([r["elapsed_s"] for r in rows], ["9","20","30"])
            self.assertEqual(rows[0]["f1"], "")
            self.assertEqual(rows[0]["precision_micro_025"], ".5")

    def test_exhaustive(self):
        rng = np.random.default_rng(47)
        for _ in range(50):
            nt = rng.integers(1,9,5)
            labels = np.repeat(np.arange(len(nt)),nt)
            classes = np.r_[labels,rng.integers(0,6,36)]
            hit = np.arange(len(classes)) < len(labels)
            scores = rng.integers(0,20,len(classes))/20
            m, _ = operating_point(scores,classes,hit,labels)
            expected = []
            for t in np.unique(scores):
                keep = scores>=t
                tp = np.bincount(classes[hit & keep],minlength=6)[:5]
                count = np.bincount(classes[keep],minlength=6)[:5]
                expected.append(((2*tp/(nt+count)).mean(), t,
                                 (tp/np.maximum(count,1)).mean(),(tp/nt).mean()))
            peak = max(row[0] for row in expected)
            best = [row for row in expected if abs(row[0]-peak)<1e-12][-1]
            np.testing.assert_allclose([m["f1"],m["confidence"],m["precision"],m["recall"]],best)
