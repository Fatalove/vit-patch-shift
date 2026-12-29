"""Offline checks. Neither torchvision nor the CIFAR-10 images are required."""
import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "reproduce"))

import reproduce
from run import JOBS, commands
from vit.protocol import macs, offsets


class ArchiveTests(unittest.TestCase):
    def test_prediction_checks_and_protocol(self):
        reproduce.verify_archive(reproduce.DATA)
        with np.load(reproduce.DATA / "evidence.npz", allow_pickle=False) as f:
            data = dict(f)
        self.assertEqual(len(list(offsets())), 33)
        for split, size in (("val", 5000), ("test", 10000)):
            self.assertEqual(len(np.unique(data[split + "ids"])), size)
            np.testing.assert_array_equal(
                np.bincount(data[split + "labels"]), np.full(10, size // 10)
            )
            for model, seed in JOBS:
                p = data[f"{split}{model}_s{seed}"]
                self.assertEqual(p.shape, (size, 33))
                self.assertTrue(np.all((0 <= p) & (p < 10)))
        with redirect_stdout(io.StringIO()):
            reproduce.check_predictions(data)
            reproduce.check_probes()

    def test_corrupted_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "copy"
            shutil.copytree(reproduce.DATA, target)
            (target / "probe.csv").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "probe.csv"):
                reproduce.verify_archive(target)

    def test_history_and_compute(self):
        with (reproduce.DATA / "history.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 450)
        for model, seed in JOBS:
            epochs = [int(r["epoch"]) for r in rows
                      if r["model"] == model and int(r["seed"]) == seed]
            self.assertEqual(epochs, list(range(1, 31)))
        with (reproduce.DATA / "models.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                self.assertEqual(int(row["MAC"]), macs(row["model"]))

    def test_stage_plan(self):
        fits = list(commands("fit"))
        tests = list(commands("test"))
        self.assertEqual(len(fits), 15)
        self.assertEqual(len(tests), 15)
        self.assertEqual(len(list(commands("probe"))), 2)
        self.assertEqual(len(set(JOBS)), 15)
        for (model, seed), fit, test in zip(JOBS, fits, tests):
            path = f"runs/fit/{model}_s{seed}"
            self.assertEqual(fit[fit.index("--out") + 1], path)
            self.assertEqual(test[test.index("--fit") + 1], path)
            self.assertNotIn("--download", test)


if __name__ == "__main__":
    unittest.main()
