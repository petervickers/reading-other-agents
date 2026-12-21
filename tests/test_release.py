"""Exercise the numbered scripts without reading or overwriting research outputs."""

import json
import runpy
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from rofm import figure_models, generate, other_agent, results, trainer


class ReleaseTests(unittest.TestCase):
    def test_crossing(self):
        self.assertIsNone(results.crossing({100: 3, 10000: 2}, 1))
        self.assertEqual(results.crossing({100: 1, 10000: 2}, 1), 100)
        self.assertAlmostEqual(results.crossing({100: 3, 10000: 1}, 2), 1000)

    def test_seed_selection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "1.json").write_text('{"seed":1}')
            (root / "0.json").write_text("stale and unreadable")
            self.assertEqual(results.records(root, "{s}.json", [1]), [{"seed": 1}])
            with self.assertRaises(FileNotFoundError):
                results.records(root, "{s}.json", [1, 2])
            with self.assertRaises(ValueError):
                results.records(root, "{s}.json", [1, 1])

    def test_pipeline(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        scripts = root / "scripts"
        shutil.copytree(Path(__file__).resolve().parents[1] / "scripts", scripts)

        def run(number, *args):
            path = next(scripts.glob(f"{number:02d}_*.py"))
            with patch.object(sys, "argv", [str(path), *args]):
                runpy.run_path(str(path), run_name="__main__")

        # Keep real checkpoint writes, validation and inference, with tiny budgets.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        train = trainer.Trainer.train

        def one_step(self):
            return train(self, n_steps=1, val_every=1)

        for obj, key, value in [
            (trainer.Trainer, "train", one_step),
            (trainer, "BATCH_SIZE", 16),
            (generate, "SPLIT_SIZES", {"train": 128, "val": 64, "test": 128}),
            (other_agent, "N_EPISODES", 8),
            (results, "LABEL_COUNTS", (100, 200)),
            (figure_models, "LABEL_COUNTS", (100, 200)),
            (torch.cuda, "is_available", lambda: False),
            (trainer, "get_device", lambda: torch.device("cpu")),
        ]:
            self.enterContext(patch.object(obj, key, value))
        seeds = ("--seeds", "2")
        run(1)
        for role in ("both", "activemix", "activemixu"):
            run(2, "--seed", "2", "--role", role)
        run(3, *seeds)
        run(4, *seeds, "--tag", "_N20000")
        run(5, *seeds, "--max_steps", "1", "--eval_every", "1")
        run(6, *seeds)
        run(7, *seeds)
        res = root / "outputs" / "results"
        # Exercise the no-crossing path independently of random model quality.
        for path in (res / "amortised").glob("*.json"):
            row = json.loads(path.read_text())
            row["err"]["32"] = 5.5
            path.write_text(json.dumps(row))
        run(8, *seeds)
        summary = json.loads((res / "other_agent_summary.json").read_text())
        self.assertEqual(summary["seeds"], [2])
        self.assertIn("not reached", summary["Lstar_m32"])
        run(9, *seeds)
        for ext in ("pdf", "png"):
            self.assertGreater((root / "outputs" / "figures" / f"fig_models_compact.{ext}").stat().st_size, 0)
