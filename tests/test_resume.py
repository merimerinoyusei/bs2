from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bs2.model import load_checkpoint
from bs2.training import train


class ResumeTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_cpu_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            def args(name, iterations, resume=None):
                return Namespace(command="train", output=str(Path(tmp) / name),
                                 resume=resume, iterations=iterations, games=1,
                                 train_steps=2, batch_size=4, replay_capacity=100,
                                 channels=8, blocks=1, lr=0.001, simulations=2,
                                 max_turns=6, seed=12, threads=1, device="cpu")
            with redirect_stdout(StringIO()):
                train(args("continuous", 2))
                train(args("resumed", 1))
                train(args("resumed", 1, str(Path(tmp) / "resumed" / "latest.pt")))
            first, _ = load_checkpoint(Path(tmp) / "continuous" / "latest.pt")
            second, _ = load_checkpoint(Path(tmp) / "resumed" / "latest.pt")
            for a, b in zip(first.parameters(), second.parameters()):
                self.assertTrue(torch.equal(a, b))
            with (np.load(Path(tmp) / "continuous" / "replay_000002.npz") as a,
                  np.load(Path(tmp) / "resumed" / "replay_000002.npz") as b):
                np.testing.assert_array_equal(a["policies"], b["policies"])
