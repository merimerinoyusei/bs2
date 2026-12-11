"""Keep the historical league trajectory reproducible with explicit defaults."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bs2.league import league_game
from bs2.encoding import encode
from bs2.game import initial_state
from bs2.model import PolicyValueNet, save_checkpoint
import random


class LeagueOpponentTests(unittest.TestCase):
    def test_explicit_default_opponent_preserves_the_legacy_episode(self):
        torch.set_num_threads(1)
        torch.manual_seed(97531)
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "actor.pt")
            save_checkpoint(path, PolicyValueNet(channels=8, blocks=0))
            job = (3721, path, path, 0, 3, "frozen")
            legacy, legacy_detail = league_game(job)
            explicit, explicit_detail = league_game((*job, (16, 2)))
        self.assertEqual(legacy_detail, explicit_detail)
        self.assertEqual(legacy.turns, explicit.turns)
        np.testing.assert_array_equal(legacy.observations, explicit.observations)
        np.testing.assert_array_equal(legacy.policies, explicit.policies)
        np.testing.assert_array_equal(legacy.values, explicit.values)

    def test_explicit_seat_records_the_actual_candidates_perspective(self):
        torch.set_num_threads(1)
        torch.manual_seed(97532)
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "actor.pt")
            save_checkpoint(path, PolicyValueNet(channels=8, blocks=0))
            episode, detail = league_game((3722, path, path, 0, 1, "frozen", (0, 3, 1)))
        self.assertEqual(detail["seat"], 1)
        np.testing.assert_array_equal(episode.observations[0], encode(initial_state(random.Random(3722)), 1))
