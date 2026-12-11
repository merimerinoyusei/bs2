import random
import time
import unittest

import numpy as np

from bs2.game import State, Snake, Rules, initial_state
from bs2.matrix_search import MatrixMCTS, solve_game
from bs2.strategy import strategic_value, canonical, expand, bit, distances
from bs2.evaluation import Agent


class MatrixGameTests(unittest.TestCase):
    def test_matching_pennies_requires_mixing(self):
        p, q, v = solve_game([[1, -1], [-1, 1]])
        np.testing.assert_allclose(p, [0.5, 0.5])
        np.testing.assert_allclose(q, [0.5, 0.5])
        self.assertAlmostEqual(v, 0)

    def test_rock_paper_scissors(self):
        p, q, v = solve_game([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
        np.testing.assert_allclose(p, [1/3] * 3)
        np.testing.assert_allclose(q, [1/3] * 3)

    def test_saddle_and_player_one_sign(self):
        p, q, v = solve_game([[0.8, 0.9], [0.2, -0.5]])
        np.testing.assert_allclose(p, [1, 0])
        np.testing.assert_allclose(q, [1, 0])
        self.assertAlmostEqual(v, 0.8)

    def test_random_game_duality(self):
        rng = np.random.default_rng(1234)
        for shape in ((2, 2), (3, 3), (3, 4), (4, 4)):
            for _ in range(20):
                a = rng.normal(size=shape)
                p, q, value = solve_game(a)
                self.assertAlmostEqual(p.sum(), 1)
                self.assertAlmostEqual(q.sum(), 1)
                self.assertGreaterEqual(p.min(), 0)
                self.assertGreaterEqual(q.min(), 0)
                self.assertLess((a @ q).max() - (p @ a).min(), 0.15)


class TacticalTests(unittest.TestCase):
    def test_bitboard_no_horizontal_wrap(self):
        self.assertFalse(expand(bit((10, 4))) & bit((0, 5)))
        self.assertFalse(expand(bit((0, 4))) & bit((10, 3)))

    def test_full_board_distance(self):
        layers, seen = distances((0, 0), 0)
        self.assertEqual(seen.bit_count(), 121)
        self.assertEqual(len(layers), 21)

    def test_value_antisymmetric(self):
        for seed in range(10):
            s = initial_state(random.Random(seed))
            self.assertAlmostEqual(strategic_value(s), -strategic_value(canonical(s, 1)))

    def test_head_to_head_trap_avoided_before_any_simulations(self):
        s = State((Snake(((3, 5),) * 3), Snake(((5, 5),) * 4)), rules=Rules(0, 0))
        result = MatrixMCTS(simulations=0, tactical_depth=2).run(s)
        self.assertEqual(result.policies[0, 3], 0)
        np.testing.assert_allclose(result.policies.sum(1), [1, 1])

    def test_visit_accounting(self):
        r = MatrixMCTS(simulations=12, tactical_depth=1).run(initial_state(random.Random(1)))
        np.testing.assert_array_equal(r.visits.sum(1), [12, 12])

    def test_decision_identical_when_player_labels_swapped(self):
        s = initial_state(random.Random(42))
        a = Agent("tactical", simulations=4, seed=99, tactical_depth=2)
        b = Agent("tactical", simulations=4, seed=99, tactical_depth=2)
        self.assertEqual(a.move(s, 0), b.move(canonical(s, 1), 1))

    def test_short_budget_has_valid_fallback(self):
        s = initial_state(random.Random(0))
        r = MatrixMCTS(simulations=1000).run(s, deadline=time.perf_counter() - 1)
        self.assertEqual(r.simulations, 0)
        np.testing.assert_allclose(r.policies.sum(1), 1)
