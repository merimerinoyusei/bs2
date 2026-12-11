import random
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import torch

from bs2.encoding import augment, encode
from bs2.game import Rules, Snake, State, initial_state
from bs2.model import NeuralEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
from bs2.search import MCTS, Node
from bs2.selfplay import play_episode
from bs2.training import ReplayBuffer, update


class SearchTests(unittest.TestCase):
    def uniform(self, state):
        return np.full((2, 4), 0.25), 0.0

    def test_visit_accounting(self):
        s = initial_state(random.Random(4))
        result = MCTS(self.uniform, 30, seed=7).run(s)
        np.testing.assert_array_equal(result.visits.sum(axis=1), [30, 30])
        np.testing.assert_allclose(result.policies.sum(axis=1), [1, 1])

    def test_only_surviving_action_selected(self):
        # Wall on left/down and own neck on right: up is the sole escape.
        s = State((Snake(((0, 0), (1, 0), (2, 0))), Snake(((8, 8),) * 3)), rules=Rules(0, 0))
        result = MCTS(self.uniform, 20, seed=2).run(s)
        np.testing.assert_array_equal(result.policies[0], [1, 0, 0, 0])

    def test_winning_head_to_head_found(self):
        s = State((Snake(((3, 5),) * 4), Snake(((5, 5),) * 3)), rules=Rules(0, 0))
        def opponent_left(_):
            return np.array([[0.01, 0.01, 0.01, 0.97], [0, 0, 1, 0]]), 0.0
        result = MCTS(opponent_left, 80, seed=1).run(s)
        self.assertEqual(int(result.policies[0].argmax()), 3)

    def test_player_one_maximizes_own_value(self):
        s = initial_state(random.Random(0))
        node = Node(s, np.full((2, 4), 0.25), 0)
        node.visits[:] = 100
        node.totals[1] = [-100, -100, 100, -100]
        self.assertEqual(MCTS(self.uniform)._select(node, 1), 2)

    def test_seed_reproducible(self):
        s = initial_state(random.Random(0))
        a = MCTS(self.uniform, 12, seed=3).run(s, noise=True)
        b = MCTS(self.uniform, 12, seed=3).run(s, noise=True)
        np.testing.assert_array_equal(a.visits, b.visits)

    def test_expired_deadline_returns_valid_policy(self):
        result = MCTS(self.uniform, 100).run(initial_state(random.Random(0)),
                                            deadline=time.perf_counter() - 1)
        self.assertEqual(result.simulations, 0)
        np.testing.assert_allclose(result.policies.sum(axis=1), 1)


class EncodingTests(unittest.TestCase):
    def test_perspective_swap(self):
        s = initial_state(random.Random(0))
        a, b = encode(s, 0), encode(s, 1)
        np.testing.assert_array_equal(a[:6], b[6:12])
        np.testing.assert_array_equal(a[12], b[12])

    def test_all_symmetries_actions_follow_board(self):
        # Single head marker one cell above center: its transformed location
        # must match the transformed one-hot up action for all eight symmetries.
        directions = [(5, 6), (5, 4), (4, 5), (6, 5)]
        x = np.zeros((13, 11, 11), dtype=np.float32)
        x[0, 6, 5] = 1
        for rotation in range(4):
            for flip in (False, True):
                xx, pp = augment(x, np.array([1, 0, 0, 0], dtype=np.float32), rotation, flip)
                dx, dy = directions[int(pp.argmax())]
                self.assertEqual(xx[0, dy, dx], 1)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_neural_value_is_antisymmetric(self):
        torch.manual_seed(1)
        model = PolicyValueNet(8, 1)
        evaluator = NeuralEvaluator(model)
        s = initial_state(random.Random(0))
        swapped = State((s.snakes[1], s.snakes[0]), s.food, s.turn, s.rules)
        p, v = evaluator(s)
        pp, vv = evaluator(swapped)
        np.testing.assert_allclose(p[0], pp[1], atol=1e-6)
        self.assertAlmostEqual(v, -vv, places=6)

    def test_negative_policy_and_value_heads_keep_gradients(self):
        torch.manual_seed(42)
        model = PolicyValueNet(8, 1)
        with torch.no_grad():
            model.policy[0].weight.zero_()
            model.policy[0].bias.fill_(-1)
            model.value[0].weight.zero_()
            model.value[0].bias.fill_(-1)
        logits, values = model(torch.randn(4, 13, 11, 11))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1]))
        loss = loss + ((values - 0.7) ** 2).mean()
        loss.backward()
        self.assertGreater(model.policy[0].bias.grad.abs().sum().item(), 1e-7)
        self.assertGreater(model.value[0].bias.grad.abs().sum().item(), 1e-7)

    def test_old_relu_checkpoint_behavior_preserved(self):
        model = PolicyValueNet(8, 1, head_activation="relu").eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            save_checkpoint(path, model)
            data = torch.load(path, weights_only=True)
            del data["config"]["head_activation"]
            torch.save(data, path)
            restored, _ = load_checkpoint(path)
            restored.eval()
            x = torch.randn(2, 13, 11, 11)
            with torch.no_grad():
                a, va = model(x)
                b, vb = restored(x)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(va, vb))

    def test_selfplay_training_and_checkpoint_roundtrip(self):
        torch.manual_seed(1)
        model = PolicyValueNet(8, 1)
        evaluator = NeuralEvaluator(model)
        episode = play_episode(evaluator, random.Random(5), simulations=2, max_turns=5)
        self.assertEqual(episode.observations.shape[0], len(episode.values))
        np.testing.assert_allclose(episode.values[::2], -episode.values[1::2])
        replay = ReplayBuffer(100)
        replay.add(episode)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = next(model.parameters()).detach().clone()
        losses = update(model, optimizer, replay, np.random.default_rng(1),
                        steps=2, batch_size=4, device="cpu")
        self.assertTrue(np.isfinite(losses["loss"]))
        self.assertFalse(torch.equal(before, next(model.parameters())))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            save_checkpoint(path, model, iteration=1)
            restored, data = load_checkpoint(path)
            self.assertEqual(data["iteration"], 1)
            for a, b in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(a, b))
            replay_path = Path(temp) / "replay.npz"
            replay.save(replay_path)
            restored_replay = ReplayBuffer(100)
            restored_replay.load(replay_path)
            self.assertEqual(len(restored_replay.samples), len(replay.samples))

    def test_truncation_is_reported(self):
        def uniform(_):
            return np.full((2, 4), 0.25), 0.37
        episode = play_episode(uniform, random.Random(4), simulations=1, max_turns=1)
        self.assertTrue(episode.truncated)
        self.assertAlmostEqual(episode.result, 0.37)
