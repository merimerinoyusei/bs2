import random
import unittest
from argparse import Namespace
import numpy as np

from bs2.game import State, Snake, Rules, initial_state
from bs2.refined_search import RefinedMCTS
from bs2.merged_search import MergedMCTS
from bs2.dynamic_strategy import dynamic_value, released_distances
from bs2.strategy import canonical, bit
from bs2.evaluation import Agent, _play_game
from bs2.lean_search import LeanMCTS
from bs2.native_eval import _library, native_value, NativeMCTS
from bs2.strategy import strategic_value
from bs2.league import BalancedReplay
from bs2.training import ReplayBuffer
from bs2.selfplay import Episode


class RefinementTests(unittest.TestCase):
    @unittest.skipIf(_library is None,'Optional native evaluator unavailable')
    def test_native_evaluator_matches_python_and_search(self):
        for seed in range(20):
            state=initial_state(random.Random(seed))
            self.assertAlmostEqual(native_value(state),strategic_value(state),places=13)
            a=NativeMCTS(simulations=6,seed=seed).run(state)
            from bs2.matrix_search import MatrixMCTS
            b=MatrixMCTS(simulations=6,seed=seed).run(state)
            np.testing.assert_allclose(a.policies,b.policies,atol=1e-10)
            np.testing.assert_array_equal(a.visits,b.visits)

    def test_balanced_replay_half_recent_examples(self):
        def episode(value):
            return Episode(np.full((4,13,11,11),value,dtype=np.float32),
                           np.full((4,4),0.25,dtype=np.float32),
                           np.full(4,value,dtype=np.float32),2,False,value)
        old,recent=ReplayBuffer(10),ReplayBuffer(10)
        old.add(episode(0));recent.add(episode(1))
        x,p,z=BalancedReplay(old,recent).batch(8,np.random.default_rng(1))
        self.assertEqual(x.shape,(8,13,11,11))
        self.assertEqual(z.sum(),4)
        np.testing.assert_allclose(p.sum(1),1)
    def test_same_engine_same_physical_seat_rng_gives_identical_aa_replays(self):
        args = Namespace(model='tactical',opponent='tactical',simulations=0,threads=1,
                         device='cpu',seed=702,engine='matrix',opponent_engine='matrix',
                         tactical_depth=1,neural_weight=0,rng_protocol='seat',
                         max_turns=6,replay=True)
        a,_,frames_a = _play_game((args,0))
        b,_,frames_b = _play_game((args,1))
        self.assertEqual(frames_a,frames_b)
        if a['outcome'] != 'truncated':
            inverse = {'wins':'losses','losses':'wins','draws':'draws'}
            self.assertEqual(b['outcome'],inverse[a['outcome']])

    def test_lean_only_calls_network_at_root(self):
        calls=[]
        def evaluator(s):
            calls.append(s)
            return np.full((2,4),0.25),0.8
        state=initial_state(random.Random(8))
        result=LeanMCTS(evaluator,simulations=16).run(state)
        self.assertEqual(calls,[state])
        np.testing.assert_array_equal(result.visits.sum(1),[16,16])

    def test_lean_rejects_misleading_value_weight(self):
        with self.assertRaises(ValueError):
            LeanMCTS(neural_weight=0.2)
    def test_forced_next_turn_win_backed_up_without_network_dilution(self):
        state = State((Snake(((3,3),(2,3),(1,3))),
                       Snake(((10,10),(10,9),(9,9),(9,10),(8,10)))), rules=Rules(0,0))
        evaluator = lambda _: (np.full((2,4), 0.25), -0.9)
        search = RefinedMCTS(evaluator, simulations=0)
        search._root_depth = 1
        search._node(state)
        self.assertEqual(search._value(state), 1)

    def test_duplicate_chance_particles_share_child_statistics(self):
        state = initial_state(random.Random(7), Rules(0,0))
        search = MergedMCTS(simulations=48, seed=9)
        result = search.run(state)
        shared = 0
        for node in search.state_nodes.values():
            for particles in node.children.values():
                if len(particles) > 1 and particles[0][1] is not None:
                    self.assertTrue(all(child is particles[0][1] for _,child in particles))
                    shared += 1
        self.assertGreater(shared, 0)
        np.testing.assert_array_equal(result.visits.sum(1), [48,48])

    def test_refined_and_merged_reproducible(self):
        state = initial_state(random.Random(8))
        for cls in (RefinedMCTS, MergedMCTS):
            a = cls(simulations=16, seed=90).run(state, noise=True)
            b = cls(simulations=16, seed=90).run(state, noise=True)
            np.testing.assert_allclose(a.policies, b.policies)

    def test_dynamic_value_antisymmetric(self):
        for seed in range(8):
            s = initial_state(random.Random(seed))
            self.assertAlmostEqual(dynamic_value(s), -dynamic_value(canonical(s,1)))

    def test_dynamic_old_head_not_released_early(self):
        snakes = (Snake(((0,0),)), Snake(((1,0),)*3))
        layers,_ = released_distances((0,0),snakes)
        self.assertFalse(layers[1] & bit((1,0)))
        self.assertTrue(layers[3] & bit((1,0)))

    def test_seat_invariance_for_new_engines(self):
        state = initial_state(random.Random(8))
        for engine in ('refined','merged','dynamic'):
            a = Agent('tactical',4,seed=77,engine=engine)
            b = Agent('tactical',4,seed=77,engine=engine)
            self.assertEqual(a.move(state,0),b.move(canonical(state,1),1))
