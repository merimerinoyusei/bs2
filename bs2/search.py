"""Decoupled PUCT for a two-player simultaneous, stochastic game.

Each player owns marginal action statistics. Both actions are selected BEFORE
the joint successor is examined: neither player observes the other's move.
Values always retain player-0 perspective, without alternating-ply sign flips.
This is a practical search heuristic, not a Nash-equilibrium solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Callable

import numpy as np

from .game import State, action_mask, step


@dataclass
class Node:
    state: State
    priors: np.ndarray
    value: float
    visits: np.ndarray = field(default_factory=lambda: np.zeros((2, 4), dtype=np.int64))
    totals: np.ndarray = field(default_factory=lambda: np.zeros((2, 4), dtype=np.float64))
    edges: dict = field(default_factory=dict)
    joint_visits: np.ndarray = field(default_factory=lambda: np.zeros((4, 4), dtype=np.int64))


@dataclass
class SearchResult:
    policies: np.ndarray
    visits: np.ndarray
    simulations: int


class MCTS:
    def __init__(self, evaluator: Callable, simulations=96, cpuct=1.5,
                 max_depth=64, seed=0):
        if simulations < 1 or max_depth < 1 or cpuct <= 0:
            raise ValueError("simulations, max_depth and cpuct must be positive")
        self.evaluator = evaluator
        self.simulations = simulations
        self.cpuct = cpuct
        self.max_depth = max_depth
        self.rng = random.Random(seed)

    def _node(self, state: State) -> Node:
        priors, value = self.evaluator(state)
        priors = np.asarray(priors, dtype=np.float64).copy()
        if priors.shape != (2, 4) or not np.isfinite(priors).all() or not math.isfinite(value):
            raise ValueError("Evaluator returned invalid policy/value")
        for i in range(2):
            mask = np.asarray(action_mask(state, i))
            priors[i] = np.maximum(priors[i], 0) * mask
            if priors[i].sum() == 0:
                priors[i] = mask
            priors[i] /= priors[i].sum()
        return Node(state, priors, float(np.clip(value, -1, 1)))

    def _select(self, node: Node, player: int) -> int:
        n = node.visits[player]
        q = np.divide(node.totals[player], n, out=np.zeros(4), where=n > 0)
        score = q + self.cpuct * node.priors[player] * math.sqrt(n.sum() + 1) / (1 + n)
        mask = np.asarray(action_mask(node.state, player))
        score[~mask] = -np.inf
        choices = np.flatnonzero(np.isclose(score, score.max(), atol=1e-10, rtol=0))
        return int(self.rng.choice(choices))

    def run(self, state: State, *, noise=False, deadline: float | None = None) -> SearchResult:
        if state.terminal:
            raise ValueError("Cannot search a terminal state")
        root = self._node(state)
        if noise:
            # Noise is training-only and applied independently for both players.
            nrng = np.random.default_rng(self.rng.getrandbits(64))
            for i in range(2):
                legal = np.flatnonzero(action_mask(state, i))
                root.priors[i, legal] = (0.75 * root.priors[i, legal]
                                        + 0.25 * nrng.dirichlet(np.full(len(legal), 0.3)))
        completed = 0
        for _ in range(self.simulations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            node = root
            path = []
            for _depth in range(self.max_depth):
                # Both selectors see exactly the same pre-move information.
                a = self._select(node, 0)
                b = self._select(node, 1)
                path.append((node, a, b))
                outcomes = node.edges.setdefault((a, b), [])
                # Stochastic progressive widening: iid food outcomes become
                # particles; reusing particles allows meaningful deeper search.
                cap = max(1, math.ceil(math.sqrt(node.joint_visits[a, b] + 1)))
                if len(outcomes) < cap:
                    successor = step(node.state, (a, b), self.rng)
                    child = None if successor.terminal else self._node(successor)
                    outcomes.append((successor, child))
                    value = successor.result if successor.terminal else child.value
                    break
                successor, child = self.rng.choice(outcomes)
                if successor.terminal:
                    value = successor.result
                    break
                node = child
            else:
                value = node.value
            for parent, a, b in path:
                parent.visits[0, a] += 1
                parent.visits[1, b] += 1
                parent.totals[0, a] += value
                parent.totals[1, b] -= value
                parent.joint_visits[a, b] += 1
            completed += 1
        counts = root.visits.astype(np.float64)
        policies = counts / completed if completed else root.priors.copy()
        return SearchResult(policies, root.visits.copy(), completed)


def choose(policy: np.ndarray, rng: random.Random, temperature=0.0) -> int:
    if temperature <= 0:
        return int(rng.choice(np.flatnonzero(policy == policy.max())))
    weights = np.power(policy, 1 / temperature)
    if weights.sum() == 0:
        weights = np.ones(4)
    return rng.choices(range(4), weights=weights, k=1)[0]
