"""Tactically initialized simultaneous-move matrix MCTS.

Every root joint action gets an exact collision check and a two-turn maximin
bootstrap. Further simulations refine sampled stochastic continuations. A
zero-sum matrix game selects a mixed policy, rather than taking argmax over
decoupled visit counts. Neural priors guide exploration; neural and strategic
values are explicitly blended. This remains a finite-search approximation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import random
import time

import numpy as np

from .game import State, Rules, action_mask, step
from .search import SearchResult
from .strategy import strategic_value


def solve_game(matrix, row_prior=None, col_prior=None):
    """Small zero-sum game, via saddle test then support enumeration.

    Returns independent row/column mixtures. The column player minimizes the
    same payoff. Matrices are at most 4x4. Degenerate failures use bounded
    fictitious play, never a sequential look-at-the-opponent-action policy.
    """
    a = np.asarray(matrix, dtype=np.float64)
    nr, nc = a.shape
    rp = np.ones(nr) if row_prior is None else np.asarray(row_prior, dtype=float)
    cp = np.ones(nc) if col_prior is None else np.asarray(col_prior, dtype=float)
    low, high = a.min(axis=1), a.max(axis=0)
    lower, upper = low.max(), high.min()
    if upper - lower <= 1e-8:
        p = rp * (low >= lower - 1e-8)
        q = cp * (high <= upper + 1e-8)
        if not p.sum():
            p = (low >= lower - 1e-8).astype(float)
        if not q.sum():
            q = (high <= upper + 1e-8).astype(float)
        p, q = p / p.sum(), q / q.sum()
        return p, q, float(p @ a @ q)
    for k in range(2, min(nr, nc) + 1):
        for rows in combinations(range(nr), k):
            for cols in combinations(range(nc), k):
                sub = a[np.ix_(rows, cols)]
                lhs = np.block([[sub.T, -np.ones((k, 1))],
                                [np.ones((1, k)), np.zeros((1, 1))]])
                rhs = np.r_[np.zeros(k), 1.0]
                try:
                    pv = np.linalg.solve(lhs, rhs)
                    lhs[:k, :k] = sub
                    qv = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    continue
                if pv[:-1].min() < -1e-7 or qv[:-1].min() < -1e-7:
                    continue
                p, q = np.zeros(nr), np.zeros(nc)
                p[list(rows)] = np.maximum(pv[:-1], 0)
                q[list(cols)] = np.maximum(qv[:-1], 0)
                if (a @ q).max() <= pv[-1] + 1e-6 and (p @ a).min() >= pv[-1] - 1e-6:
                    return p / p.sum(), q / q.sum(), float(pv[-1])
    # Rare rectangular/degenerate support case.
    counts_p, counts_q = rp / rp.sum(), cp / cp.sum()
    for _ in range(256):
        counts_p[int((a @ counts_q).argmax())] += 1
        counts_q[int((counts_p @ a).argmin())] += 1
    p, q = counts_p / counts_p.sum(), counts_q / counts_q.sum()
    return p, q, float(p @ a @ q)


@dataclass
class MatrixNode:
    state: State
    actions: tuple[list[int], list[int]]
    initial: np.ndarray
    priors: np.ndarray
    counts: np.ndarray
    sums: np.ndarray
    children: dict = field(default_factory=dict)


class MatrixMCTS:
    def __init__(self, evaluator=None, simulations=64, seed=0, *, neural_weight=0.2,
                 tactical_depth=2, max_depth=24):
        if simulations < 0 or not 0 <= neural_weight <= 1 or tactical_depth not in (1, 2, 3):
            raise ValueError("Invalid search settings")
        self.evaluator = evaluator
        self.simulations = simulations
        self.neural_weight = neural_weight
        self.tactical_depth = tactical_depth
        self.max_depth = max_depth
        self.rng = random.Random(seed)
        self.nodes = 0
        self.evaluations = {}

    def _evaluate(self, state):
        result = self.evaluations.get(state)
        if result is None:
            result = self.evaluator(state)
            self.evaluations[state] = result
        return result

    def _value(self, state):
        if state.terminal:
            return state.result
        h = strategic_value(state)
        if self.evaluator is None or self.neural_weight == 0:
            return h
        _, v = self._evaluate(state)
        return (1 - self.neural_weight) * h + self.neural_weight * v

    def _tactics(self, state, depth):
        if state.terminal:
            return state.result
        if depth == 0:
            return strategic_value(state)
        # No imagined food is treated as certain during the short tactical
        # bootstrap. Existing food is eaten normally; MCTS samples actual rules.
        plain = State(state.snakes, state.food, state.turn, Rules(0, 0))
        a0 = [a for a, good in enumerate(action_mask(state, 0)) if good]
        a1 = [a for a, good in enumerate(action_mask(state, 1)) if good]
        values = [[self._tactics(step(plain, (a, b), self.rng), depth - 1)
                   for b in a1] for a in a0]
        # Conservative pure maximin for inner bootstrap; the actual root game
        # is solved for mixed actions and MCTS refines these estimates.
        return (max(min(row) for row in values) + min(max(col) for col in zip(*values))) / 2

    def _node(self, state, root=False):
        actions = tuple([a for a, good in enumerate(action_mask(state, i)) if good]
                        for i in range(2))
        successors = {(a, b): step(state, (a, b), self.rng)
                      for a in actions[0] for b in actions[1]}
        if root:
            # Never gamble on an avoidable immediate death. This is a disclosed
            # tactical survival constraint, not a property of matrix equilibria.
            safe0 = [a for a in actions[0] if all(successors[a, b].snakes[0].alive for b in actions[1])]
            safe1 = [b for b in actions[1] if all(successors[a, b].snakes[1].alive for a in actions[0])]
            actions = (safe0 or actions[0], safe1 or actions[1])
        initial = np.empty((len(actions[0]), len(actions[1])))
        for ai, a in enumerate(actions[0]):
            for bi, b in enumerate(actions[1]):
                successor = successors[a, b]
                initial[ai, bi] = self._tactics(successor, self._root_depth - 1 if root else 0)
        priors = np.full((2, 4), 0.25)
        if self.evaluator is not None:
            priors, _ = self._evaluate(state)
        self.nodes += 1
        return MatrixNode(state, actions, initial, np.asarray(priors).copy(),
                          np.zeros_like(initial), np.zeros_like(initial))

    def _matrix(self, node):
        # Preserve exact immediate terminal results even when evaluating few
        # samples. Bootstrap is a four-pseudocount prior, not a fake visit.
        return (4 * node.initial + node.sums) / (4 + node.counts)

    def _select(self, node):
        n = node.counts
        matrix = self._matrix(node)
        # Decoupled UCB selects both moves on pre-turn information. Joint action
        # values are marginalized over the opponent's empirical mixed strategy.
        row_n, col_n = n.sum(1), n.sum(0)
        col_mix = (col_n + 1) / (col_n.sum() + len(col_n))
        row_mix = (row_n + 1) / (row_n.sum() + len(row_n))
        priors0 = node.priors[0, node.actions[0]]
        priors1 = node.priors[1, node.actions[1]]
        u = math.sqrt(n.sum() + 1)
        qs0 = matrix @ col_mix + 0.8 * priors0 * u / (row_n + 1)
        qs1 = -row_mix @ matrix + 0.8 * priors1 * u / (col_n + 1)
        ai = self.rng.choice(np.flatnonzero(np.isclose(qs0, qs0.max())).tolist())
        bi = self.rng.choice(np.flatnonzero(np.isclose(qs1, qs1.max())).tolist())
        return ai, bi

    def run(self, state, *, noise=False, deadline=None):
        if state.terminal:
            raise ValueError("Cannot search a terminal state")
        self.nodes = 0
        if len(self.evaluations) > 4096:
            self.evaluations.clear()
        self._root_depth = self.tactical_depth
        if deadline is not None and deadline - time.perf_counter() < 0.025:
            self._root_depth = 1
        root = self._node(state, root=True)
        if noise:
            nrng = np.random.default_rng(self.rng.getrandbits(64))
            for i in range(2):
                legal = root.actions[i]
                root.priors[i, legal] = (0.8 * root.priors[i, legal]
                                          + 0.2 * nrng.dirichlet(np.full(len(legal), 0.3)))
        done = 0
        for _ in range(self.simulations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            node, path = root, []
            for _depth in range(self.max_depth):
                ai, bi = self._select(node)
                path.append((node, ai, bi))
                key = ai, bi
                outcomes = node.children.setdefault(key, [])
                cap = max(1, math.ceil(math.sqrt(node.counts[ai, bi] + 1)))
                if len(outcomes) < cap:
                    successor = step(node.state, (node.actions[0][ai], node.actions[1][bi]), self.rng)
                    child = None if successor.terminal else self._node(successor)
                    outcomes.append((successor, child))
                    value = self._value(successor)
                    break
                successor, child = self.rng.choice(outcomes)
                if successor.terminal:
                    value = successor.result
                    break
                node = child
            else:
                value = self._value(node.state)
            for parent, ai, bi in path:
                parent.counts[ai, bi] += 1
                parent.sums[ai, bi] += value
            done += 1
        q = self._matrix(root)
        p0, p1, _ = solve_game(q, root.priors[0, root.actions[0]], root.priors[1, root.actions[1]])
        policies = np.zeros((2, 4))
        policies[0, root.actions[0]] = p0
        policies[1, root.actions[1]] = p1
        # Actual exploration counts are separate from the matrix policy target.
        visits = np.zeros((2, 4), dtype=np.int64)
        visits[0, root.actions[0]] = root.counts.sum(1).astype(int)
        visits[1, root.actions[1]] = root.counts.sum(0).astype(int)
        return SearchResult(policies, visits, done)
