"""Share duplicate chance outcomes without changing their empirical mass."""
from __future__ import annotations

import math
import time
import numpy as np

from .game import step
from .matrix_search import solve_game
from .refined_search import RefinedMCTS
from .search import SearchResult


class MergedMCTS(RefinedMCTS):
    def _node(self, state, root=False):
        existing = self.state_nodes.get(state)
        if existing is not None:
            return existing
        node = super()._node(state, root=root)
        self.state_nodes[state] = node
        return node

    def run(self, state, *, noise=False, deadline=None):
        if state.terminal:
            raise ValueError("Cannot search a terminal state")
        self.state_nodes = {}
        self.node_values.clear()
        self.tactical_values.clear()
        self.nodes = 0
        if len(self.evaluations) > 4096:
            self.evaluations.clear()
        self._root_depth = self.tactical_depth
        if deadline is not None and deadline-time.perf_counter() < 0.025:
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
                outcomes = node.children.setdefault((ai, bi), [])
                cap = max(1, math.ceil(math.sqrt(node.counts[ai, bi]+1)))
                if len(outcomes) < cap:
                    successor = step(node.state, (node.actions[0][ai], node.actions[1][bi]), self.rng)
                    existed = successor in self.state_nodes
                    child = None if successor.terminal else self._node(successor)
                    # Retain duplicate particles (probability mass) but point
                    # identical states at the SAME child search statistics.
                    outcomes.append((successor, child))
                    if successor.terminal:
                        value = successor.result
                        break
                    if not existed:
                        value = self._value(successor)
                        break
                    node = child
                    continue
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
        p0, p1, _ = solve_game(self._matrix(root), root.priors[0, root.actions[0]],
                               root.priors[1, root.actions[1]])
        policies = np.zeros((2, 4))
        policies[0, root.actions[0]], policies[1, root.actions[1]] = p0, p1
        visits = np.zeros((2, 4), dtype=np.int64)
        visits[0, root.actions[0]] = root.counts.sum(1).astype(int)
        visits[1, root.actions[1]] = root.counts.sum(0).astype(int)
        return SearchResult(policies, visits, done)
