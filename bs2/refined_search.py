"""Experimental improvements; the v2 MatrixMCTS remains frozen as a control.

The important change is backing up a child's one-turn game value, rather than
only its static position value. This exposes forced tactical outcomes to parent
edges without waiting for random sampling to traverse the decisive joint move.
"""
from __future__ import annotations

import random
import numpy as np

from .game import State, Rules, action_mask, step
from .matrix_search import MatrixMCTS, solve_game
from .strategy import strategic_value


class RefinedMCTS(MatrixMCTS):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.node_values = {}
        self.tactical_values = {}
        self.tactical_rng = random.Random(0)

    def _static(self, state):
        return strategic_value(state)

    def _tactics(self, state, depth):
        if state.terminal:
            return state.result
        if depth == 0:
            return self._static(state)
        key = state, depth
        if key in self.tactical_values:
            return self.tactical_values[key]
        plain = State(state.snakes, state.food, state.turn, Rules(0, 0))
        a0 = [a for a, good in enumerate(action_mask(state, 0)) if good]
        a1 = [a for a, good in enumerate(action_mask(state, 1)) if good]
        matrix = np.array([[self._tactics(step(plain, (a, b), self.tactical_rng), depth-1)
                            for b in a1] for a in a0])
        _, _, value = solve_game(matrix)
        self.tactical_values[key] = value
        return value

    def _node(self, state, root=False):
        node = super()._node(state, root=root)
        # A complete joint-action matrix was already evaluated by _node.
        # Reuse it for the leaf backup; no additional network invocation.
        _, _, value = solve_game(node.initial)
        self.node_values[state] = value
        return node

    def _value(self, state):
        if state.terminal:
            return state.result
        value = self.node_values.get(state)
        if value is None:
            value = self._tactics(state, 1)
        if self.evaluator is not None and self.neural_weight:
            _, neural = self._evaluate(state)
            # Terminal tactical values must not be diluted by an uncertain net.
            if abs(value) < 0.999:
                value = (1-self.neural_weight)*value + self.neural_weight*neural
        return float(value)

    def run(self, state, *, noise=False, deadline=None):
        self.node_values.clear()
        self.tactical_values.clear()
        return super().run(state, noise=noise, deadline=deadline)
