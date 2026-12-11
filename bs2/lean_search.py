"""Spend the CPU budget on deeper search rather than many tiny CNN calls.

The CNN supplies the root policy. Internal priors come from the already-built
joint-action game; leaves use the disclosed strategic evaluator. This variant
does not use the CNN value head and requires neural_weight=0 explicitly.
"""
import numpy as np

from .matrix_search import MatrixMCTS, solve_game
from .strategy import strategic_value


class LeanMCTS(MatrixMCTS):
    def __init__(self, *args, neural_weight=0, **kwargs):
        if neural_weight != 0:
            raise ValueError('lean search requires --neural-weight 0')
        super().__init__(*args, neural_weight=0, **kwargs)

    def _node(self, state, root=False):
        evaluator = self.evaluator
        self.evaluator = None
        try:
            node = super()._node(state,root=root)
        finally:
            self.evaluator = evaluator
        if root and evaluator is not None:
            node.priors = np.asarray(self._evaluate(state)[0]).copy()
        elif not root:
            p,q,_ = solve_game(node.initial)
            node.priors = np.zeros((2,4))
            node.priors[0,node.actions[0]] = 0.8*p+0.2/len(p)
            node.priors[1,node.actions[1]] = 0.8*q+0.2/len(q)
        return node

    def _value(self, state):
        return state.result if state.terminal else strategic_value(state)
