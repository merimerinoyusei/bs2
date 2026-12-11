from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np

from .encoding import encode
from .game import initial_state, step
from .search import MCTS, choose


@dataclass
class Episode:
    observations: np.ndarray
    policies: np.ndarray
    values: np.ndarray
    turns: int
    truncated: bool
    result: float


def play_episode(evaluator, rng: random.Random, *, simulations=96,
                 max_turns=500, temperature_turns=20) -> Episode:
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    state = initial_state(rng)
    # The environment RNG is never used by search: future food is unknown.
    search = MCTS(evaluator, simulations, seed=rng.getrandbits(64))
    observations, policies = [], []
    for turn in range(max_turns):
        result = search.run(state, noise=True)
        for player in range(2):
            observations.append(encode(state, player))
            policies.append(result.policies[player])
        temperature = 1.0 if turn < temperature_turns else 0.25
        actions = tuple(choose(p, rng, temperature) for p in result.policies)
        state = step(state, actions, rng)
        if state.terminal:
            break
    truncated = not state.terminal
    # A time limit is not a genuine draw. Bootstrap from the leaf evaluator,
    # and report the truncation separately in logs.
    value = float(evaluator(state)[1]) if truncated else state.result
    targets = np.tile(np.array([value, -value], dtype=np.float32), len(policies) // 2)
    return Episode(np.asarray(observations, dtype=np.float32),
                   np.asarray(policies, dtype=np.float32), targets,
                   state.turn, truncated, value)
