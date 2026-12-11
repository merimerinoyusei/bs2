"""Handwritten reference opponent and optional search evaluator."""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from .game import State, action_mask, destination, inside


def reachable(start, blocked) -> int:
    seen = {start}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for a in range(4):
            q = destination(p, a)
            if inside(q) and q not in blocked and q not in seen:
                seen.add(q)
                queue.append(q)
    return len(seen)


class HeuristicEvaluator:
    def __call__(self, state: State):
        policies = []
        strengths = []
        for i in range(2):
            snake, other = state.snakes[i], state.snakes[1 - i]
            blocked = set(snake.body[:-1]) | set(other.body[:-1])
            scores = []
            for a in range(4):
                p = destination(snake.head, a)
                if not inside(p):
                    scores.append(-100.0)
                    continue
                space = reachable(p, blocked)
                distance = min((abs(p[0] - f[0]) + abs(p[1] - f[1])
                                for f in state.food), default=0)
                danger = (len(snake.body) <= len(other.body)
                          and abs(p[0] - other.head[0]) + abs(p[1] - other.head[1]) == 1)
                scores.append(space / 20 - distance * (0.05 + (100 - snake.health) / 100)
                              - 8 * danger - 20 * (p in blocked)
                              - 5 * (space < len(snake.body)))
            mask = np.asarray(action_mask(state, i))
            scores = np.asarray(scores)
            scores[~mask] = -1e9
            p = np.exp(np.clip(scores - scores.max(), -60, 0)) * mask
            policies.append(p / p.sum())
            strengths.append(reachable(snake.head, blocked) / 30
                             + len(snake.body) / 5 + snake.health / 100)
        return np.asarray(policies), math.tanh((strengths[0] - strengths[1]) / 3)
