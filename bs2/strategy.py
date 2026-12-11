"""Fast bitboard territory / hunger evaluation for search bootstrapping.

This is an explicit heuristic aid, not learned knowledge. CNN policy and value
are trained separately and can be benchmarked with --engine neural/legacy.
"""
from __future__ import annotations

import math
from functools import lru_cache

from .game import SIZE, State, action_mask

FULL = (1 << 121) - 1
LEFT = sum(1 << (y * 11) for y in range(11))
RIGHT = LEFT << 10


def bit(point):
    return 1 << (point[1] * 11 + point[0])


def expand(board):
    return (((board & ~RIGHT) << 1) | ((board & ~LEFT) >> 1)
            | (board << 11) | (board >> 11)) & FULL


def distances(start, blocked):
    frontier = bit(start)
    seen = frontier
    layers = [frontier]
    free = FULL ^ blocked
    while frontier:
        frontier = expand(frontier) & free & ~seen
        if not frontier:
            break
        seen |= frontier
        layers.append(frontier)
    return layers, seen


@lru_cache(maxsize=30000)
def strategic_value(state: State) -> float:
    if state.terminal:
        return state.result
    blocked = 0
    for s in state.snakes:
        # A single tail cell vacates, stacked tails remain occupied.
        for p in s.body[:-1]:
            blocked |= bit(p)
    heads = [bit(s.head) for s in state.snakes]
    blocked &= ~(heads[0] | heads[1])
    d0, area0 = distances(state.snakes[0].head, blocked | heads[1])
    d1, area1 = distances(state.snakes[1].head, blocked | heads[0])
    # Voronoi territory: shorter distance owns the square; length breaks ties.
    seen0, seen1, territory = 0, 0, [0.0, 0.0]
    n0, n1 = [len(s.body) for s in state.snakes]
    for t in range(max(len(d0), len(d1))):
        a = d0[t] if t < len(d0) else 0
        b = d1[t] if t < len(d1) else 0
        territory[0] += (a & ~seen1 & ~b).bit_count()
        territory[1] += (b & ~seen0 & ~a).bit_count()
        tie = (a & b).bit_count()
        if n0 != n1:
            territory[0 if n0 > n1 else 1] += tie
        seen0 |= a
        seen1 |= b
    food = 0
    for p in state.food:
        food |= bit(p)
    scores = []
    for i, layers in enumerate((d0, d1)):
        snake = state.snakes[i]
        length = len(snake.body)
        area = (area0 if i == 0 else area1).bit_count()
        distance = next((t for t, layer in enumerate(layers) if layer & food), 121)
        # Space trapped behind a neck matters much more than length alone.
        trap = max(0, length + 2 - area) / max(3, length)
        hunger = max(0, distance + 3 - snake.health) / 12
        food_cost = min(distance, 40) * (0.012 + max(0, 55 - snake.health) / 500)
        if distance == 121:
            food_cost = max(0, 40 - snake.health) / 22
        scores.append(territory[i] * 0.022 + min(area, length + 12) * 0.012
                      + math.log1p(length) * 0.85 - 2.8 * trap
                      - 1.8 * hunger - food_cost + snake.health * 0.0015)
    return math.tanh((scores[0] - scores[1]) * 0.7) * 0.95


def canonical(state: State, player: int) -> State:
    return state if player == 0 else State((state.snakes[1], state.snakes[0]),
                                          state.food, state.turn, state.rules)
