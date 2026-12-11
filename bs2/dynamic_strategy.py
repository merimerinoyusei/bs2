"""A soft, release-aware territory estimate; never a collision safety proof."""
from functools import lru_cache
import math

from .game import State
from .strategy import FULL, bit, expand, strategic_value
from .merged_search import MergedMCTS


def released_distances(start, snakes):
    releases = {}
    for snake in snakes:
        n = len(snake.body)
        for j, point in enumerate(snake.body):
            key = bit(point)
            releases[key] = max(releases.get(key, 0), n-j)
    by_turn = {}
    blocked = 0
    for cell, turn in releases.items():
        blocked |= cell
        by_turn[turn] = by_turn.get(turn, 0) | cell
    frontier = bit(start)
    seen = frontier
    layers = [frontier]
    for turn in range(1, 40):
        blocked &= ~by_turn.get(turn, 0)
        frontier = expand(frontier) & (FULL ^ blocked) & ~seen
        if not frontier:
            break
        seen |= frontier
        layers.append(frontier)
    return layers, seen


@lru_cache(maxsize=20000)
def dynamic_value(state: State):
    if state.terminal:
        return state.result
    layers = [released_distances(s.head, state.snakes) for s in state.snakes]
    lengths = [len(s.body) for s in state.snakes]
    territory = [0, 0]
    seen = [0, 0]
    for t in range(max(len(x[0]) for x in layers)):
        a, b = [layers[i][0][t] if t < len(layers[i][0]) else 0 for i in range(2)]
        territory[0] += (a & ~seen[1] & ~b).bit_count()
        territory[1] += (b & ~seen[0] & ~a).bit_count()
        ties = (a & b).bit_count()
        if lengths[0] != lengths[1]:
            territory[0 if lengths[0] > lengths[1] else 1] += ties
        seen[0] |= a
        seen[1] |= b
    food = 0
    for p in state.food:
        food |= bit(p)
    scores = []
    for i, snake in enumerate(state.snakes):
        area = layers[i][1].bit_count()
        distance = next((d for d, mask in enumerate(layers[i][0]) if mask & food), 121)
        trap = max(0, lengths[i]+2-area)/max(3, lengths[i])
        hunger = max(0, distance+3-snake.health)/12
        cost = min(distance,40)*(0.012+max(0,55-snake.health)/500)
        if distance == 121:
            cost = max(0,40-snake.health)/22
        scores.append(territory[i]*0.022 + min(area,lengths[i]+12)*0.012
                      + math.log1p(lengths[i])*0.85 - 2.8*trap
                      - 1.8*hunger-cost+snake.health*0.0015)
    dynamic = math.tanh((scores[0]-scores[1])*0.7)*0.95
    # Future body paths, food growth and waiting cycles are uncertain. Use the
    # release model only as a minority heuristic, retaining the static signal.
    return 0.75*strategic_value(state)+0.25*dynamic


class DynamicMCTS(MergedMCTS):
    def _static(self, state):
        return dynamic_value(state)
