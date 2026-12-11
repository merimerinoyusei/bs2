"""Immutable standard-rules duel state; coordinates use Battlesnake's y-up axes.

Food growth duplicates the tail AFTER movement. A newly eaten food therefore
does not prevent the old tail from vacating its cell on this turn.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import random

SIZE = 11
MOVES = ("up", "down", "left", "right")
DELTAS = ((0, 1), (0, -1), (-1, 0), (1, 0))
Point = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Rules:
    food_spawn_chance: int = 25
    minimum_food: int = 1

    def __post_init__(self):
        if not 0 <= self.food_spawn_chance <= 100 or not 0 <= self.minimum_food <= 121:
            raise ValueError("Invalid standard food settings")


@dataclass(frozen=True, slots=True)
class Snake:
    body: tuple[Point, ...]
    health: int = 100
    alive: bool = True

    @property
    def head(self) -> Point:
        return self.body[0]


@dataclass(frozen=True, slots=True)
class State:
    snakes: tuple[Snake, Snake]
    food: frozenset[Point] = frozenset()
    turn: int = 0
    rules: Rules = Rules()

    @property
    def terminal(self) -> bool:
        return not all(s.alive for s in self.snakes)

    @property
    def result(self) -> float:
        """Zero-sum utility for player 0, not a win probability."""
        if not self.terminal:
            raise ValueError("Nonterminal state has no result")
        return float(int(self.snakes[0].alive) - int(self.snakes[1].alive))


def inside(p: Point) -> bool:
    return 0 <= p[0] < SIZE and 0 <= p[1] < SIZE


def destination(p: Point, action: int) -> Point:
    dx, dy = DELTAS[action]
    return p[0] + dx, p[1] + dy


def _spawn(food: set[Point], snakes: tuple[Snake, Snake], rules: Rules,
           rng: random.Random) -> frozenset[Point]:
    occupied = {p for s in snakes if s.alive for p in s.body} | food
    cells = [(x, y) for y in range(SIZE) for x in range(SIZE)
             if (x, y) not in occupied]
    # Minimum-food refill and random spawning are mutually exclusive.
    count = max(0, rules.minimum_food - len(food))
    if count == 0 and rng.randrange(100) < rules.food_spawn_chance:
        count = 1
    food.update(rng.sample(cells, min(count, len(cells))))
    return frozenset(food)


def step(state: State, actions: tuple[int, int], rng: random.Random) -> State:
    if state.terminal:
        raise ValueError("Cannot move after game over")
    if len(actions) != 2 or any(a not in range(4) for a in actions):
        raise ValueError("Two actions in [0, 3] are required")
    food = set(state.food)
    moved = []
    eaten = set()
    for snake, action in zip(state.snakes, actions):
        head = destination(snake.head, action)
        body = (head,) + snake.body[:-1]
        health = snake.health - 1
        if head in food:
            health = 100
            body += (body[-1],)
            eaten.add(head)
        moved.append(Snake(body, health, health > 0 and inside(head)))
    # Health / bounds eliminations happen before collision checks. Collision
    # eliminations themselves are simultaneous, so a colliding body still counts.
    alive = [s.alive for s in moved]
    for i, snake in enumerate(moved):
        if not snake.alive:
            continue
        other = moved[1 - i]
        if snake.head in snake.body[1:]:
            alive[i] = False
        elif other.alive and snake.head in other.body[1:]:
            alive[i] = False
        elif (other.alive and snake.head == other.head
              and len(snake.body) <= len(other.body)):
            alive[i] = False
    snakes = tuple(replace(s, alive=alive[i]) for i, s in enumerate(moved))
    food -= eaten
    if all(alive):
        food = _spawn(food, snakes, state.rules, rng)
    return State(snakes, frozenset(food), state.turn + 1, state.rules)


def action_mask(state: State, player: int) -> list[bool]:
    """Exclude only guaranteed self/wall/starvation deaths, not opponent choices.

    Always keep at least one action for states with no escape. Opponent bodies
    are intentionally left to simulation (they may disappear from starvation).
    """
    snake = state.snakes[player]
    mask = []
    for a in range(4):
        p = destination(snake.head, a)
        body = (p,) + snake.body[:-1]
        if p in state.food:
            body += (body[-1],)
        mask.append(inside(p) and p not in body[1:]
                    and (snake.health > 1 or p in state.food))
    return mask if any(mask) else [True] * 4


def initial_state(rng: random.Random, rules: Rules = Rules()) -> State:
    """Training distribution: random two distinct standard-style edge starts.

    This is not a byte-for-byte clone of an official map initializer. Movement
    and collision rules are standard; starts cover corners and edge midpoints.
    """
    starts = [(x, y) for x in (1, 5, 9) for y in (1, 5, 9) if (x, y) != (5, 5)]
    a, b = rng.sample(starts, 2)
    snakes = (Snake((a,) * 3), Snake((b,) * 3))
    food = {(5, 5)}
    for start in (a, b):
        candidates = [destination(start, k) for k in range(4)]
        candidates = [p for p in candidates if inside(p) and p not in (a, b)]
        food.add(rng.choice(candidates))
    return State(snakes, frozenset(food), rules=rules)


def from_request(data: dict) -> State:
    board = data["board"]
    game = data.get("game", {})
    ruleset = game.get("ruleset", {})
    if board["width"] != SIZE or board["height"] != SIZE:
        raise ValueError("Only 11x11 boards are supported")
    if ruleset.get("name", "standard") != "standard" or board.get("hazards"):
        raise ValueError("Only standard rules without hazards are supported")
    if game.get("map", "standard") != "standard":
        raise ValueError("Only the standard map is supported")
    snakes = board["snakes"]
    own_id = data["you"]["id"]
    if not 1 <= len(snakes) <= 2 or sum(s["id"] == own_id for s in snakes) != 1:
        raise ValueError("Expected your snake and at most one opponent")
    own = next(s for s in snakes if s["id"] == own_id)
    others = [s for s in snakes if s["id"] != own_id]

    def parse(s):
        body = tuple((p["x"], p["y"]) for p in s["body"])
        if not body or any(not inside(p) for p in body):
            raise ValueError("Invalid snake body")
        return Snake(body, s["health"])

    # A lone survivor is a terminal state, never a fabricated active opponent.
    pair = (parse(own), parse(others[0]) if others else Snake(((0, 0),), 0, False))
    settings = ruleset.get("settings", {})
    rules = Rules(settings.get("foodSpawnChance", 25), settings.get("minimumFood", 1))
    food = frozenset((p["x"], p["y"]) for p in board["food"])
    if any(not inside(p) for p in food):
        raise ValueError("Invalid food coordinate")
    return State(pair, food, data["turn"], rules)


def as_dict(state: State) -> dict:
    return {"turn": state.turn, "food": sorted(state.food),
            "snakes": [{"body": s.body, "health": s.health, "alive": s.alive}
                       for s in state.snakes]}
