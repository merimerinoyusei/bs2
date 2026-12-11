from __future__ import annotations

import numpy as np

from .game import SIZE, State

CHANNELS = 13
# For each snake: head, occupied body, segment index, tail, health, length.
# Food is shared. Perspective always places the acting snake first.


def encode(state: State, player: int) -> np.ndarray:
    out = np.zeros((CHANNELS, SIZE, SIZE), dtype=np.float32)
    for slot, idx in enumerate((player, 1 - player)):
        snake = state.snakes[idx]
        if not snake.alive:
            continue
        base = slot * 6
        x, y = snake.head
        out[base, y, x] = 1
        for j, (x, y) in enumerate(snake.body):
            out[base + 1, y, x] = 1
            out[base + 2, y, x] = max(out[base + 2, y, x], (j + 1) / 121)
        x, y = snake.body[-1]
        out[base + 3, y, x] = 1
        out[base + 4].fill(snake.health / 100)
        out[base + 5].fill(len(snake.body) / 121)
    for x, y in state.food:
        out[12, y, x] = 1
    return out


def augment(x: np.ndarray, policy: np.ndarray, rotation: int, flip: bool):
    """D4 symmetries, including the y-up action permutation."""
    # np.rot90 on [y,x] arrays maps (dx,dy) to (dy,-dx).
    permutation = np.array([3, 2, 0, 1])
    x = np.rot90(x, rotation, axes=(1, 2))
    p = policy.copy()
    for _ in range(rotation):
        q = np.zeros(4, dtype=np.float32)
        q[permutation] = p
        p = q
    if flip:
        x = x[:, :, ::-1]
        p = p[[0, 1, 3, 2]]
    return x.copy(), p.copy()
