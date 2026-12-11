from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import torch
from torch import nn

from .encoding import CHANNELS, encode
from .game import State, action_mask


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels))

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = 32, blocks: int = 3, head_activation: str = "silu"):
        super().__init__()
        if channels < 4 or channels % 4 or blocks < 0:
            raise ValueError("channels must be a positive multiple of 4; blocks >= 0")
        if head_activation not in ("silu", "relu"):
            raise ValueError("Unknown head activation")
        self.config = {"channels": channels, "blocks": blocks, "head_activation": head_activation}
        activation = nn.SiLU if head_activation == "silu" else nn.ReLU
        self.trunk = nn.Sequential(
            nn.Conv2d(CHANNELS, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels), nn.ReLU(),
            *(ResidualBlock(channels) for _ in range(blocks)))
        self.policy = nn.Sequential(nn.Conv2d(channels, 2, 1), activation(),
                                    nn.Flatten(), nn.Linear(2 * 121, 4))
        self.value = nn.Sequential(nn.Conv2d(channels, 1, 1), activation(),
                                   nn.Flatten(), nn.Linear(121, 64), activation(),
                                   nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        x = self.trunk(x)
        return self.policy(x), self.value(x).squeeze(-1)


def resolve_device(name: str) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


class NeuralEvaluator:
    def __init__(self, model: PolicyValueNet, device: str | torch.device = "cpu"):
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, state: State) -> tuple[np.ndarray, float]:
        batch = torch.from_numpy(np.stack([encode(state, 0), encode(state, 1)])).to(self.device)
        logits, values = self.model(batch)
        mask = torch.tensor([action_mask(state, i) for i in range(2)], device=self.device)
        policies = logits.masked_fill(~mask, -1e9).softmax(-1).cpu().numpy()
        # Both perspectives share weights. Antisymmetrize explicitly, ensuring
        # a single zero-sum value throughout a simultaneous-turn search.
        value = ((values[0] - values[1]) / 2).item()
        return policies.astype(np.float64), value


def save_checkpoint(path: str | Path, model: PolicyValueNet, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": 1, "config": model.config,
                "model": model.state_dict(), **extra}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("format") != 1:
        raise ValueError("Unsupported checkpoint format")
    config = dict(data["config"])
    # Preserve the behavior of old checkpoints; activation is part of the new
    # config and never silently changes an already-trained old model.
    config.setdefault("head_activation", "relu")
    model = PolicyValueNet(**config)
    model.load_state_dict(data["model"])
    return model.to(device), data
