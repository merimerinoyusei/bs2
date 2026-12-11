from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .encoding import augment
from .model import NeuralEvaluator, PolicyValueNet, load_checkpoint, resolve_device, save_checkpoint
from .selfplay import play_episode


class ReplayBuffer:
    def __init__(self, capacity=50000):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.samples = deque(maxlen=capacity)

    def add(self, episode):
        self.samples.extend(zip(episode.observations, episode.policies, episode.values))

    def batch(self, size, rng):
        indices = rng.integers(len(self.samples), size=size)
        # One list conversion per batch avoids deque's repeated linear indexing.
        samples = list(self.samples)
        xs, ps, zs = [], [], []
        for index in indices:
            x, p, z = samples[index]
            x, p = augment(x, p, int(rng.integers(4)), bool(rng.integers(2)))
            xs.append(x)
            ps.append(p)
            zs.append(z)
        return np.stack(xs), np.stack(ps), np.asarray(zs, dtype=np.float32)

    def save(self, path):
        xs, ps, zs = zip(*self.samples)
        np.savez_compressed(path, observations=np.stack(xs), policies=np.stack(ps),
                            values=np.asarray(zs, dtype=np.float32))

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.samples.extend(zip(data["observations"], data["policies"], data["values"]))


def update(model, optimizer, replay, rng, *, steps, batch_size, device):
    model.train()
    sums = np.zeros(3)
    for _ in range(steps):
        x, policy, z = replay.batch(batch_size, rng)
        x, policy, z = [torch.from_numpy(a).to(device) for a in (x, policy, z)]
        logits, value = model(x)
        policy_loss = -(policy * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        value_loss = F.mse_loss(value, z)
        loss = policy_loss + value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        sums += [loss.item(), policy_loss.item(), value_loss.item()]
    model.eval()
    return dict(zip(("loss", "policy_loss", "value_loss"), (sums / steps).tolist()))


def train(args):
    if min(args.iterations, args.games, args.train_steps, args.batch_size,
           args.simulations, args.max_turns, args.threads) < 1 or args.lr <= 0:
        raise ValueError("Training counts, thread count, and learning rate must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    replay = ReplayBuffer(args.replay_capacity)
    start_iteration = 0
    if args.resume:
        model, saved = load_checkpoint(args.resume, device)
        start_iteration = saved["iteration"]
    else:
        if (out / "latest.pt").exists():
            raise ValueError("Output already has latest.pt. Use --resume or a new --output directory")
        model = PolicyValueNet(args.channels, args.blocks).to(device)
        saved = {}
    if (out / f"iteration_{start_iteration + 1:06d}.pt").exists():
        raise ValueError("The next iteration already exists. Resume latest.pt or choose a new --output")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
        replay_path = Path(args.resume).resolve().parent / saved["replay_file"]
        replay.load(replay_path)
        rng.setstate(saved["python_rng"])
        nrng.bit_generator.state = json.loads(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])
    evaluator = NeuralEvaluator(model, device)
    print(json.dumps({"device": str(device), "output": str(out),
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
        started = time.perf_counter()
        stats = {"wins_p0": 0, "wins_p1": 0, "draws": 0, "truncated": 0, "turns": 0}
        for game in range(args.games):
            episode = play_episode(evaluator, rng, simulations=args.simulations,
                                   max_turns=args.max_turns)
            replay.add(episode)
            stats["turns"] += episode.turns
            if episode.truncated:
                stats["truncated"] += 1
            else:
                stats["wins_p0" if episode.result > 0 else
                      "wins_p1" if episode.result < 0 else "draws"] += 1
            print(json.dumps({"iteration": iteration, "game": game + 1,
                              "turns": episode.turns, "truncated": episode.truncated}), flush=True)
        losses = update(model, optimizer, replay, nrng, steps=args.train_steps,
                        batch_size=args.batch_size, device=device)
        replay_file = f"replay_{iteration:06d}.npz"
        replay.save(out / replay_file)
        extra = dict(iteration=iteration, optimizer=optimizer.state_dict(),
                     replay_file=replay_file, python_rng=rng.getstate(),
                     numpy_rng=json.dumps(nrng.bit_generator.state),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                     training_args=vars(args))
        save_checkpoint(out / f"iteration_{iteration:06d}.pt", model, **extra)
        save_checkpoint(out / "latest.pt", model, **extra)
        metrics = {"iteration": iteration, **stats, **losses,
                   "replay_samples": len(replay.samples),
                   "seconds": round(time.perf_counter() - started, 3)}
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
