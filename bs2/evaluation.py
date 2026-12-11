from __future__ import annotations

import json
from pathlib import Path
import random
import time
import hashlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from argparse import Namespace
import tempfile
import shutil

import numpy as np
import torch

from .baseline import HeuristicEvaluator
from .game import as_dict, initial_state, step, action_mask
from .model import NeuralEvaluator, load_checkpoint, resolve_device
from .search import MCTS, choose
from .matrix_search import MatrixMCTS
from .strategy import canonical
from .refined_search import RefinedMCTS
from .merged_search import MergedMCTS
from .dynamic_strategy import DynamicMCTS
from .lean_search import LeanMCTS
from .native_eval import NativeMCTS


class Agent:
    def __init__(self, spec, simulations=16, device="cpu", seed=0, *, engine="matrix",
                 tactical_depth=2, neural_weight=0.2):
        self.rng = random.Random(seed)
        self.spec = spec
        self.search = None
        self.evaluator = None
        if spec in ("heuristic", "heuristic-search"):
            self.evaluator = HeuristicEvaluator()
        elif spec not in ("random", "tactical"):
            model, _ = load_checkpoint(spec, device)
            self.evaluator = NeuralEvaluator(model, device)
        if spec not in ("random", "heuristic") and engine != "policy":
            if spec == "heuristic-search" or engine == "legacy":
                self.search = MCTS(self.evaluator, max(1, simulations), seed=seed)
            else:
                search_class = {"refined": RefinedMCTS, "merged": MergedMCTS,
                                "dynamic": DynamicMCTS, "lean": LeanMCTS,
                                "native": NativeMCTS}.get(engine, MatrixMCTS)
                self.search = search_class(self.evaluator, simulations, seed=seed,
                                         tactical_depth=tactical_depth,
                                         neural_weight=neural_weight)
        if engine == "policy" and self.evaluator is None:
            raise ValueError("policy engine requires a neural checkpoint or heuristic evaluator")
        self.engine = engine

    def move(self, state, player):
        # Canonicalize before ANY stochastic search. Both seats use the same
        # action-selection code and random stream roles.
        state = canonical(state, player)
        if self.spec == "random":
            return self.rng.choice(np.flatnonzero(action_mask(state, 0)).tolist())
        policies = (self.search.run(state).policies if self.search
                    else self.evaluator(state)[0])
        temperature = 1 if isinstance(self.search, MatrixMCTS) else 0
        return choose(policies[0], self.rng, temperature)


def _play_game(job):
    args, game = job
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    candidate = Agent(args.model, args.simulations, device, args.seed,
                      engine=getattr(args, "engine", "matrix"),
                      tactical_depth=getattr(args, "tactical_depth", 3),
                      neural_weight=getattr(args, "neural_weight", 0.2))
    opponent_simulations = getattr(args, "opponent_simulations", None)
    opponent_depth = getattr(args, "opponent_tactical_depth", None)
    opponent_weight = getattr(args, "opponent_neural_weight", None)
    opponent = Agent(args.opponent, args.simulations if opponent_simulations is None else opponent_simulations,
                     device, args.seed + 1,
                     engine=getattr(args, "opponent_engine", "matrix"),
                     tactical_depth=getattr(args, "tactical_depth", 2) if opponent_depth is None else opponent_depth,
                     neural_weight=getattr(args, "neural_weight", 0.2) if opponent_weight is None else opponent_weight)
    rng = random.Random(args.seed + game // 2)
    state = initial_state(rng)
    pair_seed = args.seed + game // 2 + 1_000_000
    seat = game % 2
    protocol = getattr(args,"rng_protocol","agent")
    candidate_seed = pair_seed + (100_000*seat if protocol == 'seat' else 0)
    opponent_seed = pair_seed + (100_000*(1-seat) if protocol == 'seat' else 100_000)
    candidate.rng.seed(candidate_seed)
    opponent.rng.seed(opponent_seed)
    if candidate.search:
        candidate.search.rng.seed(candidate_seed + 1)
    if opponent.search:
        opponent.search.rng.seed(opponent_seed + 1)
    agents = (candidate, opponent) if seat == 0 else (opponent, candidate)
    frames = [as_dict(state)] if args.replay else []
    times = []
    for _ in range(args.max_turns):
        actions = []
        for player, agent in enumerate(agents):
            before = time.perf_counter()
            actions.append(agent.move(state, player))
            if player == seat:
                times.append(time.perf_counter() - before)
        state = step(state, tuple(actions), rng)
        if args.replay:
            frames.append(as_dict(state))
        if state.terminal:
            break
    if not state.terminal:
        outcome = "truncated"
    else:
        result = state.result * (1 if seat == 0 else -1)
        outcome = "wins" if result > 0 else "losses" if result < 0 else "draws"
    return {"game": game + 1, "candidate_seat": seat,
            "turns": state.turn, "outcome": outcome}, times, frames


def evaluate(args):
    if args.games < 2 or args.games % 2 or args.max_turns < 1 or args.simulations < 0:
        raise ValueError("Use a positive even --games (>=2), positive max-turns and simulations")
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    workers = getattr(args, "workers", 1)
    if workers < 1 or (workers > 1 and device.type != "cpu"):
        raise ValueError("Parallel evaluation requires --device cpu and positive --workers")
    counts = {"wins": 0, "losses": 0, "draws": 0, "truncated": 0}
    games = []
    candidate_times = []
    started = time.perf_counter()
    # Snapshot exact bytes once, including when another process writes latest.pt.
    with tempfile.TemporaryDirectory(prefix="bs2-eval-") as temporary:
        config = Namespace(**vars(args))
        config.device = str(device)
        snapshots = {}
        for field in ("model", "opponent"):
            spec = getattr(args, field)
            if Path(spec).is_file():
                target = Path(temporary) / f"{field}.pt"
                shutil.copyfile(spec, target)
                setattr(config, field, str(target))
                snapshots[field] = hashlib.sha256(target.read_bytes()).hexdigest()
        context = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with context as pool:
            jobs = [(config, game) for game in range(args.games)]
            results = pool.map(_play_game, jobs) if pool else map(_play_game, jobs)
            for detail, times, frames in results:
                counts[detail["outcome"]] += 1
                games.append(detail)
                candidate_times.extend(times)
                print(json.dumps(detail), flush=True)
                if args.replay:
                    path = Path(args.replay)
                    path.mkdir(parents=True, exist_ok=True)
                    (path / f"game_{detail['game']:04d}.json").write_text(
                        json.dumps({**detail, "frames": frames}), encoding="utf-8")
    finished = args.games - counts["truncated"]
    seats = {}
    for seat in (0, 1):
        seat_games = [g for g in games if g["candidate_seat"] == seat]
        seats[str(seat)] = {key: sum(g["outcome"] == key for g in seat_games)
                           for key in ("wins", "losses", "draws", "truncated")}
    report = {"model": args.model, "opponent": args.opponent, "games": args.games,
              "seed": args.seed, "simulations": args.simulations,
              "rng_protocol": getattr(args,"rng_protocol","agent"),
              "engine": getattr(args, "engine", "matrix"),
              "opponent_engine": getattr(args, "opponent_engine", "matrix"),
              "opponent_simulations": (getattr(args, "opponent_simulations", None)
                                        if getattr(args, "opponent_simulations", None) is not None
                                        else args.simulations),
              "opponent_tactical_depth": (getattr(args, "opponent_tactical_depth", None)
                                            if getattr(args, "opponent_tactical_depth", None) is not None
                                            else getattr(args, "tactical_depth", 2)),
              "opponent_neural_weight": (getattr(args, "opponent_neural_weight", None)
                                          if getattr(args, "opponent_neural_weight", None) is not None
                                          else getattr(args, "neural_weight", 0.2)),
              "tactical_depth": getattr(args, "tactical_depth", 3), "seats": seats,
              "neural_weight": getattr(args, "neural_weight", 0.2),
              "max_turns": args.max_turns, "device": str(device),
              "workers": workers, "model_sha256": snapshots.get("model"),
              "opponent_sha256": snapshots.get("opponent"),
              "decision_ms": dict(zip(("mean", "p50", "p95", "max"),
                                      [float(np.mean(candidate_times)*1000),
                                       *[float(x*1000) for x in np.percentile(candidate_times, [50, 95, 100])]])),
              **counts, "score_finished": ((counts["wins"] + 0.5 * counts["draws"]) / finished
                                            if finished else None),
              "seconds": round(time.perf_counter() - started, 3), "details": games}
    print(json.dumps(report), flush=True)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
