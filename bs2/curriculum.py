"""Parallel curriculum and search-policy distillation, then neural self-play.

Bootstrapping uses a disclosed tactical expert rather than pretending all
knowledge came from scratch. Later rounds guide MCTS with the learned model.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .baseline import HeuristicEvaluator
from .encoding import encode
from .game import initial_state, step, action_mask
from .matrix_search import MatrixMCTS
from .model import NeuralEvaluator, PolicyValueNet, load_checkpoint, resolve_device, save_checkpoint
from .search import choose
from .selfplay import Episode
from .strategy import strategic_value, canonical
from .training import ReplayBuffer, update


def curriculum_game(job):
    seed, model_path, simulations, max_turns, opponent_kind = job
    torch.set_num_threads(1)
    rng = random.Random(seed)
    evaluator = None
    if model_path:
        model, _ = load_checkpoint(model_path)
        evaluator = NeuralEvaluator(model)
    state = initial_state(rng)
    seat = seed % 2
    search = MatrixMCTS(evaluator, simulations, seed=seed + 10000, tactical_depth=2)
    baseline = HeuristicEvaluator()
    observations, policies, players = [], [], []
    for turn in range(max_turns):
        if opponent_kind == "self":
            result = search.run(state, noise=True)
            distributions = result.policies
            for i in range(2):
                observations.append(encode(state, i))
                policies.append(distributions[i])
                players.append(i)
            actions = tuple(choose(distributions[i], rng, 1.0) for i in range(2))
        else:
            result = search.run(canonical(state, seat), noise=True)
            observations.append(encode(state, seat))
            policies.append(result.policies[0])
            players.append(seat)
            actions = [None, None]
            actions[seat] = choose(result.policies[0], rng, 1.0)
            if opponent_kind == "random":
                legal = np.flatnonzero(action_mask(state, 1-seat)).tolist()
                actions[1-seat] = rng.choice(legal)
            else:
                actions[1-seat] = choose(baseline(canonical(state, 1-seat))[0][0], rng)
            actions = tuple(actions)
        state = step(state, actions, rng)
        if state.terminal:
            break
    value = state.result if state.terminal else strategic_value(state)
    targets = np.asarray([value if i == 0 else -value for i in players], dtype=np.float32)
    return Episode(np.asarray(observations, dtype=np.float32),
                   np.asarray(policies, dtype=np.float32), targets,
                   state.turn, not state.terminal, value)


def improve(args):
    if min(args.rounds, args.games, args.steps, args.batch_size, args.workers, args.max_turns) < 1:
        raise ValueError("Training counts must be positive")
    if args.simulations < 0 or args.bootstrap_games < 0:
        raise ValueError("Simulation and bootstrap counts must be nonnegative")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)
    replay = ReplayBuffer(args.replay_capacity)
    bootstrap_replay = getattr(args, "bootstrap_replay", None)
    if bootstrap_replay and not args.resume:
        replay.load(bootstrap_replay)
    start = 0
    if args.resume:
        model, saved = load_checkpoint(args.resume, device)
        if saved.get("curriculum_format") != 1:
            raise ValueError("Use an improve checkpoint for --resume; --init accepts older weights")
        replay.load(Path(args.resume).resolve().parent / saved["replay_file"])
        rng.bit_generator.state = json.loads(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        start = saved["iteration"]
    else:
        if (out / "latest.pt").exists():
            raise ValueError("Use --resume or a fresh output directory")
        model = load_checkpoint(args.init, device)[0] if args.init else PolicyValueNet(args.channels, args.blocks).to(device)
        if model.config.get("head_activation") == "relu":
            # Explicit migration for training, while normal checkpoint loading
            # remains bit-compatible with v1 inference.
            model.policy[1] = torch.nn.SiLU()
            model.value[1] = torch.nn.SiLU()
            model.value[4] = torch.nn.SiLU()
            model.config["head_activation"] = "silu"
        saved = {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
    if (out / f"iteration_{start+1:06d}.pt").exists():
        raise ValueError("Next checkpoint already exists")
    save_checkpoint(out / "actor.pt", model)
    total_games = saved.get("total_games", 0)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for iteration in range(start + 1, start + args.rounds + 1):
            started = time.perf_counter()
            boot = iteration == 1 and not args.resume
            count = args.bootstrap_games if boot else args.games
            if boot and bootstrap_replay:
                count = 0
            elif count == 0:
                count = args.games
                boot = False
            jobs = []
            for k in range(count):
                opponent = ("self", "heuristic", "self", "random", "self")[k % 5]
                seed = args.seed + iteration * 100000 + k
                jobs.append((seed, None if boot else str(out / "actor.pt"),
                             0 if boot else args.simulations, args.max_turns, opponent))
            truncated, turns, outcomes = 0, 0, [0, 0, 0]
            # map yields results in job order so worker scheduling does not
            # change the replay order or minibatch RNG stream.
            for game, episode in enumerate(pool.map(curriculum_game, jobs), 1):
                replay.add(episode)
                turns += episode.turns
                truncated += episode.truncated
                if not episode.truncated:
                    outcomes[int(episode.result) + 1] += 1
                if game % 8 == 0 or game == count:
                    print(json.dumps({"iteration": iteration, "phase": "expert-bootstrap" if boot else "neural-selfplay",
                                      "games": game, "total": count, "samples": len(replay.samples)}), flush=True)
            total_games += count
            losses = update(model, optimizer, replay, rng, steps=args.steps,
                            batch_size=args.batch_size, device=device)
            replay_file = f"replay_{iteration:06d}.npz"
            replay.save(out / replay_file)
            extra = dict(curriculum_format=1, iteration=iteration, total_games=total_games,
                         optimizer=optimizer.state_dict(), replay_file=replay_file,
                         numpy_rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                         search={"engine": "matrix", "tactical_depth": 2,
                                 "simulations": 16, "neural_weight": 0.2},
                         training_args=vars(args))
            save_checkpoint(out / f"iteration_{iteration:06d}.pt", model, **extra)
            save_checkpoint(out / "latest.pt", model, **extra)
            save_checkpoint(out / "actor.pt", model)
            metrics = dict(iteration=iteration, total_games=total_games, games=count,
                           phase="expert-bootstrap" if boot else "neural-selfplay", turns=turns,
                           truncated=truncated, outcomes_p0=outcomes, samples=len(replay.samples),
                           seconds=round(time.perf_counter()-started, 3), **losses)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
