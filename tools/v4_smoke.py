"""Validate a trained checkpoint and its real localhost Battlesnake endpoint."""
import argparse
import json
from pathlib import Path
import random
import threading
import time
import urllib.request

import offline
import numpy as np
import torch
from http.server import ThreadingHTTPServer

from bs2.baseline import HeuristicEvaluator
from bs2.game import initial_state, step
from bs2.model import NeuralEvaluator, load_checkpoint
from bs2.server import make_handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, _ = load_checkpoint(args.model)
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    evaluator = NeuralEvaluator(model)
    heuristic = HeuristicEvaluator()
    rng = random.Random(1600000)
    states = []
    for _ in range(5):
        state = initial_state(rng)
        for turn in range(160):
            if state.terminal:
                break
            if turn % 8 == 0:
                states.append(state)
            policies, _ = heuristic(state)
            moves = tuple(rng.choices(range(4), weights=policies[i])[0] for i in range(2))
            state = step(state, moves, rng)
    for state in states:
        policy, value = evaluator(state)
        assert policy.shape == (2, 4) and np.isfinite(policy).all()
        assert np.allclose(policy.sum(axis=1), 1) and np.isfinite(value) and abs(value) <= 1
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
        evaluator, simulations=48, tactical_depth=3, budget_ms=300))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    timings = []
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            assert json.load(response)["apiversion"] == "1"
        for index, state in enumerate(states[:16]):
            snakes = [{"id": str(i), "health": snake.health,
                       "body": [{"x": x, "y": y} for x, y in snake.body]}
                      for i, snake in enumerate(state.snakes)]
            payload = {"game": {"id": f"v4-smoke-{index}", "timeout": 500,
                                "ruleset": {"name": "standard", "settings": {}}},
                       "turn": state.turn, "you": snakes[0],
                       "board": {"width": 11, "height": 11, "hazards": [],
                                 "snakes": snakes,
                                 "food": [{"x": x, "y": y} for x, y in state.food]}}
            raw = json.dumps(payload).encode()
            for path in (("/start", "/move", "/end") if index == 0 else ("/move",)):
                before = time.perf_counter()
                request = urllib.request.Request(url + path, data=raw,
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.load(response)
                    assert response.status == 200
                if path == "/move":
                    timings.append((time.perf_counter() - before) * 1000)
                    assert result["move"] in ("up", "down", "left", "right")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    report = {"model": args.model, "reachable_states_checked": len(states),
              "move_requests": len(timings), "status": "passed",
              "budget_ms": 300, "requested_timeout_ms": 500,
              "mean_ms": float(np.mean(timings)), "p95_ms": float(np.percentile(timings, 95)),
              "max_ms": float(max(timings)), "over_500ms": sum(t > 500 for t in timings),
              "note": "Windows localhost, while offline evaluation workers were running; soft deadline."}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
