"""Measure the actual HTTP handler on held-out replay positions."""
import argparse
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import random
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from bs2.game import initial_state
from bs2.model import NeuralEvaluator, load_checkpoint
from bs2.server import make_handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--replays", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--requests", type=int, default=40)
    p.add_argument("--simulations",type=int,default=16)
    p.add_argument("--tactical-depth",type=int,choices=(1,2,3),default=2)
    p.add_argument("--budget-ms",type=float,default=300)
    args = p.parse_args()
    torch.set_num_threads(1)
    model, _ = load_checkpoint(args.model)
    evaluator = NeuralEvaluator(model)
    evaluator(initial_state(random.Random(0)))
    handler = make_handler(evaluator, simulations=args.simulations,
                           tactical_depth=args.tactical_depth,budget_ms=args.budget_ms)
    handler.log_message = lambda *_args: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    samples = []
    for path in sorted(Path(args.replays).glob("*.json")):
        data = json.loads(path.read_text())
        live = [frame for frame in data["frames"] if all(s["alive"] for s in frame["snakes"])]
        frame = live[len(live)//2]
        snakes = []
        for i, s in enumerate(frame["snakes"]):
            snakes.append({"id": str(i), "health": s["health"],
                           "body": [{"x": x, "y": y} for x, y in s["body"]]})
        samples.append({"game": {"id": path.stem, "timeout": 500,
                                  "ruleset": {"name": "standard"}},
                        "turn": frame["turn"], "you": snakes[data["candidate_seat"]],
                        "board": {"width": 11, "height": 11, "snakes": snakes,
                                  "food": [{"x": x, "y": y} for x, y in frame["food"]],
                                  "hazards": []}})
    times = []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for payload in samples[:args.requests]:
            request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/move",
                                             json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
            start = time.perf_counter()
            with opener.open(request, timeout=5) as response:
                result = json.load(response)
                assert response.status == 200
                assert result["move"] in ("up", "down", "left", "right")
            times.append((time.perf_counter()-start)*1000)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    report = {"requests": len(times), "valid_responses": len(times), "budget_ms": args.budget_ms,
              "game_timeout_ms": 500, "device": "cpu", "threads": 1,
              "simulations": args.simulations, "tactical_depth": args.tactical_depth,
              "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
              "mean_ms": float(np.mean(times)),
              "p50_ms": float(np.percentile(times, 50)),
              "p95_ms": float(np.percentile(times, 95)), "max_ms": max(times),
              "over_500ms": sum(t > 500 for t in times), "raw_ms": times}
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
