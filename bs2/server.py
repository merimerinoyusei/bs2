from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
import threading
import time

import numpy as np
import torch

from .baseline import HeuristicEvaluator
from .game import MOVES, action_mask, from_request, initial_state
from .model import NeuralEvaluator, load_checkpoint, resolve_device
from .search import MCTS, choose
from .matrix_search import MatrixMCTS


def make_handler(evaluator, *, simulations=16, budget_ms=300, engine="matrix",
                 tactical_depth=2, neural_weight=0.2):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/":
                self.respond(404, {"error": "not found"})
                return
            self.respond(200, {"apiversion": "1", "author": "bs2",
                               "color": "#5865F2", "head": "default", "tail": "default",
                               "version": "0.2.0"})

        def do_POST(self):
            started = time.perf_counter()
            if self.path not in ("/start", "/move", "/end"):
                self.respond(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                if self.path == "/end":
                    self.respond(200, {})
                    return
                state = from_request(data)
                if self.path == "/start":
                    self.respond(200, {})
                    return
                timeout = float(data.get("game", {}).get("timeout", 500))
                if not np.isfinite(timeout) or timeout <= 0:
                    raise ValueError("Invalid game timeout")
                budget = min(budget_ms, max(1, timeout - 75)) / 1000
                deadline = started + budget
                seed_text = str(data.get("game", {}).get("id", "")) + ":" + str(state.turn)
                seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "big")
                rng = random.Random(seed)
                # Fallback is cheap and available even when another request
                # consumes the entire budget. No stale cross-game tree state.
                legal = np.flatnonzero(action_mask(state, 0))
                move = int(rng.choice(legal))
                if not state.terminal and lock.acquire(timeout=max(0, deadline - time.perf_counter())):
                    try:
                        if time.perf_counter() < deadline:
                            if engine == "legacy":
                                search = MCTS(evaluator, max(1, simulations), seed=seed)
                            else:
                                search = MatrixMCTS(evaluator, simulations, seed=seed,
                                                    tactical_depth=tactical_depth,
                                                    neural_weight=neural_weight)
                            result = search.run(state, deadline=deadline)
                            move = choose(result.policies[0], rng, 1 if engine == "matrix" else 0)
                    finally:
                        lock.release()
                self.respond(200, {"move": MOVES[move]})
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self.respond(400, {"error": str(exc)})
            except Exception:
                # Unexpected inference failures must be visible to operators.
                import traceback
                traceback.print_exc()
                self.respond(500, {"error": "inference failed"})

    return Handler


def serve(args):
    if args.simulations < 0 or args.budget_ms <= 0 or args.threads < 1:
        raise ValueError("simulations, budget-ms and threads must be positive")
    torch.set_num_threads(args.threads)
    if args.model:
        model, _ = load_checkpoint(args.model, resolve_device(args.device))
        evaluator = NeuralEvaluator(model, resolve_device(args.device))
    else:
        evaluator = None if args.engine == "matrix" else HeuristicEvaluator()
    if evaluator:
        evaluator(initial_state(random.Random(0)))  # warm up before serving
    server = ThreadingHTTPServer((args.host, args.port), make_handler(
        evaluator, simulations=args.simulations, budget_ms=args.budget_ms,
        engine=args.engine, tactical_depth=args.tactical_depth, neural_weight=args.neural_weight))
    server.daemon_threads = True
    print(f"Battlesnake server: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
