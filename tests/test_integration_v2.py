from contextlib import redirect_stdout
from io import StringIO
import json
import multiprocessing
import random
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from bs2.curriculum import curriculum_game
from bs2.model import NeuralEvaluator, PolicyValueNet
from bs2.server import make_handler
from test_game import request


class IntegrationTests(unittest.TestCase):
    def test_spawn_worker_matches_serial_episode(self):
        job = (7788, None, 0, 4, "self")
        a = curriculum_game(job)
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            b = pool.map(curriculum_game, [job])[0]
        np.testing.assert_array_equal(a.observations, b.observations)
        np.testing.assert_array_equal(a.policies, b.policies)
        np.testing.assert_array_equal(a.values, b.values)

    def test_real_http_move_with_neural_search(self):
        torch.set_num_threads(1)
        evaluator = NeuralEvaluator(PolicyValueNet(8, 1))
        handler = make_handler(evaluator, simulations=4, budget_ms=100, tactical_depth=2)
        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        except PermissionError as exc:
            self.skipTest(str(exc))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with opener.open(url, timeout=5) as response:
                self.assertEqual(json.load(response)["version"], "0.2.0")
            for path in ("/start", "/move", "/end"):
                req = urllib.request.Request(url + path, json.dumps(request()).encode(),
                                             {"Content-Type": "application/json"})
                with opener.open(req, timeout=5) as response:
                    payload = json.load(response)
                if path == "/move":
                    self.assertIn(payload["move"], ("up", "down", "left", "right"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
