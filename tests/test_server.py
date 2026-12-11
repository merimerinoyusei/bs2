from io import BytesIO
import json
import unittest

import numpy as np

from bs2.server import make_handler
from test_game import request


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def uniform(_):
            return np.full((2, 4), 0.25), 0.0
        cls.handler = make_handler(uniform, simulations=4)

    def call(self, path, data=None):
        # Exercise real HTTP parsing/serialization without opening sockets.
        # This also runs in environments which prohibit loopback connections.
        body = b"" if data is None else json.dumps(data).encode()
        method = "GET" if data is None else "POST"
        raw = (f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n".encode()
               + body)
        output = BytesIO()

        class MemorySocket:
            def makefile(self, *_args, **_kwargs):
                return BytesIO(raw)

            def sendall(self, data):
                output.write(data)

        self.handler(MemorySocket(), ("127.0.0.1", 0), None)
        headers, payload = output.getvalue().split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), json.loads(payload)

    def test_battlesnake_lifecycle(self):
        self.assertEqual(self.call("/")[1]["apiversion"], "1")
        self.assertEqual(self.call("/start", request()), (200, {}))
        status, data = self.call("/move", request())
        self.assertEqual(status, 200)
        self.assertIn(data["move"], ("up", "down", "left", "right"))
        self.assertEqual(self.call("/end", request()), (200, {}))

    def test_invalid_board_rejected(self):
        data = request()
        data["board"]["width"] = 7
        self.assertEqual(self.call("/move", data)[0], 400)
