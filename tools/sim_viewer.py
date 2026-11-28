"""Browser viewer for the Reality Check engine: reset any task/seed and jog the arm by hand.

    python3 tools/sim_viewer.py [--engine http://127.0.0.1:8090] [--port 8095]

Open http://127.0.0.1:8095. Shows the three policy cameras, the goal views, the instruction
and proprio. Standard library only. Not part of the submission.
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("sim_viewer.html")


class Handler(BaseHTTPRequestHandler):
    engine = "http://127.0.0.1:8090"

    def log_message(self, fmt, *args):
        return

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _engine(self, method: str, path: str, body: bytes | None = None) -> None:
        req = urllib.request.Request(self.engine + path, data=body, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                self._send(resp.status, resp.read())
        except urllib.error.HTTPError as err:
            self._send(err.code, err.read())
        except OSError as err:
            self._send(502, json.dumps({"error": {"message": f"engine unreachable: {err}"}}).encode())

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/tasks":
            self._engine("GET", "/tasks")
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):  # noqa: N802
        if self.path not in ("/api/reset", "/api/step"):
            self._send(404, b'{"error":"not found"}')
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self._engine("POST", self.path.removeprefix("/api"), body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()
    Handler.engine = args.engine.rstrip("/")
    print(f"sim viewer on http://{args.host}:{args.port} -> engine {Handler.engine}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
