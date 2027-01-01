"""Local interactive Spark demo. Run python3 -m demos.curve from the repo root."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import sys
import webbrowser
from pathlib import Path

from spark import Compiler
from . import fit


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply(Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/fit" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 16384:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            result, image = fit(self.server.compiler, data, self.server.cp, self.server.metal)
        except (TypeError, ValueError, OverflowError, RecursionError):
            return self.send_error(400, "Invalid samples")
        except (RuntimeError, AssertionError):
            return self.send_error(500, "Compilation or verification failed")
        result["binary"] = base64.b64encode(image).decode("ascii")
        self.reply(json.dumps(result, allow_nan=False).encode(), "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open in your browser")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true", help="Use the offline checker only")
    group.add_argument("--gpu", action="store_true", help="Launch on the active CuPy device")
    parser.add_argument("--sm", type=int, choices=(80, 89, 90), help="Offline target (default 89)")
    args = parser.parse_args()
    cp = metal = None
    sm = args.sm or 89
    if args.gpu:
        if args.sm:
            parser.error("--gpu selects the target automatically")
        import cupy as cp
        sm = int(cp.cuda.Device().compute_capability)
        if sm not in (80, 89, 90):
            parser.error("No matching pack for this GPU")
    elif not args.cpu and sys.platform == "darwin" and Path("build/curve.dylib").exists():
        from .metal import Metal
        try:
            metal = Metal()
        except (RuntimeError, OSError) as error:
            print(f"Metal unavailable, using CPU verification: {error}", file=sys.stderr)
    with Compiler(f"packs/sm{sm}.pack") as compiler, HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.compiler, server.cp = compiler, cp
        server.metal = metal
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Spark Curve Lab  {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
