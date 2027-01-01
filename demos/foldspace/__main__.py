"""Local live compiler for Foldspace. Bind only to the loopback interface."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

import spark
from . import PRESETS, build

ROOT = Path(__file__).parent


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime="application/json"):
        body = (json.dumps(data) if mime == "application/json" else data).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            page = (ROOT / "index.html").read_text()
            page = page.replace("/*SHADER*/", (ROOT / "world.glsl").read_text())
            self.send(page.replace("/*PRESETS*/", json.dumps(PRESETS)), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/compile" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            info, binary = build(self.server.compiler, body)
        except (ValueError, TypeError, OverflowError):
            return self.send_error(400)
        self.send(dict(info, binary=base64.b64encode(binary).decode("ascii")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with spark.Compiler("packs/sm89.pack") as compiler, ThreadingHTTPServer(
        ("127.0.0.1", args.port), Handler
    ) as server:
        server.compiler = compiler
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
