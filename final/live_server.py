#!/usr/bin/env python3
"""Local server for schema.html with a *live* model behind it.

It does three things:
  1. opens an SSH tunnel to the vLLM server on pop (ssh -L), unless --no-tunnel;
  2. serves the final/ folder, so http://localhost:8765/ opens schema.html;
  3. proxies /api/* to vLLM, so the page can stream a real answer
     (the browser cannot reach pop by itself: no tunnel, and CORS would block it).

Only the standard library is used.

  python3 live_server.py                     # production model on pop:8082 (FP8 + MTP)
  python3 live_server.py --remote-port 8090  # the final config started with serve.sh
  python3 live_server.py --port 9000         # a different local port
Then open http://localhost:8765 and press "Спросить модель" in block «Прототип».
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
UP = ("127.0.0.1", 18082)  # local end of the tunnel


def port_open(host, port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def open_tunnel(host, remote_port):
    if port_open(*UP):
        print(f"tunnel: port {UP[1]} is already open, reusing it")
        return None
    cmd = ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
           "-o", "ServerAliveInterval=30", "-L", f"{UP[0]}:{UP[1]}:127.0.0.1:{remote_port}", host]
    proc = subprocess.Popen(cmd)
    for _ in range(50):
        if port_open(*UP):
            print(f"tunnel: localhost:{UP[1]} -> {host}:127.0.0.1:{remote_port}")
            return proc
        if proc.poll() is not None:
            sys.exit(f"ssh tunnel failed (exit {proc.returncode}). Check `ssh {host}` works.")
        time.sleep(0.2)
    proc.terminate()
    sys.exit("ssh tunnel did not come up in 10 s")


def spec_counters():
    """Speculative-decoding counters from vLLM /metrics (MTP acceptance)."""
    c = http.client.HTTPConnection(*UP, timeout=10)
    c.request("GET", "/metrics")
    text = c.getresponse().read().decode(errors="ignore")
    out = {}
    for key in ("num_accepted_tokens", "num_draft_tokens", "num_drafts"):
        vals = re.findall(rf"^vllm:spec_decode_{key}_total(?:{{[^}}]*}})?\s+([0-9.eE+-]+)$", text, re.M)
        out[key] = sum(float(v) for v in vals)
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.path = "/schema.html"
        if self.path == "/api/models":
            try:
                c = http.client.HTTPConnection(*UP, timeout=10)
                c.request("GET", "/v1/models")
                r = c.getresponse()
                return self._json(r.status, json.loads(r.read()))
            except OSError as e:
                return self._json(502, {"error": f"vLLM недоступен: {e}"})
        if self.path == "/api/spec":
            try:
                return self._json(200, spec_counters())
            except OSError as e:
                return self._json(502, {"error": str(e)})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/chat":
            return self._json(404, {"error": "not found"})
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            c = http.client.HTTPConnection(*UP, timeout=600)
            c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
        except OSError as e:
            return self._json(502, {"error": f"vLLM недоступен: {e}"})
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "text/event-stream"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page stopped reading
        finally:
            c.close()
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765, help="local port for the page (default 8765)")
    ap.add_argument("--host", default="pop", help="ssh host with vLLM (default pop)")
    ap.add_argument("--remote-port", type=int, default=8082, help="vLLM port on that host (default 8082)")
    ap.add_argument("--no-tunnel", action="store_true", help=f"vLLM is already reachable at localhost:{UP[1]}")
    a = ap.parse_args()
    tunnel = None if a.no_tunnel else open_tunnel(a.host, a.remote_port)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"open http://localhost:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
