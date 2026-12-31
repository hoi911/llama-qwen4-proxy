#!/usr/bin/env python3
"""Thin proxy for RunPod Load Balancing health checks.

RunPod polls GET /ping on PORT_HEALTH and expects 200 (ready) or
204 (initializing). llama-server only serves /health, so this proxy
answers /ping based on llama-server's /health and forwards every
other request (including SSE streaming) to llama-server unchanged.
"""
import http.client
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8081"))
PROXY_PORT = int(os.environ.get("PORT", "8080"))

MODELS = {
    "qwen4": [
        "-hf", "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        "-hff", "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
        "--alias", "qwen4-35b-a3b-uncensored",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
    ],
    "glimmer": [
        "-hf", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        "-hff", "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
        "--alias", "muse-glimmer-1.5-30b-uncensored",
        "--no-mmproj",
    ],
}

LLAMA_ARGS = [
    "/app/llama-server",
    *MODELS.get(os.environ.get("MODEL", "qwen4"), MODELS["qwen4"]),
    "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
    "-ngl", "999", "-fa", "on", "-c", "196608", "-np", "1",
    "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmap",
    "--jinja", "--reasoning-format", "deepseek",
]


def llama_ready() -> bool:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=2)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status == 200
    except OSError:
        return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep logs clean
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _handle(self):
        if self.path == "/ping":
            code = 200 if llama_ready() else 204
            body = b"ok" if code == 200 else b"initializing"
            self.send_response(code)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection")}
        conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=1800)
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError:
            payload = b'{"error":"llama-server not ready"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        conn.close()

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_DELETE = _handle
    do_PATCH = _handle


if __name__ == "__main__":
    if os.environ.get("FORCE_REDOWNLOAD") == "1":
        import glob
        import shutil
        for path in glob.glob(os.path.expanduser(
                "~/.cache/huggingface/hub/models--OS-Software*")) + glob.glob(
                "/workspace/.cache/huggingface/hub/models--OS-Software*"):
            print(f"FORCE_REDOWNLOAD: removing {path}", flush=True)
            shutil.rmtree(path, ignore_errors=True)
    api_key = os.environ.get("LLAMA_API_KEY")
    if api_key:
        LLAMA_ARGS += ["--api-key", api_key]
    proc = subprocess.Popen(LLAMA_ARGS)
    server = ThreadingHTTPServer(("0.0.0.0", PROXY_PORT), Handler)
    print(f"proxy listening on 0.0.0.0:{PROXY_PORT}, llama-server pid {proc.pid}",
          flush=True)
    try:
        server.serve_forever()
    finally:
        proc.terminate()
