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
    "qwen4": {
        "repo": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        "files": [
            "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
            "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
        "alias": "qwen4-35b-a3b-uncensored",
        "extra": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
    },
    "glimmer": {
        "repo": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        "files": ["Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"],
        "alias": "muse-glimmer-1.5-30b-uncensored",
        "extra": ["--no-mmproj"],
    },
}
MODEL = MODELS.get(os.environ.get("MODEL", "qwen4"), MODELS["qwen4"])
LOCAL_DIR = os.environ.get("LOCAL_MODEL_DIR", "/local-models")


def find_cached(repo, filename):
    import glob
    hf_home = os.environ.get("HF_HOME", "/workspace/.cache/huggingface")
    pattern = os.path.join(
        hf_home, "hub", "models--" + repo.replace("/", "--"),
        "snapshots", "*", filename)
    hits = glob.glob(pattern)
    return hits[0] if hits else None


def prepare_local_model():
    """Copy model files from the (slow FUSE) global volume to local disk.

    Returns the local path of the first file, or None if not cached yet
    (then llama-server downloads via -hf into the global volume cache,
    and the next restart will copy it locally)."""
    import shutil
    import time
    os.makedirs(LOCAL_DIR, exist_ok=True)
    for filename in MODEL["files"]:
        local = os.path.join(LOCAL_DIR, filename)
        if os.path.exists(local) and os.path.getsize(local) > 0:
            continue
        cached = find_cached(MODEL["repo"], filename)
        if not cached or os.path.getsize(cached) < 1_000_000_000:
            print(f"cache missing/empty, downloading {filename} to local disk...",
                  flush=True)
            import time as _time
            import urllib.request
            url = (f"https://huggingface.co/{MODEL['repo']}"
                   f"/resolve/main/{filename}")
            start = _time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "llama-proxy"})
            with urllib.request.urlopen(req) as resp, \
                    open(local + ".part", "wb") as dst:
                shutil.copyfileobj(resp, dst, length=8 * 1024 * 1024)
            os.rename(local + ".part", local)
            print(f"downloaded {filename}: "
                  f"{os.path.getsize(local) / 1e9:.1f}GB in "
                  f"{_time.time() - start:.0f}s", flush=True)
            continue
        print(f"copying {filename} to local disk...", flush=True)
        start = time.time()
        with open(cached, "rb") as src, open(local + ".part", "wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        os.rename(local + ".part", local)
        size_gb = os.path.getsize(local) / 1e9
        print(f"copied {filename}: {size_gb:.1f}GB in "
              f"{time.time() - start:.0f}s", flush=True)
    return os.path.join(LOCAL_DIR, MODEL["files"][0])


def build_llama_args():
    local_model = prepare_local_model()
    if local_model:
        source = ["-m", local_model]
    else:
        source = ["-hf", MODEL["repo"], "-hff", MODEL["files"][0]]
    return [
        "/app/llama-server", *source,
        "--alias", MODEL["alias"], *MODEL["extra"],
        "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
        "-ngl", "999", "-fa", "on", "-c", "196608", "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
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
    server = ThreadingHTTPServer(("0.0.0.0", PROXY_PORT), Handler)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"proxy listening on 0.0.0.0:{PROXY_PORT}", flush=True)
    llama_args = build_llama_args()
    api_key = os.environ.get("LLAMA_API_KEY")
    if api_key:
        llama_args += ["--api-key", api_key]
    proc = subprocess.Popen(llama_args)
    print(f"llama-server pid {proc.pid}", flush=True)
    try:
        proc.wait()
    finally:
        proc.terminate()
