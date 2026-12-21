#!/usr/bin/env python3
"""Glimmer engine server: llama.cpp-compatible /completion endpoint (bench_conc.py compatible).

Loads libqglimmer.so (engine + tokenizer C API) via ctypes. One sequence at a time (engine lock);
requests queue. Usage:
  python3 server_glimmer.py --port 12360 --gguf-dir /D/home/wannago/work/models/Muse-Glimmer-1.5-30B-GGUF-unsloth \
      [--lib build_glimmer/libqglimmer.so] [--max-ctx 32768] [--chunk 1024] [--device 0]
"""
import argparse
import ctypes
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

F32 = ctypes.c_float
I32 = ctypes.c_int
U64 = ctypes.c_ulonglong


class Engine:
    def __init__(self, lib_path, gguf_dir, max_ctx, chunk, device, main_gguf=None):
        self.lib = ctypes.CDLL(lib_path)
        # tokenizer
        import glob
        import os
        if main_gguf:
            self.main_gguf = main_gguf
        else:
            cands = [p for p in sorted(glob.glob(os.path.join(gguf_dir, "*.gguf")))
                     if "mmproj" not in os.path.basename(p) and "dflash" not in os.path.basename(p)]
            if len(cands) != 1:
                raise SystemExit(f"expected exactly one main GGUF in {gguf_dir}, got {cands}")
            self.main_gguf = cands[0]
        self.tok = self.lib.glimmer_tok_create(self.main_gguf.encode())
        if not self.tok:
            raise SystemExit("tokenizer load failed")
        # engine
        dev = f"{device}"
        self.lib.glimmer_create2.restype = ctypes.c_void_p
        self.lib.glimmer_create2.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        self.eng = self.lib.glimmer_create2(gguf_dir.encode(), dev.encode(), max_ctx, chunk, self.main_gguf.encode())
        if not self.eng and main_gguf:
            raise SystemExit(f"engine create failed for {main_gguf}")
        if not self.eng:
            raise SystemExit("engine create failed")
        self.lock = threading.Lock()
        self.tok_lock = threading.Lock()

    def encode(self, text):
        with self.tok_lock:
            buf = (I32 * (len(text.encode()) + 64))()
            n = self.lib.glimmer_tok_encode(self.tok, text.encode(), len(text.encode()), buf, len(buf))
            if n < 0:
                raise RuntimeError("encode failed")
            return [buf[i] for i in range(n)]

    def decode(self, toks):
        with self.tok_lock:
            arr = (I32 * len(toks))(*toks)
            buf = ctypes.create_string_buffer(len(toks) * 8 + 64)
            n = self.lib.glimmer_tok_decode(self.tok, arr, len(toks), buf, len(buf))
            return buf.raw[:n].decode("utf-8", "replace") if n > 0 else ""

    def generate(self, prompt, n_predict, temp, top_p, top_k):
        ids = self.encode(prompt)
        with self.lock:
            self.lib.glimmer_reset(self.eng)
            self.lib.glimmer_set_sampling(self.eng, F32(temp), F32(top_p), I32(top_k), F32(0.0), U64(1234))
            t0 = time.time()
            first = self.lib.glimmer_prefill(self.eng, (I32 * len(ids))(*ids), len(ids))
            t1 = time.time()
            if first < 0:
                raise RuntimeError("prefill failed (no room)")
            gen = [first]
            while len(gen) < n_predict:
                t = self.lib.glimmer_decode(self.eng, gen[-1])
                if t < 0:
                    break
                gen.append(t)
            t2 = time.time()
            text = self.decode(gen)
            return {
                "prompt_n": len(ids),
                "prompt_ms": (t1 - t0) * 1000,
                "predicted_n": len(gen) - 1,
                "predicted_ms": (t2 - t1) * 1000,
                "content": text,
                "tokens": gen,
            }


class Handler(BaseHTTPRequestHandler):
    engine: Engine = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/"):
            self._send({"status": "ok"})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if self.path not in ("/completion", "/v1/completions"):
            self._send({"error": "not found"}, 404)
            return
        ln = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(ln) or b"{}")
        except Exception:
            self._send({"error": "bad json"}, 400)
            return
        prompt = req.get("prompt", "")
        n_predict = int(req.get("n_predict", 128))
        temp = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 1.0))
        top_k = int(req.get("top_k", -1))
        try:
            r = self.engine.generate(prompt, n_predict, temp, top_p, top_k)
        except Exception as e:
            self._send({"error": str(e)}, 500)
            return
        self._send({
            "model": "glimmer",
            "content": r["content"],
            "stop": False,
            "tokens": r["tokens"],
            "timings": {
                "prompt_n": r["prompt_n"],
                "prompt_ms": r["prompt_ms"],
                "prompt_per_token_ms": r["prompt_ms"] / max(1, r["prompt_n"]),
                "prompt_per_second": r["prompt_n"] / max(1e-9, r["prompt_ms"] / 1000),
                "predicted_n": r["predicted_n"],
                "predicted_ms": r["predicted_ms"],
                "predicted_per_token_ms": r["predicted_ms"] / max(1, r["predicted_n"]),
                "predicted_per_second": r["predicted_n"] / max(1e-9, r["predicted_ms"] / 1000),
            },
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12360)
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--lib", default="build_glimmer/libqglimmer.so")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--main", default=None, help="explicit main model GGUF path")
    args = ap.parse_args()
    Handler.engine = Engine(args.lib, args.gguf_dir, args.max_ctx, args.chunk, args.device, args.main)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"glimmer server on :{args.port} (model {Handler.engine.main_gguf})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()