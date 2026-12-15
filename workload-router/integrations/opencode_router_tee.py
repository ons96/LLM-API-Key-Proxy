#!/usr/bin/env python3
"""Opt-in OpenCode adapter for router client-verification feedback (H4/S2).

WHAT THIS IS
------------
A local tee shim (127.0.0.1:8911) that sits between OpenCode and the
workload-router sidecar. For every response it observes the REAL
``X-Router-Attempt-Id`` header (streaming and non-streaming router paths both
set it), binds that attempt to the repo snapshot via
``tools.client_feedback.capture``, then proxies the bytes through unchanged.

Capture requires a clean working tree (``git status --porcelain`` empty) and
``HEAD`` == the capture base. If the tree is dirty, capture is SKIPPED and the
request still proxies (never breaks the model path). Each observation is
logged as one JSON line per attempt to the state dir; a covetest-style
``observed``/``capture-skipped`` event makes the adapter auditable without

WHY A SHIM, NOT A PLUGIN
-------------------------
OpenCode plugin hooks (``chat.params`` / ``chat.headers`` /
``experimental.chat.system.transform`` / ``event``) cannot observe response
headers: ``chat.headers`` only *sets outbound* headers, and the ``event``
hook delivers no response headers either. A header-tee shim is the minimal
in-process way to see the attempt-id the router already issues.

FINISH (the other half of the contract)
---------------------------------------
Automatic header capture is only half of S2. Finishing is deliberately NOT
automatic: it runs the pristine oracle (build + tests in a detached worktree
at the capture base) and POSTs the graded verdict exactly once. Running that
on session-idle would auto-trust arbitrary repos and execute their test
commands. Instead, finishing stays EXPLICIT and manual:

    python3 -m tools.client_feedback finish \\
        --attempt-id <id> --trusted-repo [--post]

That command is the existing, tested CLI (``workload-router/tools/
client_feedback.py``). This adapter only observes and binds; the operator
decides when a repo is trusted enough to grade. See ``docs/client-feedback.md``
in the workload-router repo and ``docs/specs/llm-api-key-proxy-finish.md``.

USAGE
-----
    ROUTER_ORIGIN=http://127.0.0.1:8124 \\
    ROUTER_REPO=/path/to/repo \\
    python3 opencode_router_tee.py [--port 8911]

Default origin: ``http://127.0.0.1:8124`` (the New-API sidecar canary port;
the workload-router upstream can be pointed at the same port or changed via
``ROUTER_ORIGIN``). Point the ``newapi-sidecar`` provider baseURL in
``opencode.stock.json`` at ``http://127.0.0.1:8911/v1`` to route through this
shim. Everything is free/local; no key is read or printed.

State (default ``~/.cache/router-feedback``):
    <attempt-id>.json   receipt written by client_feedback.capture
    observations.jsonl  one line per observed attempt (adapter side)

All writes stay inside the owner-only state dir. The proxy itself never
mutates the repo, never grades, and never POSTs a verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# workload-router repo root, so `tools.client_feedback` imports regardless of cwd.
ROUTE_ROOT = Path(__file__).resolve().parent.parent
if str(ROUTE_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUTE_ROOT))

from tools.client_feedback import capture  # noqa: E402

STATE_DIR = Path(
    os.environ.get("ROUTER_FEEDBACK_STATE_DIR", Path.home() / ".cache" / "router-feedback")
)
ORIGIN = os.environ.get("ROUTER_ORIGIN", "http://127.0.0.1:8124").rstrip("/")
REPO = Path(os.environ.get("ROUTER_REPO", ".")).resolve()
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
}


def _log(event: str, **fields: object) -> None:
    row = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE_DIR / "observations.jsonl").open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def bind(headers: dict[str, str]) -> None:
    """Bind the observed header to the current snapshot. Never raises."""
    attempt = headers.get("x-router-attempt-id")
    if not attempt:
        return
    try:
        identity = capture(headers, REPO, STATE_DIR)
        _log("observed", attempt_id=identity, repo=str(REPO))
    except Exception as exc:  # dirty tree / already bound / bad header: skip, proxy on
        _log("capture-skipped", attempt_id=attempt, repo=str(REPO), reason=type(exc).__name__)


class TeeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # quiet stderr
        pass

    def _proxy(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        req_headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
        req = urllib.request.Request(
            ORIGIN + self.path, data=body, method=self.command, headers=req_headers
        )
        try:
            resp = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as err:
            resp = err
        except Exception as err:  # connection refused etc: surface as 502, never crash
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"tee upstream unavailable: {type(err).__name__}"}).encode())
            return

        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        if "x-router-attempt-id" in resp_headers:
            bind(resp_headers)  # observe BEFORE streaming bytes back

        self.send_response(resp.status)
        for key, value in resp.headers.items():
            if key.lower() not in HOP_HEADERS:
                self.send_header(key, value)
        self.end_headers()

        # Stream through untouched (SSE and plain JSON alike).
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()

    do_GET = _proxy
    do_POST = _proxy
    do_PUT = _proxy
    do_PATCH = _proxy
    do_DELETE = _proxy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8911)
    args = ap.parse_args()
    if not (REPO / ".git").exists():
        print(f"warning: {REPO} has no .git; capture will always skip", file=sys.stderr)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), TeeHandler)
    print(f"router tee listening on 127.0.0.1:{args.port} -> {ORIGIN} (repo {REPO})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
