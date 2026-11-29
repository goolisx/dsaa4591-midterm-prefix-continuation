#!/usr/bin/env python3
"""Local 127.0.0.1 HTTP gateway launcher for T-043 with adequate TCP listen backlog.

Wraps the frozen T-040 `TypeSafeJevClient` and `_Handler` protocol 100% unchanged while
raising `ThreadingHTTPServer.request_queue_size` from Python's default `5` to `128` so
burst local loopback `connect()` calls on macOS never hit kernel `listen(5)` `ECONNRESET`.
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from unittest.mock import patch

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
for _p in (str(EXP_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typesafe_jev_client import DEFAULT_KEY_FILE, MODEL_ID, TypeSafeJevClient  # type: ignore  # noqa: E402
import typesafe_jev_gateway as gw  # type: ignore  # noqa: E402


class HighBacklogThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 128


def build_t043_gateway_server(
    client: TypeSafeJevClient,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    with patch.object(gw, "ThreadingHTTPServer", HighBacklogThreadingHTTPServer):
        return gw.build_gateway_server(client, host=host, port=port)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-043 local 127.0.0.1 TypeSafe Jev 1.14 gateway (backlog=128)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18943)
    ap.add_argument("--ledger-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--max-inflight", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    client = TypeSafeJevClient(
        ledger_dir=args.ledger_dir,
        key_file=args.key_file,
        timeout_s=args.timeout,
        max_inflight=args.max_inflight,
    )
    server = build_t043_gateway_server(client, host=args.host, port=args.port)
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": server.server_address[1],
                "request_queue_size": server.request_queue_size,
                "model": MODEL_ID,
                "max_inflight": args.max_inflight,
                "ledger_dir": str(args.ledger_dir),
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
