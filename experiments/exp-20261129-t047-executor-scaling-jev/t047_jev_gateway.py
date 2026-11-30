#!/usr/bin/env python3
"""Local 127.0.0.1 HTTP gateway & client for T-047 (`jev-1.14.0`, backlog=128, `/slot_stats`).

Strictly enforces S1.5 approved_design_spec.md (`d2a54c94...`) §1.3, §2.2 & §3.3:
- Wraps frozen T-040 `TypeSafeJevClient` (`MODEL_ID = "jev-1.14.0"`) with zero modification to
  transport, C1 `262k` long-context header logic, WAL `sent` fsync, or `unknown_hold` freeze.
- Loopback-only (`127.0.0.1` / `localhost`), `request_queue_size = 128`, `max_inflight = 32`.
- Adds read-only `GET /slot_stats?slot_id=<executor_slug>::<slot_id>` scanning the durable WAL
  ledger under `client.ledger._lock` so every episode records exact Decimal-reconciled cost & tokens.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any, Mapping
import urllib.parse

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
for _p in (str(EXP_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typesafe_jev_client import DEFAULT_KEY_FILE, MODEL_ID, TypeSafeJevClient  # type: ignore  # noqa: E402
import typesafe_jev_gateway as gw  # type: ignore  # noqa: E402


def compute_ledger_slot_stats(
    ledger_dir: Path,
    ledger_slot_id: str,
    *,
    since_line: int = 0,
    since_uhold_line: int = 0,
) -> dict[str, Any]:
    """Read durable `jev_ledger.jsonl` and `jev_unknown_holds.jsonl` for one `ledger_slot_id`.

    Joins terminal rows lacking `slot_id` (e.g. HTTP 500 holds or crash-recovered `sent` holds in
    `jev_unknown_holds.jsonl`) back to their originating `sent` records via `(attempt_id, request_id)`,
    and supports `(since_line, since_uhold_line)` execution-window cursors while preserving lifetime
    slot totals.
    """
    ledger_path = Path(ledger_dir) / "jev_ledger.jsonl"
    uhold_path = Path(ledger_dir) / "jev_unknown_holds.jsonl"
    since_l = max(0, int(since_line))
    since_u = max(0, int(since_uhold_line))

    req_to_slot: dict[str, str] = {}
    att_to_slot: dict[str, str] = {}
    att_to_line: dict[str, int] = {}
    req_to_line: dict[str, int] = {}

    ok_calls = 0
    unknown_holds = 0
    judge_errors = 0
    long_ctx_calls = 0
    retry_429_529 = 0
    input_tokens = 0
    output_tokens = 0
    cost_dec = Decimal("0")

    life_ok = 0
    life_uholds = 0
    life_jerr = 0
    life_cost_dec = Decimal("0")

    seen_uhold_life: set[str] = set()
    seen_uhold_win: set[str] = set()
    ledger_cursor = 0
    uhold_cursor = 0

    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                ledger_cursor = idx + 1
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                rid = str(rec.get("request_id") or "")
                aid = str(rec.get("attempt_id") or "")
                explicit_sid = str(rec.get("slot_id") or "")
                if explicit_sid:
                    if rid:
                        req_to_slot[rid] = explicit_sid
                        req_to_line.setdefault(rid, idx)
                    if aid:
                        att_to_slot[aid] = explicit_sid
                        att_to_line[aid] = idx
                eff_sid = explicit_sid or (att_to_slot.get(aid) if aid else None) or (req_to_slot.get(rid) if rid else None) or ""
                if eff_sid != ledger_slot_id:
                    continue

                ev = str(rec.get("event") or "")
                in_win = idx >= since_l
                if ev == "ok":
                    itok = int(rec.get("input_tokens") or 0)
                    otok = int(rec.get("output_tokens") or 0)
                    c_dec = Decimal(str(rec.get("cost_usd") or "0"))
                    life_ok += 1
                    life_cost_dec += c_dec
                    if in_win:
                        ok_calls += 1
                        input_tokens += itok
                        output_tokens += otok
                        cost_dec += c_dec
                        if rec.get("long_context_header_used"):
                            long_ctx_calls += 1
                elif ev == "unknown_hold":
                    ukey = aid or rid or f"ledger:{idx}"
                    if ukey not in seen_uhold_life:
                        seen_uhold_life.add(ukey)
                        life_uholds += 1
                    if in_win and ukey not in seen_uhold_win:
                        seen_uhold_win.add(ukey)
                        unknown_holds += 1
                elif ev == "judge_error":
                    life_jerr += 1
                    if rec.get("usage_available") is True:
                        itok = int(rec.get("input_tokens") or 0)
                        otok = int(rec.get("output_tokens") or 0)
                        c_dec = Decimal(str(rec.get("cost_usd") or "0"))
                        life_cost_dec += c_dec
                        if in_win:
                            input_tokens += itok
                            output_tokens += otok
                            cost_dec += c_dec
                    if in_win:
                        judge_errors += 1
                elif ev == "refused_429_529" and in_win:
                    retry_429_529 += 1

    if uhold_path.is_file():
        with uhold_path.open("r", encoding="utf-8") as fh:
            for uidx, line in enumerate(fh):
                uhold_cursor = uidx + 1
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                rid = str(rec.get("request_id") or "")
                aid = str(rec.get("attempt_id") or "")
                eff_sid = (
                    str(rec.get("slot_id") or "")
                    or (att_to_slot.get(aid) if aid else None)
                    or (req_to_slot.get(rid) if rid else None)
                    or ""
                )
                if eff_sid != ledger_slot_id:
                    continue
                ukey = aid or rid or f"uhold:{uidx}"
                if ukey not in seen_uhold_life:
                    seen_uhold_life.add(ukey)
                    life_uholds += 1
                orig_line = att_to_line.get(aid) if aid in att_to_line else req_to_line.get(rid)
                in_uwin = (uidx >= since_u) or (orig_line is not None and orig_line >= since_l)
                if in_uwin and ukey not in seen_uhold_win:
                    seen_uhold_win.add(ukey)
                    unknown_holds += 1

    cost_str = f"{cost_dec:.8f}"
    life_cost_str = f"{life_cost_dec:.8f}"
    return {
        "slot_id": ledger_slot_id,
        "since_line": since_l,
        "since_uhold_line": since_u,
        "ledger_line_cursor": ledger_cursor,
        "uhold_line_cursor": uhold_cursor,
        "ok_calls": ok_calls,
        "unknown_holds": unknown_holds,
        "judge_errors": judge_errors,
        "long_context_calls": long_ctx_calls,
        "retry_429_529": retry_429_529,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd_str": cost_str,
        "cost_usd": float(cost_dec),
        "lifetime_ok_calls": life_ok,
        "lifetime_unknown_holds": life_uholds,
        "lifetime_judge_errors": life_jerr,
        "lifetime_cost_usd_str": life_cost_str,
        "lifetime_cost_usd": float(life_cost_dec),
    }


def build_t047_gateway_server(
    client: TypeSafeJevClient,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"GATEWAY_LOOPBACK_ONLY: refusing non-loopback host {host!r}")

    base_srv = gw.build_gateway_server(client, host=host, port=0)
    base_handler_cls = base_srv.RequestHandlerClass
    base_srv.server_close()

    class _T047Handler(base_handler_cls):  # type: ignore[valid-type,misc]
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/slot_stats":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = (qs.get("slot_id") or [""])[0].strip()
                if not sid:
                    self._send_json(400, {"error": "missing_slot_id"})
                    return
                try:
                    since_l = int((qs.get("since_line") or ["0"])[0])
                    since_u = int((qs.get("since_uhold_line") or ["0"])[0])
                except ValueError:
                    self._send_json(400, {"error": "invalid_cursor"})
                    return
                with client.ledger._lock:
                    st = compute_ledger_slot_stats(
                        client.ledger.ledger_dir,
                        sid,
                        since_line=since_l,
                        since_uhold_line=since_u,
                    )
                self._send_json(200, st)
                return
            super().do_GET()

    class HighBacklogThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        request_queue_size = 128

    return HighBacklogThreadingHTTPServer((host, port), _T047Handler)


class T047JevGatewayClient(gw.GatewayJevDecisionClient):
    """Loopback client verifying `jev-1.14.0` health and querying per-slot ledger accounting."""

    def __init__(self, base_url: str, *, timeout_s: float = 135.0) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError(f"T047_JEV_GATEWAY_LOOPBACK_ONLY: {base_url!r}")
        super().__init__(base_url, timeout_s=timeout_s)

    def health(self) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15.0)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"JEV_GATEWAY_UNHEALTHY ({self.host}:{self.port}): HTTP {resp.status} {raw[:200]}")
            data = json.loads(raw)
        finally:
            conn.close()
        if not isinstance(data, Mapping) or not data.get("ok"):
            raise RuntimeError(f"JEV_GATEWAY_NOT_OK: {data!r}")
        if str(data.get("model") or "") != MODEL_ID:
            raise RuntimeError(f"JEV_GATEWAY_MODEL_MISMATCH: expected {MODEL_ID!r}, got {data.get('model')!r}")
        if data.get("global_halt_reason"):
            raise RuntimeError(f"GLOBAL_HALT: {data['global_halt_reason']}")
        return dict(data)

    def slot_stats(
        self,
        ledger_slot_id: str,
        *,
        since_line: int = 0,
        since_uhold_line: int = 0,
    ) -> dict[str, Any]:
        q = urllib.parse.urlencode(
            {
                "slot_id": ledger_slot_id,
                "since_line": int(since_line),
                "since_uhold_line": int(since_uhold_line),
            }
        )
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15.0)
        try:
            conn.request("GET", f"/slot_stats?{q}")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"SLOT_STATS_HTTP_{resp.status}: {raw[:200]}")
            return json.loads(raw)
        finally:
            conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-047 local 127.0.0.1 TypeSafe Jev 1.14 gateway (backlog=128)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18947)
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
    server = build_t047_gateway_server(client, host=args.host, port=args.port)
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
