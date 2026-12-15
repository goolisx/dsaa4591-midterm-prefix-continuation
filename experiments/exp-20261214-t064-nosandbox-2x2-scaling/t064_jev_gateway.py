#!/usr/bin/env python3
"""Local 127.0.0.1 HTTP gateway, O(1) incremental WAL indexer & client for T-064 (`jev-1.14.0`, port `18964`).

Strictly enforces S1.5 `approved_design_spec.md` (`c2c36b00...`) `WB-05` & `WB-07` (SP-3):
- Directly wraps frozen `T-040` `TypeSafeJevClient` (`MODEL_ID = "jev-1.14.0"`) and reuses frozen `T-052`
  `IncrementalWALSlotIndex` + `bind_client_slot_attribution` + `build_t052_gateway_server` with zero
  modification to upstream transport, `262k` header logic, WAL `sent` fsync, `unknown_hold` freeze, or
  `refused_402_billing` handling.
- Dedicated loopback port `127.0.0.1:18964`, `max_inflight = 48`, `request_queue_size = 256`, backed by
  `./data/experiments/exp-20261214-t064-nosandbox-2x2-scaling/artifacts/online_ledger`.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any
import urllib.parse

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
T052_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t052-jev-except-mt-self-ablation"
for _p in (str(EXP_DIR), str(T052_DIR), str(T050_DIR), str(T047_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import typesafe_jev_gateway as gw  # type: ignore  # noqa: E402
from t047_jev_gateway import T047JevGatewayClient  # type: ignore  # noqa: E402
from t050_jev_gateway import freeze_ordered_unmatched_sent, scan_ledger_unmatched_sent  # type: ignore  # noqa: E402
from t052_jev_gateway import (  # type: ignore  # noqa: E402
    IncrementalWALSlotIndex as _T052IncrementalWALSlotIndex,
    bind_client_slot_attribution,
)
from t064_frozen_guard import (  # noqa: E402
    assert_not_midterm_admin_path,
    is_synchronous_zero_charge_402_event,
)
from typesafe_jev_client import DEFAULT_KEY_FILE, MODEL_ID, TypeSafeJevClient  # type: ignore  # noqa: E402

DEFAULT_T064_LEDGER_DIR = EXP_DIR / "artifacts" / "online_ledger"
DEFAULT_T064_PORT = 18964
DEFAULT_T064_MAX_INFLIGHT = 48


class T064JevGatewayClient(T047JevGatewayClient):
    """Loopback client for `t064_jev_gateway.py` (`jev-1.14.0`)."""


class IncrementalWALSlotIndex(_T052IncrementalWALSlotIndex):
    """Incremental WAL slot index requiring zero `cost_usd` for `refused_402_billing` and summing all nonzero costs."""

    def _sync(self) -> None:
        for p, prev_ino, prev_off in (
            (self.ledger_path, self._l_inode, self._l_offset),
            (self.uhold_path, self._u_inode, self._u_offset),
        ):
            if p.is_file():
                st = p.stat()
                if (prev_ino is not None and st.st_ino != prev_ino) or st.st_size < prev_off:
                    self._reset_state()
                    break
            elif prev_ino is not None:
                self._reset_state()
                break

        if self.ledger_path.is_file():
            st_l = self.ledger_path.stat()
            self._l_inode = st_l.st_ino
            if st_l.st_size > self._l_offset:
                with self.ledger_path.open("rb") as fh:
                    fh.seek(self._l_offset)
                    chunk = fh.read()
                last_nl = chunk.rfind(b"\n")
                if last_nl >= 0:
                    complete = chunk[: last_nl + 1]
                    self._l_offset += len(complete)
                    for raw_line in complete.splitlines():
                        idx = self._l_cursor
                        self._l_cursor += 1
                        s = raw_line.decode("utf-8", errors="replace").strip()
                        if not s:
                            continue
                        try:
                            rec = json.loads(s, parse_float=Decimal)
                        except Exception:
                            continue
                        rid = str(rec.get("request_id") or "")
                        aid = str(rec.get("attempt_id") or "")
                        explicit_sid = str(rec.get("slot_id") or "")
                        if explicit_sid:
                            if rid:
                                self._req_to_slot[rid] = explicit_sid
                                self._req_to_line.setdefault(rid, idx)
                            if aid:
                                self._att_to_slot[aid] = explicit_sid
                                self._att_to_line[aid] = idx
                        eff_sid = (
                            explicit_sid
                            or (self._att_to_slot.get(aid) if aid else None)
                            or (self._req_to_slot.get(rid) if rid else None)
                            or ""
                        )
                        if not eff_sid:
                            continue
                        ev = "refused_402_billing" if is_synchronous_zero_charge_402_event(rec) else str(rec.get("event") or "")
                        if ev not in ("ok", "unknown_hold", "judge_error", "refused_429_529"):
                            continue
                        itok = int(rec.get("input_tokens") or 0)
                        otok = int(rec.get("output_tokens") or 0)
                        raw_cost = rec.get("cost_usd")
                        c_dec = Decimal(str(raw_cost if raw_cost is not None else "0"))
                        long_ctx = bool(rec.get("long_context_header_used"))
                        ukey = aid or rid or f"ledger:{idx}"
                        usage_avail = (rec.get("usage_available") is True) or (c_dec != Decimal("0"))
                        self._ledger_events_by_slot.setdefault(eff_sid, []).append(
                            (idx, ev, itok, otok, c_dec, long_ctx, ukey, usage_avail)
                        )

        if self.uhold_path.is_file():
            st_u = self.uhold_path.stat()
            self._u_inode = st_u.st_ino
            if st_u.st_size > self._u_offset:
                with self.uhold_path.open("rb") as fh:
                    fh.seek(self._u_offset)
                    chunk_u = fh.read()
                last_nl_u = chunk_u.rfind(b"\n")
                if last_nl_u >= 0:
                    complete_u = chunk_u[: last_nl_u + 1]
                    self._u_offset += len(complete_u)
                    for raw_u in complete_u.splitlines():
                        uidx = self._u_cursor
                        self._u_cursor += 1
                        s_u = raw_u.decode("utf-8", errors="replace").strip()
                        if not s_u:
                            continue
                        try:
                            rec_u = json.loads(s_u)
                        except Exception:
                            continue
                        rid_u = str(rec_u.get("request_id") or "")
                        aid_u = str(rec_u.get("attempt_id") or "")
                        eff_sid_u = (
                            str(rec_u.get("slot_id") or "")
                            or (self._att_to_slot.get(aid_u) if aid_u else None)
                            or (self._req_to_slot.get(rid_u) if rid_u else None)
                            or ""
                        )
                        if not eff_sid_u:
                            continue
                        ukey_u = aid_u or rid_u or f"uhold:{uidx}"
                        orig_line = (
                            self._att_to_line.get(aid_u)
                            if aid_u in self._att_to_line
                            else self._req_to_line.get(rid_u)
                        )
                        self._uhold_events_by_slot.setdefault(eff_sid_u, []).append((uidx, ukey_u, orig_line))


def build_t064_gateway_server(
    client: TypeSafeJevClient,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"GATEWAY_LOOPBACK_ONLY: refusing non-loopback host {host!r}")
    assert_not_midterm_admin_path(client.ledger.ledger_dir)
    bind_client_slot_attribution(client)
    wal_index = IncrementalWALSlotIndex(client.ledger.ledger_dir)
    base_srv = gw.build_gateway_server(client, host=host, port=0)
    base_handler_cls = base_srv.RequestHandlerClass
    base_srv.server_close()

    class _T064Handler(base_handler_cls):  # type: ignore[valid-type,misc]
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
                    st: dict[str, Any] = wal_index.slot_stats(sid, since_line=since_l, since_uhold_line=since_u)
                self._send_json(200, st)
                return
            super().do_GET()

    class HighBacklogThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        request_queue_size = 256

    return HighBacklogThreadingHTTPServer((host, port), _T064Handler)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-064 local loopback TypeSafe Jev-1.14 gateway (O(1) WAL index)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_T064_PORT)
    ap.add_argument("--ledger-dir", type=Path, default=DEFAULT_T064_LEDGER_DIR)
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--max-inflight", type=int, default=DEFAULT_T064_MAX_INFLIGHT)
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Gateway must bind loopback only, got {args.host!r}")
    assert_not_midterm_admin_path(args.ledger_dir)
    args.ledger_dir.mkdir(parents=True, exist_ok=True)

    unmatched_pre = scan_ledger_unmatched_sent(args.ledger_dir)
    if unmatched_pre:
        print(
            f"[T064-GW] Found {len(unmatched_pre)} prior unmatched `sent` WAL records; freezing to unknown_holds.",
            flush=True,
        )

    client = TypeSafeJevClient(
        ledger_dir=args.ledger_dir,
        key_file=args.key_file,
        max_inflight=args.max_inflight,
    )
    freeze_ordered_unmatched_sent(args.ledger_dir, client=client)
    server = build_t064_gateway_server(client, host=args.host, port=args.port)
    print(
        f"[T064-GW] Serving {MODEL_ID} at http://{args.host}:{server.server_address[1]} "
        f"| max_inflight={args.max_inflight} | ledger={args.ledger_dir}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = [
    "DEFAULT_T064_LEDGER_DIR",
    "DEFAULT_T064_MAX_INFLIGHT",
    "DEFAULT_T064_PORT",
    "IncrementalWALSlotIndex",
    "T064JevGatewayClient",
    "bind_client_slot_attribution",
    "build_t064_gateway_server",
]


if __name__ == "__main__":
    raise SystemExit(main())
