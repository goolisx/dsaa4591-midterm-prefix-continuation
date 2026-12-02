#!/usr/bin/env python3
"""Local 127.0.0.1 HTTP gateway, WAL auditor & client for T-050 (`jev-1.14.0`, port `18950`).

Strictly enforces S1.5 `approved_design_spec.md` (`d6ab72ce...`) §2.1.4 & §2.2.3:
- Wraps frozen `TypeSafeJevClient` (`MODEL_ID = "jev-1.14.0"`) with zero modification to transport,
  C1 `262k` long-context header logic, WAL `sent` fsync, or `unknown_hold` freeze.
- Loopback-only (`127.0.0.1`), `request_queue_size = 128`, `max_inflight = 32`.
- Exposes read-only `/slot_stats` and ordered WAL `unmatched_sent` verification before any `--resume`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
for _p in (str(EXP_DIR), str(T047_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t047_jev_gateway import (  # type: ignore  # noqa: E402
    T047JevGatewayClient,
    build_t047_gateway_server,
    compute_ledger_slot_stats,
)
from typesafe_jev_client import DEFAULT_KEY_FILE, MODEL_ID, TypeSafeJevClient  # type: ignore  # noqa: E402

DEFAULT_T050_LEDGER_DIR = EXP_DIR / "artifacts" / "online_ledger"
DEFAULT_T050_PORT = 18950


class T050JevGatewayClient(T047JevGatewayClient):
    """Loopback client for `t050_jev_gateway.py` (`jev-1.14.0`)."""


def scan_ledger_unmatched_sent(ledger_dir: Path = DEFAULT_T050_LEDGER_DIR) -> list[dict[str, Any]]:
    """Scan `jev_ledger.jsonl` and `jev_unknown_holds.jsonl` in strict WAL order for unmatched `sent` events.

    Tracks open `sent` events chronologically so a later duplicate `attempt_id` `sent` is NEVER masked
    by an earlier `ok` record (closing `T-047` S4 reservation R1 without altering upstream `T-040`).
    """
    ledger_path = Path(ledger_dir) / "jev_ledger.jsonl"
    uhold_path = Path(ledger_dir) / "jev_unknown_holds.jsonl"
    open_by_attempt: dict[str, dict[str, Any]] = {}
    terminal_events = {
        "ok",
        "unknown_hold",
        "judge_error",
        "refused_429_529",
        "refused_400_max_tokens",
        "long_context_400_retry",
        "not_sent_pre_connect",
    }

    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                s = raw.strip()
                if not s:
                    continue
                rec = json.loads(s)
                ev = str(rec.get("event") or "")
                aid = str(rec.get("attempt_id") or "") or f"line_{line_no}"
                if ev == "sent":
                    open_by_attempt[aid] = {"line": line_no, "record": rec}
                elif ev in terminal_events:
                    open_by_attempt.pop(aid, None)

    if uhold_path.is_file():
        with uhold_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                rec = json.loads(s)
                aid = str(rec.get("attempt_id") or "")
                if aid:
                    open_by_attempt.pop(aid, None)

    return list(open_by_attempt.values())


def _append_fsync_jsonl(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def freeze_ordered_unmatched_sent(ledger_dir: Path, client: Any | None = None) -> int:
    """Promote any chronologically open `sent` record (including reused attempt_id after an earlier `ok`) to durable `unknown_hold`."""
    rem = scan_ledger_unmatched_sent(ledger_dir)
    if not rem:
        return 0
    ledger_path = Path(ledger_dir) / "jev_ledger.jsonl"
    uhold_path = Path(ledger_dir) / "jev_unknown_holds.jsonl"
    ts_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for item in rem:
        rec = item.get("record") or {}
        aid = str(rec.get("attempt_id") or "")
        rid = str(rec.get("request_id") or "")
        sid = str(rec.get("slot_id") or "")
        hold_rec = {
            "event": "unknown_hold",
            "request_id": rid,
            "attempt_id": aid,
            "slot_id": sid,
            "error": "WAL_ORDERED_RECOVERY_UNTERMINATED_SENT",
            "ts_utc": ts_now,
        }
        _append_fsync_jsonl(ledger_path, hold_rec)
        _append_fsync_jsonl(uhold_path, hold_rec)
        led_obj = getattr(client, "ledger", None)
        if led_obj is not None and rid:
            unk_set = getattr(led_obj, "unknown_request_ids", None)
            if isinstance(unk_set, set):
                unk_set.add(rid)
    return len(rem)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-050 local loopback TypeSafe Jev-1.14 gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_T050_PORT)
    ap.add_argument("--ledger-dir", type=Path, default=DEFAULT_T050_LEDGER_DIR)
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--max-inflight", type=int, default=32)
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Gateway must bind loopback only, got {args.host!r}")
    args.ledger_dir.mkdir(parents=True, exist_ok=True)

    unmatched_pre = scan_ledger_unmatched_sent(args.ledger_dir)
    if unmatched_pre:
        print(
            f"[T050-GW] Found {len(unmatched_pre)} prior unmatched `sent` WAL records; freezing to unknown_holds.",
            flush=True,
        )

    client = TypeSafeJevClient(
        ledger_dir=args.ledger_dir,
        key_file=args.key_file,
        max_inflight=args.max_inflight,
    )
    freeze_ordered_unmatched_sent(args.ledger_dir, client=client)
    server = build_t047_gateway_server(client, host=args.host, port=args.port)
    print(
        f"[T050-GW] Serving {MODEL_ID} at http://{args.host}:{args.port} | ledger={args.ledger_dir}",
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
