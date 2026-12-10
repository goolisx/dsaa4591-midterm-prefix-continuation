#!/usr/bin/env python3
"""T-061 loopback Jev gateway with an incremental byte-offset WAL index."""

from __future__ import annotations

import argparse
from decimal import Decimal
import gzip
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.parse

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
for _p in (str(EXP_DIR), str(T050_DIR), str(T047_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decision_client import DecisionResponse
from t047_jev_gateway import T047JevGatewayClient, compute_ledger_slot_stats  # type: ignore  # noqa: E402
from t050_jev_gateway import freeze_ordered_unmatched_sent, scan_ledger_unmatched_sent  # type: ignore  # noqa: E402
from t061_frozen_guard import is_synchronous_zero_charge_402_event  # noqa: E402
from typesafe_jev_client import DEFAULT_KEY_FILE, MODEL_ID, TypeSafeJevClient, payload_sha256  # type: ignore  # noqa: E402
import typesafe_jev_gateway as gw  # type: ignore  # noqa: E402

DEFAULT_T061_LEDGER_DIR = EXP_DIR / "artifacts" / "jev_ledger"
DEFAULT_T061_PORT = 18961
DEFAULT_T061_MAX_INFLIGHT = 48


class T061JevGatewayClient(T047JevGatewayClient):
    """Loopback client for `t061_jev_gateway.py` (`jev-1.14.0`)."""


class IncrementalWALSlotIndex:
    """Incremental byte-offset WAL tail indexer producing exact `compute_ledger_slot_stats` dictionaries."""

    def __init__(self, ledger_dir: Path) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.ledger_path = self.ledger_dir / "jev_ledger.jsonl"
        self.uhold_path = self.ledger_dir / "jev_unknown_holds.jsonl"
        self._reset_state()

    def _reset_state(self) -> None:
        self._l_inode: int | None = None
        self._l_offset = 0
        self._l_cursor = 0
        self._u_inode: int | None = None
        self._u_offset = 0
        self._u_cursor = 0
        self._req_to_slot: dict[str, str] = {}
        self._att_to_slot: dict[str, str] = {}
        self._att_to_line: dict[str, int] = {}
        self._req_to_line: dict[str, int] = {}
        self._ledger_events_by_slot: dict[str, list[tuple[int, str, int, int, Decimal, bool, str, bool]]] = {}
        self._uhold_events_by_slot: dict[str, list[tuple[int, str, int | None]]] = {}

    def _sync(self) -> None:
        # Check if files were replaced/truncated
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
                            rec = json.loads(s)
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
                        c_dec = Decimal(str(rec.get("cost_usd") or "0"))
                        long_ctx = bool(rec.get("long_context_header_used"))
                        ukey = aid or rid or f"ledger:{idx}"
                        usage_avail = rec.get("usage_available") is True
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

    def slot_stats(
        self,
        ledger_slot_id: str,
        *,
        since_line: int = 0,
        since_uhold_line: int = 0,
    ) -> dict[str, Any]:
        self._sync()
        since_l = max(0, int(since_line))
        since_u = max(0, int(since_uhold_line))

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

        for idx, ev, itok, otok, c_dec, long_ctx, ukey, usage_avail in self._ledger_events_by_slot.get(
            ledger_slot_id, ()
        ):
            in_win = idx >= since_l
            if ev == "ok":
                life_ok += 1
                life_cost_dec += c_dec
                if in_win:
                    ok_calls += 1
                    input_tokens += itok
                    output_tokens += otok
                    cost_dec += c_dec
                    if long_ctx:
                        long_ctx_calls += 1
            elif ev == "unknown_hold":
                if ukey not in seen_uhold_life:
                    seen_uhold_life.add(ukey)
                    life_uholds += 1
                if in_win and ukey not in seen_uhold_win:
                    seen_uhold_win.add(ukey)
                    unknown_holds += 1
            elif ev == "judge_error":
                life_jerr += 1
                if usage_avail:
                    life_cost_dec += c_dec
                    if in_win:
                        input_tokens += itok
                        output_tokens += otok
                        cost_dec += c_dec
                if in_win:
                    judge_errors += 1
            elif ev == "refused_429_529" and in_win:
                retry_429_529 += 1

        for uidx, ukey_u, orig_line in self._uhold_events_by_slot.get(ledger_slot_id, ()):
            if ukey_u not in seen_uhold_life:
                seen_uhold_life.add(ukey_u)
                life_uholds += 1
            in_uwin = (uidx >= since_u) or (orig_line is not None and orig_line >= since_l)
            if in_uwin and ukey_u not in seen_uhold_win:
                seen_uhold_win.add(ukey_u)
                unknown_holds += 1

        cost_str = f"{cost_dec:.8f}"
        life_cost_str = f"{life_cost_dec:.8f}"
        return {
            "slot_id": ledger_slot_id,
            "since_line": since_l,
            "since_uhold_line": since_u,
            "ledger_line_cursor": self._l_cursor,
            "uhold_line_cursor": self._u_cursor,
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


def bind_client_slot_attribution(client: TypeSafeJevClient) -> TypeSafeJevClient:
    """Persist `request_bound` (`request_id -> slot_id`) before connection setup & tap pre-compression wire bytes."""
    if getattr(client, "_t061_bound_slot_attr", False):
        return client
    orig_decide_batch = client.decide_batch
    orig_https_post = client._https_post_once
    wire_tls = threading.local()
    cache_path = client.ledger.ledger_dir / "jev_ok_response_cache.jsonl"
    ledger_path = client.ledger.ledger_dir / "jev_ledger.jsonl"
    unknown_path = client.ledger.ledger_dir / "jev_unknown_holds.jsonl"
    ok_cache: dict[str, list[dict[str, Any]]] = {}
    wal_ok_ids: set[str] = set()
    cache_lock = threading.Lock()
    if cache_path.is_file():
        with cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                entry = json.loads(line)
                ok_cache[entry["request_id"]] = entry["responses"]
    if ledger_path.is_file():
        with ledger_path.open(encoding="utf-8") as fh:
            for line in fh:
                entry = json.loads(line)
                if entry.get("event") == "ok":
                    wal_ok_ids.add(entry["request_id"])

    def _tapped_https_post(wire_bytes: bytes, headers: Mapping[str, str], on_before_send: Any = None) -> Any:
        is_gz = str(headers.get("Content-Encoding") or "").lower() == "gzip"
        pre_comp = gzip.decompress(wire_bytes) if is_gz else bytes(wire_bytes)
        wire_tls.last_pre_comp_bytes = pre_comp
        return orig_https_post(wire_bytes, headers, on_before_send)

    def _wrapped_decide_batch(
        reqs: Sequence[Any],
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        wire_tls.last_pre_comp_bytes = None
        p_sha: str | None = None
        if reqs:
            for r in reqs:
                r.validate()
            state_text = reqs[0].state_text
            for r in reqs[1:]:
                if r.state_text != state_text:
                    raise ValueError("DECIDE_BATCH_STATE_MISMATCH: all batched requests must share exact state_text")
            seen_keys: set[str] = set()
            questions_dict: dict[str, dict[str, Any]] = {}
            for idx, r in enumerate(reqs):
                qk = r.question_id if (r.question_id and r.question_id not in seen_keys) else f"q_{idx}"
                seen_keys.add(qk)
                questions_dict[qk] = {
                    "type": "choice",
                    "instructions": r.instructions,
                    "criteria": dict(r.criteria),
                }
            payload = {
                "model": MODEL_ID,
                "state": state_text,
                "questions": questions_dict,
            }
            p_sha = payload_sha256(payload)
            meta = dict(context_meta or {})
            if not meta.get("stage") and reqs[0].metadata.get("stage"):
                meta["stage"] = reqs[0].metadata.get("stage")
            base_req_id = client._build_request_id(payload, meta)
            with client._halt_lock:
                halt_reason = client.global_halt_reason
            if halt_reason is not None:
                return [
                    DecisionResponse(
                        status="judge_error", model_slug=MODEL_ID, model_family="typesafe_jev",
                        choice=None, probabilities={}, latency_ms=0.0, raw_logits=None,
                        error=f"GLOBAL_HALT_ACTIVE:{halt_reason}",
                    )
                    for _ in reqs
                ]
            with cache_lock:
                cached_items = ok_cache.get(base_req_id)
                prior_wal_ok = base_req_id in wal_ok_ids
            if cached_items is not None and len(cached_items) == len(reqs):
                return [
                    DecisionResponse(
                        status="ok", model_slug=MODEL_ID, model_family="typesafe_jev",
                        choice=item["choice"], probabilities=dict(item["probabilities"]),
                        latency_ms=0.0, raw_logits=None,
                        native_wire=(dict(item["native_wire"])
                                     if capture_wire and isinstance(item.get("native_wire"), dict) else None),
                    )
                    for item in cached_items
                ]
            if prior_wal_ok:
                error = "PRIOR_WAL_OK_MISSING_REPLAY_CACHE"
                ledger = client.ledger
                if not ledger.is_unknown_held(base_req_id):
                    with ledger._lock:
                        unknown_ids = getattr(ledger, "unknown_request_ids", None)
                        if unknown_ids is None or base_req_id not in unknown_ids:
                            record = {
                                "event": "unknown_hold",
                                "request_id": base_req_id,
                                "slot_id": str(meta.get("slot_id") or ""),
                                "error": error,
                                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            }
                            ledger._append_line(ledger_path, record)
                            ledger._append_line(unknown_path, record)
                            if unknown_ids is not None:
                                unknown_ids.add(base_req_id)
                return [
                    DecisionResponse(
                        status="unknown_hold", model_slug=MODEL_ID, model_family="typesafe_jev",
                        choice=None, probabilities={}, latency_ms=0.0, raw_logits=None, error=error,
                    )
                    for _ in reqs
                ]
            if meta.get("slot_id"):
                with client._halt_lock:
                    halted = client.global_halt_reason is not None
                if not halted and not client.ledger.is_unknown_held(base_req_id):
                    client.ledger.record_event(
                        {
                            "event": "request_bound",
                            "request_id": base_req_id,
                            "slot_id": meta.get("slot_id"),
                            "arm": meta.get("arm"),
                            "step_idx": meta.get("step_idx"),
                            "stage": meta.get("stage"),
                            "payload_sha256": p_sha,
                        }
                    )
        resps = orig_decide_batch(reqs, capture_wire=capture_wire, context_meta=context_meta)
        pre_b: bytes | None = getattr(wire_tls, "last_pre_comp_bytes", None)
        if capture_wire and pre_b is not None and p_sha is not None:
            exact_sha = hashlib.sha256(pre_b).hexdigest()
            raw_utf8 = pre_b.decode("utf-8")
            for rp in resps:
                if isinstance(getattr(rp, "native_wire", None), dict):
                    rp.native_wire["raw_payload_utf8"] = raw_utf8
                    rp.native_wire["raw_payload_sha256"] = exact_sha
                    rp.native_wire["canonical_payload_sha256"] = p_sha
                    rp.native_wire["pre_compression_wire_sha256"] = exact_sha
        if resps and all(getattr(rp, "status", None) == "ok" for rp in resps):
            entry = {
                "request_id": base_req_id,
                "responses": [
                    {"choice": rp.choice, "probabilities": rp.probabilities, "native_wire": rp.native_wire}
                    for rp in resps
                ],
            }
            with cache_lock:
                ok_cache[base_req_id] = entry["responses"]
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                wal_ok_ids.add(base_req_id)
        return resps

    client._https_post_once = _tapped_https_post  # type: ignore[method-assign]
    client.decide_batch = _wrapped_decide_batch  # type: ignore[method-assign]
    setattr(client, "_t061_bound_slot_attr", True)
    return client


def build_t061_gateway_server(
    client: TypeSafeJevClient,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"GATEWAY_LOOPBACK_ONLY: refusing non-loopback host {host!r}")

    bind_client_slot_attribution(client)
    wal_index = IncrementalWALSlotIndex(client.ledger.ledger_dir)
    base_srv = gw.build_gateway_server(client, host=host, port=0)
    base_handler_cls = base_srv.RequestHandlerClass
    base_srv.server_close()

    class _T061Handler(base_handler_cls):  # type: ignore[valid-type,misc]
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
                    st = wal_index.slot_stats(sid, since_line=since_l, since_uhold_line=since_u)
                self._send_json(200, st)
                return
            super().do_GET()

    class HighBacklogThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        request_queue_size = 256

    return HighBacklogThreadingHTTPServer((host, port), _T061Handler)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-061 local loopback TypeSafe Jev-1.14 gateway (O(1) WAL index)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_T061_PORT)
    ap.add_argument("--ledger-dir", type=Path, default=DEFAULT_T061_LEDGER_DIR)
    ap.add_argument("--max-inflight", type=int, default=DEFAULT_T061_MAX_INFLIGHT)
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Gateway must bind loopback only, got {args.host!r}")
    args.ledger_dir.mkdir(parents=True, exist_ok=True)

    unmatched_pre = scan_ledger_unmatched_sent(args.ledger_dir)
    if unmatched_pre:
        print(
            f"[T061-GW] Found {len(unmatched_pre)} prior unmatched `sent` WAL records; freezing to unknown_holds.",
            flush=True,
        )

    client = TypeSafeJevClient(
        ledger_dir=args.ledger_dir,
        key_file=DEFAULT_KEY_FILE,
        max_inflight=args.max_inflight,
    )
    freeze_ordered_unmatched_sent(args.ledger_dir, client=client)
    server = build_t061_gateway_server(client, host=args.host, port=args.port)
    print(
        f"[T061-GW] Serving {MODEL_ID} at http://{args.host}:{server.server_address[1]} "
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


if __name__ == "__main__":
    raise SystemExit(main())
