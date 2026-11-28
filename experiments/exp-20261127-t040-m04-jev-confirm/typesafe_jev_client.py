"""Direct TypeSafe official System One (`jev-1.14.0`) HTTPS client for T-040.

Strictly implements S1.5 approved_design_spec.md §2, §3 & §5:
- Version-pinned to `jev-1.14.0` (never `jev-latest` / `jev-preview` aliases).
- Direct HTTPS `POST https://api.typesafe.ai/v1/systemone`, `0600` credential file check,
  strict `NoRedirect` (3xx rejected), zero secret logging.
- Supports both single-question (`decide`) and multi-question parallel fan-out (`decide_batch`)
  sharing one `state_text` (A1 L2A multi-parameter audit).
- `gzip` body compression for JSON payloads >= 1024 bytes (`Content-Encoding: gzip`).
- C1 on-demand long context: default sends NO long-context header (32k per-question / 64k per-request);
  attaches `TypeSafe-Danger-Zone-Long-Context: true` (262k) ONLY when heuristic estimate exceeds
  28,000 per-question or 58,000 per-request tokens, OR on a single reactive retry after explicit
  synchronous `400 Bad Request` (`max_tokens_exceeded`, zero billed tokens). Zero text truncation.
- Durable WAL accounting + strict `unknown_hold` freeze:
  - Writes WAL `sent` entry (fsynced) strictly AFTER TCP+TLS connect succeeds and BEFORE writing
    any HTTP bytes.
  - Any transport/timeout/read error AFTER `sent` is immediately frozen into `jev_unknown_holds.jsonl`
    and NEVER auto-replayed (subsequent calls with same `request_id` are refused locally as
    `unknown_hold`).
  - Explicit synchronous `429`/`529` refusals (zero billed) retry up to 5 times respecting
    `Retry-After` or bounded exponential backoff (`1s..30s` + jitter).
  - Explicit `401`/`402` sets `global_halt_reason` immediately with zero retries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import gzip
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import ssl
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
if str(T036_DIR) not in sys.path:
    sys.path.insert(0, str(T036_DIR))

from decision_client import (  # type: ignore  # noqa: E402
    BaseDecisionClient,
    DecisionRequest,
    DecisionResponse,
    deterministic_argmax,
)

MODEL_ID = "jev-1.14.0"
API_HOST = "api.typesafe.ai"
API_PORT = 443
API_PATH = "/v1/systemone"
DEFAULT_KEY_FILE = Path(os.environ.get("TYPESAFE_API_KEY_FILE", str(Path.home() / ".config/fyp/credentials/typesafe-api-key")))
INPUT_PRICE_PER_TOKEN = Decimal("0.042") / Decimal("1000000")

GZIP_MIN_BYTES = 1024
PROACTIVE_PER_QUESTION_TOKEN_THRESHOLD = 28_000
PROACTIVE_PER_REQUEST_TOKEN_THRESHOLD = 58_000
LONG_CONTEXT_HEADER_NAME = "TypeSafe-Danger-Zone-Long-Context"
LONG_CONTEXT_HEADER_VALUE = "true"

MAX_RETRY_429_529 = 5
KEEPALIVE_MAX_IDLE_SEC = 20.0


def estimate_tokens(text: str) -> int:
    """Exact token heuristic from benchmark_probe/jev_context.py (NOT an exact tokenizer)."""
    total = 0.0
    for piece in re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text, flags=re.ASCII):
        if piece[0].isascii() and piece[0].isdigit():
            total += len(piece) / 2.0
        elif piece[0].isascii() and piece[0].isalpha():
            total += 1.0 + (len(piece) - 1) // 6
        else:
            total += 0.9
    # Non-ASCII characters (if any) add conservative 1 token each
    non_ascii = sum(1 for ch in text if not ch.isascii())
    return math.ceil(total + non_ascii)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def payload_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def is_max_tokens_exceeded_400(status_code: int, raw_body: str) -> bool:
    """Strictly match TypeSafe explicit `max_tokens_exceeded` 400 error code.

    If a structured top-level or detail error code is present, it takes strict precedence
    over free-text detail strings so e.g. `{"code": "invalid_option", "detail": "max_tokens_exceeded: ..."}`
    never triggers a spurious long-context resend.
    """
    if status_code != 400:
        return False
    raw = (raw_body or "").strip()
    if not raw:
        return False
    try:
        parsed = json.loads(raw)
    except Exception:
        return raw.lower() == "max_tokens_exceeded"
    if not isinstance(parsed, Mapping):
        return False
    # Structured top-level error code takes strict precedence
    top_codes = [
        parsed[k].strip().lower()
        for k in ("code", "error", "type", "error_type")
        if isinstance(parsed.get(k), str) and parsed[k].strip()
    ]
    if top_codes:
        return "max_tokens_exceeded" in top_codes
    detail = parsed.get("detail")
    if isinstance(detail, Mapping):
        det_codes = [
            detail[k].strip().lower()
            for k in ("code", "type", "error", "error_type")
            if isinstance(detail.get(k), str) and detail[k].strip()
        ]
        if det_codes:
            return "max_tokens_exceeded" in det_codes
        return False
    if isinstance(detail, str):
        d = detail.strip().lower()
        return d == "max_tokens_exceeded" or d.startswith("max_tokens_exceeded:")
    return False


def build_deterministic_request_id(payload: Mapping[str, Any], context_meta: Mapping[str, Any] | None) -> str:
    meta = dict(context_meta or {})
    key_obj = {
        "slot_id": str(meta.get("slot_id") or ""),
        "arm": str(meta.get("arm") or ""),
        "step_idx": meta.get("step_idx"),
        "stage": str(meta.get("stage") or ""),
        "payload_sha256": payload_sha256(payload),
    }
    return hashlib.sha256(canonical_json_bytes(key_obj)).hexdigest()[:32]


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                sec = float(str(v).strip())
                if math.isfinite(sec) and sec >= 0.0:
                    return min(60.0, sec)
            except ValueError:
                return None
    return None


@dataclass
class TransportResult:
    """Outcome of a single low-level HTTP POST attempt."""

    outcome: str  # "http_response" | "not_sent" | "unknown_after_send"
    status_code: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    body_text: str = ""
    error: str | None = None
    latency_ms: float = 0.0


class _DurableJevLedger:
    """Thread-safe single-writer append-only WAL ledger + unknown_hold registry."""

    def __init__(self, ledger_dir: Path) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.ledger_dir / "jev_ledger.jsonl"
        self.unknown_path = self.ledger_dir / "jev_unknown_holds.jsonl"
        self._lock = threading.Lock()
        self.unknown_request_ids: set[str] = set()
        self.stats: dict[str, Any] = {
            "requests_ok": 0,
            "requests_429_529": 0,
            "requests_400_long_ctx_retry": 0,
            "long_context_calls": 0,
            "unknown_holds": 0,
            "judge_errors": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": "0.000000",
        }
        self._cost_dec = Decimal("0")
        self._load_existing()

    def _load_existing(self) -> None:
        if self.unknown_path.is_file():
            with self.unknown_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            rec = json.loads(line)
                            rid = rec.get("request_id")
                            if isinstance(rid, str) and rid:
                                self.unknown_request_ids.add(rid)
                        except Exception:
                            pass
        if self.ledger_path.is_file():
            # Track sent attempts without terminal outcomes so crash-recovered WAL entries freeze into unknown_hold!
            sent_attempts: dict[str, str] = {}  # attempt_id -> request_id
            terminated_attempts: set[str] = set()
            terminated_request_ids: set[str] = set()
            with self.ledger_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    st = rec.get("event")
                    rid = rec.get("request_id")
                    aid = rec.get("attempt_id")
                    if st == "sent":
                        if isinstance(aid, str) and aid and isinstance(rid, str) and rid:
                            sent_attempts[aid] = rid
                        elif isinstance(rid, str) and rid:
                            sent_attempts[f"req::{rid}"] = rid
                    elif st == "ok":
                        self.stats["requests_ok"] += 1
                        itok = int(rec.get("input_tokens") or 0)
                        otok = int(rec.get("output_tokens") or 0)
                        self.stats["input_tokens"] += itok
                        self.stats["output_tokens"] += otok
                        self._cost_dec += Decimal(str(rec.get("cost_usd") or "0"))
                        if rec.get("long_context_header_used"):
                            self.stats["long_context_calls"] += 1
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)
                        if isinstance(rid, str) and rid:
                            terminated_request_ids.add(rid)
                    elif st == "refused_429_529":
                        self.stats["requests_429_529"] += 1
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)
                    elif st == "refused_400_max_tokens":
                        self.stats["requests_400_long_ctx_retry"] += 1
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)
                    elif st == "unknown_hold":
                        self.stats["unknown_holds"] += 1
                        if isinstance(rid, str) and rid:
                            self.unknown_request_ids.add(rid)
                            terminated_request_ids.add(rid)
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)
                    elif st == "judge_error":
                        self.stats["judge_errors"] += 1
                        itok = int(rec.get("input_tokens") or 0)
                        otok = int(rec.get("output_tokens") or 0)
                        if itok or otok:
                            self.stats["input_tokens"] += itok
                            self.stats["output_tokens"] += otok
                            self._cost_dec += Decimal(str(rec.get("cost_usd") or "0"))
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)
                        if isinstance(rid, str) and rid:
                            terminated_request_ids.add(rid)
                    elif st == "not_sent_pre_connect":
                        if isinstance(aid, str) and aid:
                            terminated_attempts.add(aid)

            # Promote any dangling `sent` attempt (crash/kill after WAL sent before terminal write) to durable unknown_hold
            for aid, rid in sent_attempts.items():
                if aid not in terminated_attempts:
                    if rid not in self.unknown_request_ids:
                        self.unknown_request_ids.add(rid)
                        self.stats["unknown_holds"] += 1
                        self._append_line(
                            self.unknown_path,
                            {
                                "event": "unknown_hold",
                                "request_id": rid,
                                "attempt_id": aid,
                                "error": "WAL_RECOVERY_UNTERMINATED_SENT",
                                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            },
                        )
        self.stats["cost_usd"] = f"{self._cost_dec:.6f}"

    def _append_line(self, path: Path, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def is_unknown_held(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self.unknown_request_ids

    def record_event(self, record: dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("ts_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with self._lock:
            self._append_line(self.ledger_path, record)
            ev = record.get("event")
            if ev == "ok":
                self.stats["requests_ok"] += 1
                self.stats["input_tokens"] += int(record.get("input_tokens") or 0)
                self.stats["output_tokens"] += int(record.get("output_tokens") or 0)
                self._cost_dec += Decimal(str(record.get("cost_usd") or "0"))
                self.stats["cost_usd"] = f"{self._cost_dec:.6f}"
                if record.get("long_context_header_used"):
                    self.stats["long_context_calls"] += 1
            elif ev == "refused_429_529":
                self.stats["requests_429_529"] += 1
            elif ev == "refused_400_max_tokens":
                self.stats["requests_400_long_ctx_retry"] += 1
            elif ev == "unknown_hold":
                self.stats["unknown_holds"] += 1
                rid = str(record.get("request_id") or "")
                if rid:
                    self.unknown_request_ids.add(rid)
                self._append_line(self.unknown_path, record)
            elif ev == "judge_error":
                self.stats["judge_errors"] += 1
                itok = int(record.get("input_tokens") or 0)
                otok = int(record.get("output_tokens") or 0)
                if itok or otok:
                    self.stats["input_tokens"] += itok
                    self.stats["output_tokens"] += otok
                    self._cost_dec += Decimal(str(record.get("cost_usd") or "0"))
                    self.stats["cost_usd"] = f"{self._cost_dec:.6f}"

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.stats)


class TypeSafeJevClient(BaseDecisionClient):
    """Official TypeSafe `jev-1.14.0` client with Keep-Alive, gzip, C1 long-context, fan-out & WAL."""

    model_slug: str = MODEL_ID
    model_family: str = "typesafe_jev"

    def __init__(
        self,
        *,
        ledger_dir: Path,
        key_file: Path = DEFAULT_KEY_FILE,
        timeout_s: float = 120.0,
        max_inflight: int = 16,
        sleep_fn: Callable[[float], None] = time.sleep,
        transport_fn: Callable[[bytes, dict[str, str], Callable[[], None]], TransportResult] | None = None,
    ) -> None:
        self.model_slug = MODEL_ID
        self.model_family = "typesafe_jev"
        self.key_file = Path(key_file)
        self.timeout_s = float(timeout_s)
        self.max_inflight = max(1, int(max_inflight))
        self._sem = threading.Semaphore(self.max_inflight)
        self._sleep = sleep_fn
        self._transport_override = transport_fn
        self.ledger = _DurableJevLedger(Path(ledger_dir))
        self._tls = threading.local()
        self._ssl_ctx = ssl.create_default_context()
        self._halt_lock = threading.Lock()
        self.global_halt_reason: str | None = None
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._api_key = "" if transport_fn is not None else self._load_api_key()

    def _load_api_key(self) -> str:
        if not self.key_file.is_file():
            raise RuntimeError(f"TYPESAFE_KEY_MISSING: {self.key_file}")
        mode = self.key_file.stat().st_mode & 0o777
        if mode != 0o600:
            raise RuntimeError(f"TYPESAFE_KEY_BAD_PERMISSIONS: expected 0600, got {oct(mode)}")
        key = self.key_file.read_text(encoding="utf-8").strip()
        if not key:
            raise RuntimeError("TYPESAFE_KEY_EMPTY")
        return key

    def _get_or_connect(self) -> http.client.HTTPSConnection:
        conn: http.client.HTTPSConnection | None = getattr(self._tls, "conn", None)
        last_used: float = getattr(self._tls, "last_used", 0.0)
        now = time.monotonic()
        if conn is not None and (conn.sock is None or (now - last_used) > KEEPALIVE_MAX_IDLE_SEC):
            try:
                conn.close()
            except Exception:
                pass
            conn = None
            self._tls.conn = None
        if conn is None:
            conn = http.client.HTTPSConnection(
                API_HOST,
                API_PORT,
                timeout=self.timeout_s,
                context=self._ssl_ctx,
            )
            conn.connect()
            self._tls.conn = conn
        return conn

    def _close_thread_conn(self) -> None:
        conn: http.client.HTTPSConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def _https_post_once(
        self,
        wire_bytes: bytes,
        headers: dict[str, str],
        on_before_send_bytes: Callable[[], None],
    ) -> TransportResult:
        if self._transport_override is not None:
            return self._transport_override(wire_bytes, headers, on_before_send_bytes)

        t0 = time.perf_counter()
        # Phase 1: Establish TCP+TLS BEFORE writing WAL `sent` (failure here is proven not_sent).
        try:
            conn = self._get_or_connect()
        except Exception as exc:
            self._close_thread_conn()
            return TransportResult(
                outcome="not_sent",
                error=f"pre_send_connect_{type(exc).__name__}: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Phase 2: Persist WAL `sent` BEFORE sending any HTTP bytes over the socket!
        on_before_send_bytes()

        # Phase 3: Write HTTP request & read response. Any error here is `unknown_after_send`!
        try:
            conn.request("POST", API_PATH, body=wire_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            resp_headers = {k: v for k, v in resp.getheaders()}
            status_code = int(resp.status)
            self._tls.last_used = time.monotonic()
            # Respect server Connection: close cleanly
            if str(resp_headers.get("Connection", "")).lower() == "close":
                self._close_thread_conn()
            return TransportResult(
                outcome="http_response",
                status_code=status_code,
                headers=resp_headers,
                body_text=raw,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            self._close_thread_conn()
            return TransportResult(
                outcome="unknown_after_send",
                error=f"post_send_{type(exc).__name__}: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    def _estimate_request_tokens(self, state_text: str, questions_dict: Mapping[str, Any]) -> tuple[int, int]:
        st_est = estimate_tokens(state_text)
        q_ests = [estimate_tokens(json.dumps(qv, ensure_ascii=False)) for qv in questions_dict.values()]
        max_q = max(q_ests) if q_ests else 0
        sum_q = sum(q_ests)
        return st_est + max_q, st_est + sum_q

    def _build_request_id(self, payload: Mapping[str, Any], context_meta: Mapping[str, Any] | None) -> str:
        return build_deterministic_request_id(payload, context_meta)

    def register_external_unknown_hold(
        self,
        *,
        request_id: str,
        error: str,
        context_meta: Mapping[str, Any] | None = None,
    ) -> None:
        """Persist an unknown_hold reported by a local IPC caller after loopback drop."""
        if not request_id or self.ledger.is_unknown_held(request_id):
            return
        meta = dict(context_meta or {})
        self.ledger.record_event(
            {
                "event": "unknown_hold",
                "request_id": request_id,
                "attempt_id": f"{request_id}__ipc_drop",
                "slot_id": meta.get("slot_id"),
                "arm": meta.get("arm"),
                "step_idx": meta.get("step_idx"),
                "stage": meta.get("stage"),
                "error": str(error)[:400],
            }
        )

    def get_stats(self) -> dict[str, Any]:
        st = self.ledger.snapshot_stats()
        with self._halt_lock:
            st["global_halt_reason"] = self.global_halt_reason
        with self._inflight_lock:
            st["inflight"] = self._inflight
        st["max_inflight"] = self.max_inflight
        st["model"] = MODEL_ID
        return st

    def decide(
        self,
        req: DecisionRequest,
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> DecisionResponse:
        return self.decide_batch([req], capture_wire=capture_wire, context_meta=context_meta)[0]

    def decide_batch(
        self,
        reqs: Sequence[DecisionRequest],
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> list[DecisionResponse]:
        """Evaluate 1 or more DecisionRequests sharing identical `state_text` in ONE System One call."""
        if not reqs:
            return []
        for r in reqs:
            r.validate()
        state_text = reqs[0].state_text
        for r in reqs[1:]:
            if r.state_text != state_text:
                raise ValueError("DECIDE_BATCH_STATE_MISMATCH: all batched requests must share exact state_text")

        # Assign unique question keys preserving exact caller order
        q_keys: list[str] = []
        seen_keys: set[str] = set()
        questions_dict: dict[str, dict[str, Any]] = {}
        for idx, r in enumerate(reqs):
            qk = r.question_id if (r.question_id and r.question_id not in seen_keys) else f"q_{idx}"
            seen_keys.add(qk)
            q_keys.append(qk)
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
        base_req_id = self._build_request_id(payload, meta)

        def _make_err_list(status: str, err_msg: str, lat_ms: float = 0.0, wire_extra: dict[str, Any] | None = None) -> list[DecisionResponse]:
            return [
                DecisionResponse(
                    status=status,
                    model_slug=MODEL_ID,
                    model_family="typesafe_jev",
                    choice=None,
                    probabilities={},
                    latency_ms=lat_ms,
                    native_wire=dict(wire_extra) if (capture_wire and wire_extra) else None,
                    error=err_msg,
                )
                for _ in reqs
            ]

        # Global halt check (e.g. prior 401/402)
        with self._halt_lock:
            if self.global_halt_reason is not None:
                return _make_err_list("judge_error", f"GLOBAL_HALT: {self.global_halt_reason}")

        # Strict unknown_hold guard: NEVER replay a frozen unknown request_id!
        if self.ledger.is_unknown_held(base_req_id):
            return _make_err_list(
                "unknown_hold",
                f"UNKNOWN_HOLD_FROZEN: request_id={base_req_id} previously entered unknown_hold; auto-replay forbidden",
            )

        raw_json_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw_json_bytes) >= GZIP_MIN_BYTES:
            wire_bytes = gzip.compress(raw_json_bytes, compresslevel=6)
            is_compressed = True
        else:
            wire_bytes = raw_json_bytes
            is_compressed = False

        est_per_q, est_per_req = self._estimate_request_tokens(state_text, questions_dict)
        use_long_ctx = (
            est_per_q > PROACTIVE_PER_QUESTION_TOKEN_THRESHOLD
            or est_per_req > PROACTIVE_PER_REQUEST_TOKEN_THRESHOLD
        )
        long_ctx_reason = "proactive_est_threshold" if use_long_ctx else "none"
        reactive_long_ctx_used = False
        retry_429_529_count = 0
        pre_send_retry_count = 0
        t_total0 = time.perf_counter()

        while True:
            # Re-check global halt & unknown_hold BEFORE every send attempt (including post-429/529 backoff!)
            with self._halt_lock:
                if self.global_halt_reason is not None:
                    return _make_err_list("judge_error", f"GLOBAL_HALT: {self.global_halt_reason}")
            if self.ledger.is_unknown_held(base_req_id):
                return _make_err_list(
                    "unknown_hold",
                    f"UNKNOWN_HOLD_FROZEN: request_id={base_req_id} held before retry",
                )

            headers: dict[str, str] = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Content-Length": str(len(wire_bytes)),
                "Connection": "keep-alive",
            }
            if is_compressed:
                headers["Content-Encoding"] = "gzip"
            if use_long_ctx:
                headers[LONG_CONTEXT_HEADER_NAME] = LONG_CONTEXT_HEADER_VALUE

            attempt_tag = f"{base_req_id}__p{pre_send_retry_count}_a{retry_429_529_count}_lc{int(use_long_ctx)}"

            def _write_sent_wal() -> None:
                self.ledger.record_event(
                    {
                        "event": "sent",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "model": MODEL_ID,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "n_questions": len(reqs),
                        "payload_sha256": p_sha,
                        "raw_bytes": len(raw_json_bytes),
                        "wire_bytes": len(wire_bytes),
                        "compressed": is_compressed,
                        "est_per_q_tokens": est_per_q,
                        "est_per_req_tokens": est_per_req,
                        "long_context_header_used": use_long_ctx,
                        "long_context_reason": long_ctx_reason,
                    }
                )

            with self._sem:
                # Re-check global halt & unknown_hold AFTER acquiring semaphore admission, immediately before send!
                with self._halt_lock:
                    if self.global_halt_reason is not None:
                        return _make_err_list("judge_error", f"GLOBAL_HALT: {self.global_halt_reason}")
                if self.ledger.is_unknown_held(base_req_id):
                    return _make_err_list(
                        "unknown_hold",
                        f"UNKNOWN_HOLD_FROZEN: request_id={base_req_id} held at admission",
                    )
                with self._inflight_lock:
                    self._inflight += 1
                try:
                    tr = self._https_post_once(wire_bytes, headers, _write_sent_wal)
                finally:
                    with self._inflight_lock:
                        self._inflight -= 1

            total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)

            if tr.outcome == "not_sent":
                # Proven pre-send connect failure (0 bytes sent): allow up to 2 short retries
                pre_send_retry_count += 1
                self.ledger.record_event(
                    {
                        "event": "not_sent_pre_connect",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "error": str(tr.error or "connect_failed")[:300],
                        "retry": pre_send_retry_count,
                    }
                )
                if pre_send_retry_count <= 2:
                    self._sleep(min(5.0, 0.5 * pre_send_retry_count))
                    continue
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "http_status": None,
                        "error": str(tr.error or "pre_send_failed")[:300],
                    }
                )
                return _make_err_list("judge_error", f"PRE_SEND_FAILED: {tr.error}", lat_ms=total_ms)

            if tr.outcome == "unknown_after_send":
                # SACRED INVARIANT: NEVER auto-replay an uncertain sent request! Freeze into unknown_hold.
                self.ledger.record_event(
                    {
                        "event": "unknown_hold",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "payload_sha256": p_sha,
                        "long_context_header_used": use_long_ctx,
                        "error": str(tr.error or "unknown_after_send")[:400],
                        "latency_ms": tr.latency_ms,
                    }
                )
                return _make_err_list(
                    "unknown_hold",
                    f"UNKNOWN_HOLD({base_req_id}): {tr.error}",
                    lat_ms=total_ms,
                )

            # Synchronous HTTP response received
            code = int(tr.status_code or 0)

            # Strict NoRedirect (3xx forbidden)
            if 300 <= code < 400:
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": code,
                        "error": "typesafe_redirect_forbidden",
                    }
                )
                return _make_err_list("judge_error", f"typesafe_redirect_forbidden: HTTP {code}", lat_ms=total_ms)

            # Auth / Balance global halt (401 / 402)
            if code in (401, 402):
                reason = f"HTTP_{code}: {tr.body_text[:250]}"
                with self._halt_lock:
                    self.global_halt_reason = reason
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": code,
                        "error": reason,
                        "global_halt": True,
                    }
                )
                return _make_err_list("judge_error", reason, lat_ms=total_ms)

            # C1 Reactive single retry on explicit 400 max_tokens_exceeded (only if default channel was used!)
            if is_max_tokens_exceeded_400(code, tr.body_text) and not use_long_ctx and not reactive_long_ctx_used:
                self.ledger.record_event(
                    {
                        "event": "refused_400_max_tokens",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": 400,
                        "detail": tr.body_text[:300],
                    }
                )
                use_long_ctx = True
                reactive_long_ctx_used = True
                long_ctx_reason = "reactive_400_max_tokens_exceeded"
                continue

            # Explicit synchronous capacity refusal (429 / 529, 0 billed)
            if code in (429, 529):
                self.ledger.record_event(
                    {
                        "event": "refused_429_529",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": code,
                        "retry_attempt": retry_429_529_count + 1,
                        "detail": tr.body_text[:200],
                    }
                )
                if retry_429_529_count < MAX_RETRY_429_529:
                    ra = _parse_retry_after(tr.headers)
                    delay = ra if ra is not None else min(30.0, float(2**retry_429_529_count)) + random.uniform(0.0, 0.5)
                    retry_429_529_count += 1
                    self._sleep(delay)
                    continue
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "http_status": code,
                        "error": f"RETRY_EXHAUSTED_HTTP_{code}: {tr.body_text[:250]}",
                    }
                )
                return _make_err_list(
                    "judge_error",
                    f"RETRY_EXHAUSTED_HTTP_{code}: {tr.body_text[:250]}",
                    lat_ms=total_ms,
                )

            # Any other non-200 error (400 non-length, 413, 415, 422, 5xx)
            if code != 200:
                # 5xx other than 529 might have executed server-side; DO NOT auto-replay!
                ev_type = "unknown_hold" if code >= 500 else "judge_error"
                self.ledger.record_event(
                    {
                        "event": ev_type,
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": code,
                        "error": f"HTTP_{code}: {tr.body_text[:300]}",
                    }
                )
                return _make_err_list(ev_type, f"HTTP_{code}: {tr.body_text[:300]}", lat_ms=total_ms)

            # Parse HTTP 200 JSON body
            try:
                resp_obj = json.loads(tr.body_text)
            except Exception as exc:
                self.ledger.record_event(
                    {
                        "event": "unknown_hold",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "http_status": 200,
                        "error": f"JSON_DECODE_ERROR: {exc}",
                    }
                )
                return _make_err_list("unknown_hold", f"JSON_DECODE_ERROR: {exc}", lat_ms=total_ms)

            # Extract & validate usage FIRST so every billed HTTP 200 (even malformed answers/model) preserves token accounting
            raw_usage = resp_obj.get("usage")
            usage_available = (
                isinstance(raw_usage, Mapping)
                and isinstance(raw_usage.get("input_tokens"), int)
                and not isinstance(raw_usage.get("input_tokens"), bool)
                and isinstance(raw_usage.get("output_tokens"), int)
                and not isinstance(raw_usage.get("output_tokens"), bool)
                and int(raw_usage["input_tokens"]) >= 0
                and int(raw_usage["output_tokens"]) >= 0
            )
            in_tok = int(raw_usage["input_tokens"]) if usage_available else None
            out_tok = int(raw_usage["output_tokens"]) if usage_available else None
            cost_dec = Decimal(in_tok) * INPUT_PRICE_PER_TOKEN if in_tok is not None else None
            cost_str = f"{cost_dec:.8f}" if cost_dec is not None else None

            if not usage_available:
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "http_status": 200,
                        "usage_available": False,
                        "error": f"MISSING_OR_INVALID_USAGE: {raw_usage!r}",
                    }
                )
                return _make_err_list("judge_error", f"MISSING_OR_INVALID_USAGE: {raw_usage!r}", lat_ms=total_ms)

            resp_model = str(resp_obj.get("model") or "")
            if resp_model != MODEL_ID:
                err_msg = f"RESPONSE_MODEL_MISMATCH: expected={MODEL_ID!r} actual={resp_model!r}"
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "http_status": 200,
                        "usage_available": True,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cost_usd": cost_str,
                        "error": err_msg,
                    }
                )
                return _make_err_list("judge_error", err_msg, lat_ms=total_ms)

            answers = resp_obj.get("answers")
            if not isinstance(answers, Mapping):
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "http_status": 200,
                        "usage_available": True,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cost_usd": cost_str,
                        "error": "MISSING_ANSWERS_OBJECT",
                    }
                )
                return _make_err_list("judge_error", "MISSING_ANSWERS_OBJECT", lat_ms=total_ms)

            out_responses: list[DecisionResponse] = []
            parse_err: str | None = None
            for qk, r in zip(q_keys, reqs):
                ans = answers.get(qk)
                if not isinstance(ans, Mapping) or ans.get("type") != "choice":
                    parse_err = f"INVALID_ANSWER_FOR_{qk}: {ans!r}"
                    break
                srv_probs = ans.get("probabilities")
                if not isinstance(srv_probs, Mapping):
                    parse_err = f"MISSING_PROBS_FOR_{qk}"
                    break
                if set(srv_probs.keys()) != set(r.criteria.keys()):
                    parse_err = (
                        f"OPTION_KEY_MISMATCH_FOR_{qk}: "
                        f"missing={sorted(set(r.criteria.keys()) - set(srv_probs.keys()))} "
                        f"extra={sorted(set(srv_probs.keys()) - set(r.criteria.keys()))}"
                    )
                    break
                try:
                    ordered_probs = {k: float(srv_probs[k]) for k in r.criteria.keys()}
                    choice, norm_probs = deterministic_argmax(ordered_probs)
                except (ValueError, TypeError) as exc:
                    parse_err = f"INVALID_PROBABILITIES_FOR_{qk}: {exc}"
                    break
                wire_info: dict[str, Any] | None = None
                if capture_wire:
                    wire_info = {
                        "native_format_version": "typesafe_systemone_jev_1.14.0",
                        "request_id": base_req_id,
                        "response_model": resp_model,
                        "n_questions_in_call": len(reqs),
                        "question_id": qk,
                        "native_option_order": list(r.criteria.keys()),
                        "compressed_gzip": is_compressed,
                        "raw_bytes": len(raw_json_bytes),
                        "wire_bytes": len(wire_bytes),
                        "long_context_header_used": use_long_ctx,
                        "long_context_reason": long_ctx_reason,
                        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
                        "cost_usd": float(cost_dec),
                        "confidence": ans.get("confidence"),
                        "payload_preview": {
                            "model": MODEL_ID,
                            "state_chars": len(state_text),
                            "state_head": state_text[:400],
                            "state_tail": state_text[-400:],
                            "instructions": r.instructions,
                            "criteria_keys": list(r.criteria.keys()),
                        },
                    }
                out_responses.append(
                    DecisionResponse(
                        status="ok",
                        model_slug=resp_model or MODEL_ID,
                        model_family="typesafe_jev",
                        choice=choice,
                        probabilities=norm_probs,
                        latency_ms=tr.latency_ms,
                        raw_logits=None,
                        native_wire=wire_info,
                    )
                )

            if parse_err is not None:
                self.ledger.record_event(
                    {
                        "event": "judge_error",
                        "request_id": base_req_id,
                        "attempt_id": attempt_tag,
                        "slot_id": meta.get("slot_id"),
                        "arm": meta.get("arm"),
                        "step_idx": meta.get("step_idx"),
                        "stage": meta.get("stage"),
                        "http_status": 200,
                        "usage_available": True,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cost_usd": cost_str,
                        "error": parse_err,
                    }
                )
                return _make_err_list("judge_error", parse_err, lat_ms=total_ms)

            self.ledger.record_event(
                {
                    "event": "ok",
                    "request_id": base_req_id,
                    "attempt_id": attempt_tag,
                    "model": resp_model,
                    "usage_available": True,
                    "slot_id": meta.get("slot_id"),
                    "arm": meta.get("arm"),
                    "step_idx": meta.get("step_idx"),
                    "stage": meta.get("stage"),
                    "n_questions": len(reqs),
                    "payload_sha256": p_sha,
                    "raw_bytes": len(raw_json_bytes),
                    "wire_bytes": len(wire_bytes),
                    "compressed": is_compressed,
                    "long_context_header_used": use_long_ctx,
                    "long_context_reason": long_ctx_reason,
                    "http_status": 200,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cost_usd": cost_str,
                    "latency_ms": tr.latency_ms,
                    "total_ms": total_ms,
                    "retry_429_529_count": retry_429_529_count,
                }
            )
            return out_responses
