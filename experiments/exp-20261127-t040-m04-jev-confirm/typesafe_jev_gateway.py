#!/usr/bin/env python3
"""Local 127.0.0.1 HTTP gateway wrapping a single TypeSafeJevClient for T-040.

Why a local gateway (approved_design_spec.md §5):
- BFCL (venv312) and ALFWorld (venv) run in separate OS subprocesses per slot.
- Centralizing TypeSafe HTTPS calls in one local 127.0.0.1 gateway gives:
  1) True persistent HTTP/1.1 Keep-Alive TLS pooling across all 2,604 slots;
  2) Global `--max-inflight` concurrency control preventing burst 429s;
  3) Single-writer atomic durable WAL ledger (`jev_ledger.jsonl`) and
     `unknown_hold` freeze registry (`jev_unknown_holds.jsonl`);
  4) Live `/stats` endpoint reporting exact input_tokens, cost_usd, unknown_holds,
     long_context_calls, and global_halt_reason (401/402).
"""

from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import urllib.parse
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decision_client import BaseDecisionClient, DecisionRequest, DecisionResponse  # type: ignore  # noqa: E402
from typesafe_jev_client import (  # noqa: E402
    DEFAULT_KEY_FILE,
    MODEL_ID,
    TypeSafeJevClient,
    build_deterministic_request_id,
)


def _resp_to_dict(resp: DecisionResponse) -> dict[str, Any]:
    return {
        "status": resp.status,
        "model_slug": resp.model_slug,
        "model_family": resp.model_family,
        "choice": resp.choice,
        "probabilities": dict(resp.probabilities),
        "latency_ms": resp.latency_ms,
        "raw_logits": resp.raw_logits,
        "native_wire": resp.native_wire,
        "error": resp.error,
    }


def _dict_to_resp(d: Mapping[str, Any]) -> DecisionResponse:
    return DecisionResponse(
        status=str(d.get("status") or "judge_error"),
        model_slug=str(d.get("model_slug") or MODEL_ID),
        model_family=str(d.get("model_family") or "typesafe_jev"),
        choice=d.get("choice"),
        probabilities={str(k): float(v) for k, v in (d.get("probabilities") or {}).items()},
        latency_ms=float(d.get("latency_ms") or 0.0),
        raw_logits=d.get("raw_logits"),
        native_wire=d.get("native_wire"),
        error=d.get("error"),
    )


def build_gateway_server(
    client: TypeSafeJevClient,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"GATEWAY_LOOPBACK_ONLY: refusing non-loopback host {host!r}")

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                st = client.get_stats()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": MODEL_ID,
                        "max_inflight": st["max_inflight"],
                        "global_halt_reason": st["global_halt_reason"],
                    },
                )
                return
            if self.path == "/stats":
                self._send_json(200, client.get_stats())
                return
            self._send_json(404, {"error": f"not_found: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"status": "judge_error", "error": f"bad_json: {exc}"})
                return

            if self.path == "/v1/decide":
                try:
                    req = DecisionRequest(
                        state_text=str(data["state_text"]),
                        instructions=str(data["instructions"]),
                        criteria=dict(data["criteria"]),
                        question_id=str(data.get("question_id") or "decision"),
                        question_type=str(data.get("question_type") or "choice"),
                        metadata=dict(data.get("metadata") or {}),
                    )
                    resp = client.decide(
                        req,
                        capture_wire=bool(data.get("capture_wire")),
                        context_meta=data.get("context_meta"),
                    )
                    self._send_json(200, _resp_to_dict(resp))
                except Exception as exc:
                    self._send_json(500, {"status": "judge_error", "error": f"{type(exc).__name__}: {exc}"})
                return

            if self.path == "/v1/decide_batch":
                try:
                    state_text = str(data["state_text"])
                    raw_qs = data.get("questions") or []
                    reqs = [
                        DecisionRequest(
                            state_text=state_text,
                            instructions=str(q["instructions"]),
                            criteria=dict(q["criteria"]),
                            question_id=str(q.get("question_id") or f"q_{i}"),
                            question_type=str(q.get("question_type") or "choice"),
                            metadata=dict(q.get("metadata") or {}),
                        )
                        for i, q in enumerate(raw_qs)
                    ]
                    resps = client.decide_batch(
                        reqs,
                        capture_wire=bool(data.get("capture_wire")),
                        context_meta=data.get("context_meta"),
                    )
                    self._send_json(200, {"responses": [_resp_to_dict(r) for r in resps]})
                except Exception as exc:
                    self._send_json(500, {"status": "judge_error", "error": f"{type(exc).__name__}: {exc}"})
                return

            if self.path == "/v1/mark_unknown_hold":
                try:
                    rid = str(data.get("request_id") or "").strip()
                    err = str(data.get("error") or "GATEWAY_IPC_UNKNOWN")
                    client.register_external_unknown_hold(
                        request_id=rid,
                        error=err,
                        context_meta=data.get("context_meta"),
                    )
                    self._send_json(200, {"ok": True, "request_id": rid})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return

            self._send_json(404, {"error": f"not_found: {self.path}"})

    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    return server


class GatewayJevDecisionClient(BaseDecisionClient):
    """Episode-side HTTP/1.1 Keep-Alive client talking to local 127.0.0.1 typesafe_jev_gateway."""

    model_slug: str = MODEL_ID
    model_family: str = "typesafe_jev"

    def __init__(self, base_url: str, *, timeout_s: float = 180.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError(f"Expected local http://127.0.0.1 URL, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.timeout_s = float(timeout_s)
        self._tls = threading.local()

    def _get_conn(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is None or conn.sock is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
            self._tls.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def _post_json(self, path: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
            "Connection": "keep-alive",
        }
        # Only reconnect if local loopback socket was closed idle BEFORE sending to upstream
        conn = self._get_conn()
        try:
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(raw)
        except Exception:
            self._reset_conn()
            raise

    def health(self) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15.0)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            return json.loads(resp.read().decode("utf-8", errors="replace"))
        finally:
            conn.close()

    def stats(self) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15.0)
        try:
            conn.request("GET", "/stats")
            resp = conn.getresponse()
            return json.loads(resp.read().decode("utf-8", errors="replace"))
        finally:
            conn.close()

    def _report_ipc_unknown_hold(
        self,
        reqs: Sequence[DecisionRequest],
        context_meta: Mapping[str, Any] | None,
        err_msg: str,
    ) -> tuple[str, bool]:
        """Compute exact deterministic request_id and register unknown_hold at gateway on loopback drop.

        Returns `(request_id, gateway_ack_ok)`. If gateway registration fails (e.g. gateway crashed),
        returns `gateway_ack_ok=False` so callers see unconfirmed registration (and gateway WAL
        crash-recovery promotes any dangling `sent` attempt on restart).
        """
        q_dict: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for idx, r in enumerate(reqs):
            qk = r.question_id if (r.question_id and r.question_id not in seen) else f"q_{idx}"
            seen.add(qk)
            q_dict[qk] = {"type": "choice", "instructions": r.instructions, "criteria": dict(r.criteria)}
        payload = {"model": MODEL_ID, "state": reqs[0].state_text, "questions": q_dict}
        meta = dict(context_meta or {})
        if not meta.get("stage") and reqs[0].metadata.get("stage"):
            meta["stage"] = reqs[0].metadata.get("stage")
        rid = build_deterministic_request_id(payload, meta)
        ack_ok = False
        try:
            body = json.dumps(
                {"request_id": rid, "error": err_msg, "context_meta": meta},
                ensure_ascii=False,
            ).encode("utf-8")
            conn = http.client.HTTPConnection(self.host, self.port, timeout=5.0)
            try:
                conn.request(
                    "POST",
                    "/v1/mark_unknown_hold",
                    body=body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                if int(resp.status) == 200:
                    ack_ok = bool(json.loads(raw).get("ok"))
            finally:
                conn.close()
        except Exception:
            ack_ok = False
        return rid, ack_ok

    def decide(
        self,
        req: DecisionRequest,
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> DecisionResponse:
        t0 = time.perf_counter()
        try:
            req.validate()
            status, data = self._post_json(
                "/v1/decide",
                {
                    "state_text": req.state_text,
                    "question_id": req.question_id,
                    "question_type": req.question_type,
                    "instructions": req.instructions,
                    "criteria": dict(req.criteria),
                    "metadata": dict(req.metadata),
                    "capture_wire": bool(capture_wire),
                    "context_meta": dict(context_meta or {}),
                },
            )
            if status != 200:
                return DecisionResponse(
                    status=str(data.get("status") or "judge_error"),
                    model_slug=MODEL_ID,
                    model_family="typesafe_jev",
                    choice=None,
                    probabilities={},
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=str(data.get("error") or f"GATEWAY_HTTP_{status}"),
                )
            return _dict_to_resp(data)
        except Exception as exc:
            err_msg = f"GATEWAY_IPC_UNKNOWN: {type(exc).__name__}: {exc}"
            rid, ack_ok = self._report_ipc_unknown_hold([req], context_meta, err_msg)
            ack_note = "gateway_hold_ack=true" if ack_ok else "gateway_hold_ack=false_WAL_RECOVERY_REQUIRED"
            return DecisionResponse(
                status="unknown_hold",
                model_slug=MODEL_ID,
                model_family="typesafe_jev",
                choice=None,
                probabilities={},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=f"{err_msg} (request_id={rid}, {ack_note})",
            )

    def decide_batch(
        self,
        reqs: Sequence[DecisionRequest],
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> list[DecisionResponse]:
        if not reqs:
            return []
        t0 = time.perf_counter()
        try:
            for r in reqs:
                r.validate()
            state_text = reqs[0].state_text
            status, data = self._post_json(
                "/v1/decide_batch",
                {
                    "state_text": state_text,
                    "questions": [
                        {
                            "question_id": r.question_id,
                            "question_type": r.question_type,
                            "instructions": r.instructions,
                            "criteria": dict(r.criteria),
                            "metadata": dict(r.metadata),
                        }
                        for r in reqs
                    ],
                    "capture_wire": bool(capture_wire),
                    "context_meta": dict(context_meta or {}),
                },
            )
            if status != 200 or not isinstance(data.get("responses"), list):
                err = str(data.get("error") or f"GATEWAY_BATCH_HTTP_{status}")
                return [
                    DecisionResponse(
                        status="judge_error",
                        model_slug=MODEL_ID,
                        model_family="typesafe_jev",
                        choice=None,
                        probabilities={},
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        error=err,
                    )
                    for _ in reqs
                ]
            return [_dict_to_resp(x) for x in data["responses"]]
        except Exception as exc:
            err_msg = f"GATEWAY_BATCH_IPC_UNKNOWN: {type(exc).__name__}: {exc}"
            rid, ack_ok = self._report_ipc_unknown_hold(reqs, context_meta, err_msg)
            ack_note = "gateway_hold_ack=true" if ack_ok else "gateway_hold_ack=false_WAL_RECOVERY_REQUIRED"
            return [
                DecisionResponse(
                    status="unknown_hold",
                    model_slug=MODEL_ID,
                    model_family="typesafe_jev",
                    choice=None,
                    probabilities={},
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=f"{err_msg} (request_id={rid}, {ack_note})",
                )
                for _ in reqs
            ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run local 127.0.0.1 TypeSafe Jev 1.14 gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=19814)
    ap.add_argument("--ledger-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--max-inflight", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    client = TypeSafeJevClient(
        ledger_dir=args.ledger_dir,
        key_file=args.key_file,
        timeout_s=args.timeout,
        max_inflight=args.max_inflight,
    )
    server = build_gateway_server(client, host=args.host, port=args.port)
    print(
        json.dumps(
            {
                "status": "listening",
                "host": args.host,
                "port": server.server_address[1],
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
