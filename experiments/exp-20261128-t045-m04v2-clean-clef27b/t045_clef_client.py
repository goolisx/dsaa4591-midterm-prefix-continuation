"""Local HTTP Decision Client for T-045 (`cloudflare-clef-27b`, `$0.00` external API).

Strictly enforces S1.5 approved_design_spec.md (`4556d4b0...`) §2.2 & §3.3:
- Locked exclusively to local `http://` endpoint hosting `cloudflare-clef-27b` (`model_family == "clef"`).
- Supports both single-question `decide()` (`/v1/decide`) and native Clef `JointSchemaHead`
  multi-question `decide_batch()` (`/v1/decide_batch`) sharing one byte-identical `state_text`.
- Bounded transport-only reconnect (`max_retries=3`) strictly for local SSH-tunnel connection drops
  (`ConnectionResetError`, `RemoteDisconnected`, `BadStatusLine`, `BrokenPipeError`, `ConnectionRefusedError`);
  never retries HTTP 4xx/5xx or timeouts, and never talks to any external paid API.
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import time
import urllib.parse
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
if str(T036_DIR) not in sys.path:
    sys.path.insert(0, str(T036_DIR))

from decision_client import (  # type: ignore  # noqa: E402
    BaseDecisionClient,
    DecisionRequest,
    DecisionResponse,
    build_native_model_payload,
    deterministic_argmax,
)
from t045_frozen_guard import FROZEN_JUDGE_FAMILY, FROZEN_JUDGE_SLUG  # noqa: E402

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRANSPORT_RETRY_EXCS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionRefusedError,
)


class LocalClefDecisionClient(BaseDecisionClient):
    """HTTP client talking exclusively to local `t045_clef_decision_server.py`."""

    model_slug: str = FROZEN_JUDGE_SLUG
    model_family: str = FROZEN_JUDGE_FAMILY

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 180.0,
        max_transport_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"Expected local http:// URL, got {base_url!r}")
        if parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"T045_LOCAL_CLEF_ONLY: refusing non-loopback judge host {parsed.hostname!r} "
                "(must route through local SSH tunnel to 127.0.0.1/localhost)"
            )
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.path_prefix = parsed.path.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_transport_retries = max(0, int(max_transport_retries))

    def _post_json(self, endpoint_path: str, body: Mapping[str, Any]) -> tuple[int, str]:
        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload_bytes)),
            "Connection": "close",
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_transport_retries + 1):
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
            try:
                conn.request("POST", f"{self.path_prefix}{endpoint_path}", body=payload_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), raw
            except _TRANSPORT_RETRY_EXCS as exc:
                last_exc = exc
                if attempt >= self.max_transport_retries:
                    raise
                time.sleep(min(0.25 * (2**attempt), 2.0))
            finally:
                conn.close()
        assert last_exc is not None
        raise last_exc

    def health(self) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=min(15.0, self.timeout_s))
        try:
            conn.request("GET", f"{self.path_prefix}/health")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"Clef health check failed HTTP {resp.status}: {raw}")
            data = json.loads(raw)
        finally:
            conn.close()
        if data.get("model_slug") != FROZEN_JUDGE_SLUG or data.get("model_family") != FROZEN_JUDGE_FAMILY:
            raise RuntimeError(
                f"T045_CLEF_IDENTITY_MISMATCH: expected {FROZEN_JUDGE_SLUG}/{FROZEN_JUDGE_FAMILY}, "
                f"got {data.get('model_slug')!r}/{data.get('model_family')!r}"
            )
        if not data.get("supports_decide_batch"):
            raise RuntimeError("T045_CLEF_SERVER_MISSING_DECIDE_BATCH")
        return data

    def decide(
        self,
        req: DecisionRequest,
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> DecisionResponse:
        del context_meta  # unused for local $0 Clef server
        t0 = time.perf_counter()
        try:
            req.validate()
            native_spec = build_native_model_payload(self.model_family, req)
            body = {
                "model_slug": self.model_slug,
                "model_family": self.model_family,
                "state_text": req.state_text,
                "question_id": req.question_id,
                "question_type": req.question_type,
                "instructions": req.instructions,
                "criteria": dict(req.criteria),
                "capture_wire": bool(capture_wire),
            }
            status, raw = self._post_json("/v1/decide", body)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if status != 200:
                return DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=f"HTTP_{status}: {raw[:400]}",
                )
            data = json.loads(raw)
            if data.get("status") != "ok":
                return DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=str(data.get("error") or "server_error"),
                )
            srv_probs = data.get("probabilities") or {}
            ordered_probs = {k: float(srv_probs[k]) for k in req.criteria.keys() if k in srv_probs}
            if len(ordered_probs) != len(req.criteria):
                missing = sorted(set(req.criteria.keys()) - set(ordered_probs.keys()))
                return DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=f"missing_option_probabilities: {missing}",
                )
            choice, norm_probs = deterministic_argmax(ordered_probs)
            wire_info = data.get("native_wire") if capture_wire else {}
            if isinstance(wire_info, dict):
                if capture_wire:
                    wire_info.setdefault("client_native_format_version", native_spec["native_format_version"])
                wire_info.setdefault("question_id", req.question_id)
                wire_info["server_infer_ms"] = float(data.get("latency_ms") or 0.0)
                wire_info["queue_wait_ms"] = float(data.get("queue_wait_ms") or 0.0)
            return DecisionResponse(
                status="ok",
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=choice,
                probabilities=norm_probs,
                latency_ms=elapsed_ms,
                raw_logits=data.get("raw_logits"),
                native_wire=wire_info,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return DecisionResponse(
                status="error",
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=None,
                probabilities={},
                latency_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            )

    def decide_batch(
        self,
        reqs: Sequence[DecisionRequest],
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> list[DecisionResponse]:
        del context_meta
        if not reqs:
            return []
        t0 = time.perf_counter()
        try:
            shared_state = reqs[0].state_text
            seen_qids: set[str] = set()
            q_payloads: list[dict[str, Any]] = []
            native_specs: list[dict[str, Any]] = []
            for r in reqs:
                r.validate()
                if r.state_text != shared_state:
                    raise ValueError("DECIDE_BATCH_STATE_MISMATCH: all batched requests must share identical base_state")
                if r.question_id in seen_qids:
                    raise ValueError(f"DECIDE_BATCH_DUPLICATE_QID: {r.question_id!r}")
                seen_qids.add(r.question_id)
                native_specs.append(build_native_model_payload(self.model_family, r))
                q_payloads.append(
                    {
                        "question_id": r.question_id,
                        "question_type": r.question_type,
                        "instructions": r.instructions,
                        "criteria": dict(r.criteria),
                    }
                )

            body = {
                "model_slug": self.model_slug,
                "model_family": self.model_family,
                "state_text": shared_state,
                "questions": q_payloads,
                "capture_wire": bool(capture_wire),
            }
            status, raw = self._post_json("/v1/decide_batch", body)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if status != 200:
                err = f"HTTP_{status}: {raw[:400]}"
                return [
                    DecisionResponse(
                        status="error",
                        model_slug=self.model_slug,
                        model_family=self.model_family,
                        choice=None,
                        probabilities={},
                        latency_ms=elapsed_ms,
                        error=err,
                    )
                    for _ in reqs
                ]
            data = json.loads(raw)
            if data.get("status") != "ok":
                err = str(data.get("error") or "server_error")
                return [
                    DecisionResponse(
                        status="error",
                        model_slug=self.model_slug,
                        model_family=self.model_family,
                        choice=None,
                        probabilities={},
                        latency_ms=elapsed_ms,
                        error=err,
                    )
                    for _ in reqs
                ]
            results = data.get("results") or []
            if len(results) != len(reqs):
                err = f"BATCH_RESULT_LEN_MISMATCH: expected {len(reqs)}, got {len(results)}"
                return [
                    DecisionResponse(
                        status="error",
                        model_slug=self.model_slug,
                        model_family=self.model_family,
                        choice=None,
                        probabilities={},
                        latency_ms=elapsed_ms,
                        error=err,
                    )
                    for _ in reqs
                ]

            srv_infer_ms = float(data.get("latency_ms") or 0.0)
            srv_queue_ms = float(data.get("queue_wait_ms") or 0.0)
            out: list[DecisionResponse] = []
            for r, nspec, item in zip(reqs, native_specs, results):
                if str(item.get("question_id")) != r.question_id:
                    out.append(
                        DecisionResponse(
                            status="error",
                            model_slug=self.model_slug,
                            model_family=self.model_family,
                            choice=None,
                            probabilities={},
                            latency_ms=elapsed_ms,
                            error=f"BATCH_QID_MISMATCH: expected {r.question_id!r}, got {item.get('question_id')!r}",
                        )
                    )
                    continue
                srv_probs = item.get("probabilities") or {}
                ordered_probs = {k: float(srv_probs[k]) for k in r.criteria.keys() if k in srv_probs}
                if len(ordered_probs) != len(r.criteria):
                    missing = sorted(set(r.criteria.keys()) - set(ordered_probs.keys()))
                    out.append(
                        DecisionResponse(
                            status="error",
                            model_slug=self.model_slug,
                            model_family=self.model_family,
                            choice=None,
                            probabilities={},
                            latency_ms=elapsed_ms,
                            error=f"missing_option_probabilities: {missing}",
                        )
                    )
                    continue
                choice, norm_probs = deterministic_argmax(ordered_probs)
                wire_info = item.get("native_wire") if capture_wire else {}
                if isinstance(wire_info, dict):
                    if capture_wire:
                        wire_info.setdefault("client_native_format_version", nspec["native_format_version"])
                    wire_info.setdefault("question_id", r.question_id)
                    wire_info["server_infer_ms"] = srv_infer_ms
                    wire_info["queue_wait_ms"] = srv_queue_ms
                out.append(
                    DecisionResponse(
                        status="ok",
                        model_slug=self.model_slug,
                        model_family=self.model_family,
                        choice=choice,
                        probabilities=norm_probs,
                        latency_ms=elapsed_ms,
                        raw_logits=item.get("raw_logits"),
                        native_wire=wire_info,
                    )
                )
            return out
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = f"{type(exc).__name__}: {exc}"
            return [
                DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=err,
                )
                for _ in reqs
            ]
