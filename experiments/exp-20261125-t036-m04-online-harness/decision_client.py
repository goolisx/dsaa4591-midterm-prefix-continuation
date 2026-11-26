"""Canonical DecisionRequest protocol + per-model native input format adapters for T-036.

Strictly implements S1.5 approved_design_spec.md §1:
- Core M04 engine produces a model-agnostic structured `DecisionRequest` carrying
  both clean rendered `state_text` and optional `state_structured`, plus semantic
  non-bare `criteria` keys (explicitly guarded against Torchcast `_BARE_ID` stripping).
- Each model adapter (`clef`, `pplx`, `torchcast`, reserved `typesafe_jev`) maps
  the canonical request into THAT model's exact official native input format and
  preserves per-model wire telemetry (`native_wire_preview`, `native_input_tokens`,
  `native_option_order`, `native_format_version`) for S2.5 whitebox parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import math
import re
import time
import urllib.parse
from typing import Any, Mapping, Sequence


# Exact regex from torchcast_decision/prompt.py: if ALL keys match this bare-label pattern,
# Torchcast drops option IDs and displays descriptions alone. We forbid bare keys across all
# menus so every model sees identical, unambiguous semantic option labels.
TORCHCAST_BARE_ID_RE = re.compile(r"\(?(?:[a-z]|\d{1,3})[).]?|opt(?:ion)?[_ ]?\d{1,3}", re.IGNORECASE)

MODEL_FAMILY_BY_SLUG: dict[str, str] = {
    "cloudflare-clef-27b": "clef",
    "pplx-decider-flash-v1.3": "pplx",
    "torchcast-decision-31b": "torchcast",
    "jev-1.14.0": "typesafe_jev",
}


def validate_non_bare_criteria(criteria: Mapping[str, str]) -> None:
    """Reject bare option keys (e.g. A/B/1/2/option_1) that trigger Torchcast _BARE_ID stripping."""
    if len(criteria) < 2:
        raise ValueError(f"Decision criteria must have >= 2 options, got {len(criteria)}")
    keys = [str(k) for k in criteria.keys()]
    if all(TORCHCAST_BARE_ID_RE.fullmatch(k) for k in keys):
        raise ValueError(
            f"All option keys {keys!r} match bare-label pattern and would be stripped by Torchcast prompt.py; "
            "use semantic option IDs (e.g., branch_a0, branch_adv_1, PASS, COMPLETE)."
        )


def deterministic_argmax(probs: Mapping[str, float]) -> tuple[str, dict[str, float]]:
    """Normalize and return deterministic argmax (ties break by first key order)."""
    keys = list(probs.keys())
    if len(keys) < 2:
        raise ValueError(f"Need >= 2 probabilities, got {len(keys)}")
    vals = [float(probs[k]) for k in keys]
    if not all(math.isfinite(v) and v >= 0.0 for v in vals):
        raise ValueError("Non-finite or negative probabilities")
    total = sum(vals)
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError(f"Invalid probability sum: {total}")
    norm = [v / total for v in vals]
    best_idx = max(range(len(keys)), key=lambda i: (norm[i], -i))
    return keys[best_idx], {k: v for k, v in zip(keys, norm)}


@dataclass(frozen=True)
class DecisionRequest:
    state_text: str
    instructions: str
    criteria: dict[str, str]
    question_id: str = "decision"
    question_type: str = "choice"
    state_structured: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.state_text, str) or not self.state_text.strip():
            raise ValueError("DecisionRequest.state_text must be a non-empty string")
        if self.question_type != "choice":
            raise ValueError(f"Unsupported question_type={self.question_type!r}; expected 'choice'")
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError("DecisionRequest.instructions must be non-empty")
        validate_non_bare_criteria(self.criteria)


@dataclass(frozen=True)
class DecisionResponse:
    status: str
    model_slug: str
    model_family: str
    choice: str | None
    probabilities: dict[str, float]
    latency_ms: float
    raw_logits: dict[str, float] | None = None
    native_wire: dict[str, Any] | None = None
    error: str | None = None


def build_native_model_payload(model_family: str, req: DecisionRequest) -> dict[str, Any]:
    """Translate canonical DecisionRequest into the target model's exact official native schema.

    Each model family uses its own verified official serving schema:
    - `clef`: Cloudflare/clef `joint_schema_model.encode_record` record dict
      (note: `encode_record` internally sorts `criteria` keys alphabetically and wraps with
      Qwen3.8 `<|im_start|>system ... STATE: ... SCHEMA FIELDS: ... JOINT SCHEMA DECISIONS:`).
    - `pplx`: Perplexity `pplx_decider.Decider.decide` request dict (`mode="separate"`, preserves
      caller option order inside isolated `Context` segments).
    - `torchcast`: Torchcast `TorchcastDecision.decide(state, questions)` pair wrapped as
      `{"state": ..., "questions": ...}` under `torchcast_gemma4_v1` (`Evidence: ... Options: A) ...`),
      with non-bare option IDs guaranteed by `req.validate()`.
    - `typesafe_jev`: Reserved TypeSafe `jev-1.14.0` `/v1/systemone` payload schema (NOT called in Stage 2).
    """
    req.validate()
    q_obj = {
        "type": req.question_type,
        "instructions": req.instructions,
        "criteria": dict(req.criteria),
    }
    if model_family == "clef":
        return {
            "native_format_version": "cloudflare_clef_joint_schema_v1",
            "record": {
                "state": req.state_text,
                "questions": {req.question_id: q_obj},
            },
            "expected_native_option_order": sorted(req.criteria.keys()),
        }
    if model_family == "pplx":
        return {
            "native_format_version": "pplx_decider_separate_v1.3",
            "request": {
                "state": req.state_text,
                "questions": {req.question_id: q_obj},
            },
            "expected_native_option_order": list(req.criteria.keys()),
        }
    if model_family == "torchcast":
        return {
            "native_format_version": "torchcast_gemma4_v1",
            "state": req.state_text,
            "questions": {req.question_id: q_obj},
            "expected_native_option_order": list(req.criteria.keys()),
        }
    if model_family == "typesafe_jev":
        return {
            "native_format_version": "typesafe_systemone_jev_1.14.0",
            "payload": {
                "model": "jev-1.14.0",
                "state": req.state_text,
                "questions": {req.question_id: q_obj},
            },
            "expected_native_option_order": list(req.criteria.keys()),
        }
    raise ValueError(f"Unknown decision model family: {model_family!r}")


class BaseDecisionClient:
    model_slug: str = "mock"
    model_family: str = "mock"

    def decide(self, req: DecisionRequest, *, capture_wire: bool = False) -> DecisionResponse:
        raise NotImplementedError


class LocalDecisionHTTPClient(BaseDecisionClient):
    """HTTP client talking to `local_decision_server.py` (one persistent server per native Judge)."""

    def __init__(
        self,
        base_url: str,
        *,
        model_slug: str,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"Expected local http:// URL, got {base_url!r}")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.path_prefix = parsed.path.rstrip("/")
        self.model_slug = model_slug
        self.model_family = MODEL_FAMILY_BY_SLUG[model_slug]
        self.timeout_s = float(timeout_s)

    def health(self) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=min(15.0, self.timeout_s))
        try:
            conn.request("GET", f"{self.path_prefix}/health")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"Health check failed HTTP {resp.status}: {raw}")
            return json.loads(raw)
        finally:
            conn.close()

    def decide(self, req: DecisionRequest, *, capture_wire: bool = False) -> DecisionResponse:
        t0 = time.perf_counter()
        try:
            req.validate()
            # Pre-check per-model native schema contract client-side before sending over wire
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
            payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
            try:
                conn.request(
                    "POST",
                    f"{self.path_prefix}/v1/decide",
                    body=payload_bytes,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(payload_bytes))},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
            finally:
                conn.close()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status != 200:
                return DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=f"HTTP_{resp.status}: {raw[:400]}",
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
            # Re-order probabilities back into canonical caller key order for deterministic downstream processing
            srv_probs = data.get("probabilities") or {}
            ordered_probs = {k: float(srv_probs[k]) for k in req.criteria.keys() if k in srv_probs}
            if len(ordered_probs) != len(req.criteria):
                missing = set(req.criteria.keys()) - set(ordered_probs.keys())
                return DecisionResponse(
                    status="error",
                    model_slug=self.model_slug,
                    model_family=self.model_family,
                    choice=None,
                    probabilities={},
                    latency_ms=elapsed_ms,
                    error=f"missing_option_probabilities: {sorted(missing)}",
                )
            choice, norm_probs = deterministic_argmax(ordered_probs)
            wire_info = data.get("native_wire") if capture_wire else None
            if capture_wire and isinstance(wire_info, dict):
                wire_info.setdefault("client_native_format_version", native_spec["native_format_version"])
            return DecisionResponse(
                status="ok",
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=choice,
                probabilities=norm_probs,
                latency_ms=float(data.get("latency_ms") or elapsed_ms),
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


class ReservedTypeSafeJevAdapter(BaseDecisionClient):
    """Reserved Stage-3 TypeSafe official Jev (jev-1.14.0) adapter interface.

    Explicitly disabled during Stage 2 ($0.00 Jev budget guarantee per approved_design_spec.md §1).
    """

    model_slug = "jev-1.14.0"
    model_family = "typesafe_jev"

    def decide(self, req: DecisionRequest, *, capture_wire: bool = False) -> DecisionResponse:
        raise RuntimeError(
            "TYPESAFE_JEV_DISABLED_IN_STAGE2: Stage 2 (T-036) is locked to local open-weight judges ($0.00 Jev spend)."
        )
