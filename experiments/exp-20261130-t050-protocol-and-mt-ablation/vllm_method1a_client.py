"""Method 1A Single-Token Logprob Passive Discrete DecisionClient (`VLLMMethod1ADecisionClient`) for T-050.

Strictly implements S1.5 `approved_design_spec.md` (`d6ab72ce...`) §2.1.3 & §2.2.3:
- Uses frozen `vllm_baseline_runner.build_method1a_prompt` and `softmax_logits` (`T-035`).
- Queries the pinned `vLLM` OpenAI `/v1/chat/completions` endpoint with `max_tokens=1`, `temperature=0.0`,
  `logprobs=True`, `top_logprobs=len(subset)`, `chat_template_kwargs={"enable_thinking": False}`, and
  `structured_outputs={"choice": subset}` (`K <= 20` single call; `K > 20` shared-anchor `A` chunked by 19).
- Maps deterministic `vLLM HTTP 400` context-window `input_tokens` overflow to `status="model_contract_error"`.
- Zero free-text generation tokens; preserves full untruncated `wire_requests` when `capture_wire=True`.
"""

from __future__ import annotations

import http.client
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
import urllib.parse

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(EXP_DIR), str(T036_DIR), str(T035_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decision_client import BaseDecisionClient, DecisionRequest, DecisionResponse, deterministic_argmax  # type: ignore  # noqa: E402
from t050_frozen_guard import FROZEN_M1A_FAMILY, is_vllm_context_overflow_msg  # noqa: E402
from vllm_baseline_runner import build_method1a_prompt, softmax_logits  # type: ignore  # noqa: E402


class _VLLMHTTPStatusError(RuntimeError):
    def __init__(self, status_code: int, body_text: str) -> None:
        super().__init__(f"vLLM HTTP {status_code}: {body_text}")
        self.status_code = int(status_code)
        self.body_text = body_text


class VLLMMethod1ADecisionClient(BaseDecisionClient):
    """Passive discrete Judge client querying frozen Qwen3.5 Executor via Method 1A single-token logprobs."""

    model_family: str = FROZEN_M1A_FAMILY

    def __init__(
        self,
        vllm_urls: Sequence[str],
        *,
        pinned_endpoint_idx: int = 0,
        executor_slug: str,
        served_model_name: str,
        timeout_s: float = 180.0,
    ) -> None:
        urls = [u.strip().rstrip("/") for u in vllm_urls if u.strip()]
        if not urls:
            raise ValueError("vllm_urls must be non-empty")
        self.vllm_urls = urls
        self.pinned_url = urls[int(pinned_endpoint_idx) % len(urls)]
        parsed = urllib.parse.urlparse(self.pinned_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"Expected local http:// vLLM URL, got {self.pinned_url!r}")
        self.host = parsed.hostname
        self.port = int(parsed.port or 80)
        self.path_prefix = parsed.path.rstrip("/")
        self.model_slug = str(executor_slug)
        self.served_model_name = str(served_model_name)
        self.timeout_s = float(timeout_s)
        self._local = threading.local()

    def _post_chat_completions(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        path = f"{self.path_prefix}/v1/chat/completions" if not self.path_prefix.endswith("/v1") else f"{self.path_prefix}/chat/completions"
        for attempt in range(6):
            conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
            if conn is None:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
                self._local.conn = conn
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                if resp.status != 200:
                    raise _VLLMHTTPStatusError(resp.status, raw[:600])
                return json.loads(raw)
            except _VLLMHTTPStatusError:
                try:
                    conn.close()
                except Exception:
                    pass
                self._local.conn = None
                raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                self._local.conn = None
                if attempt == 5:
                    raise
                time.sleep(min(4.0, 0.4 * (2 ** attempt)))
        raise RuntimeError("unreachable")

    def decide(
        self,
        req: DecisionRequest,
        *,
        capture_wire: bool = False,
        context_meta: Mapping[str, Any] | None = None,
    ) -> DecisionResponse:
        _ = context_meta
        t0 = time.perf_counter()
        wire_requests: list[dict[str, Any]] = []
        prompt_tokens_sum = 0
        completion_tokens_sum = 0
        try:
            req.validate()
            prompt, keys, labels = build_method1a_prompt(
                req.state_text,
                {"instructions": req.instructions, "criteria": req.criteria},
            )

            def _score_subset(subset: list[str]) -> dict[str, float]:
                nonlocal prompt_tokens_sum, completion_tokens_sum
                payload = {
                    "model": self.served_model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": len(subset),
                    "chat_template_kwargs": {"enable_thinking": False},
                    "structured_outputs": {"choice": list(subset)},
                }
                if capture_wire:
                    wire_requests.append(payload)
                resp = self._post_chat_completions(payload)
                u = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
                prompt_tokens_sum += int(u.get("prompt_tokens") or 0)
                completion_tokens_sum += int(u.get("completion_tokens") or 0)
                lp_items = (
                    ((resp["choices"][0].get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs")
                    or []
                )
                found: dict[str, float] = {}
                for entry in lp_items:
                    tk = str(entry.get("token") or "")
                    if tk in subset and tk not in found:
                        val = float(entry["logprob"])
                        if math.isfinite(val):
                            found[tk] = val
                if not found:
                    raise RuntimeError("EMPTY_TOP_LOGPROBS")
                floor_lp = min(found.values()) - 12.0
                return {s: found.get(s, floor_lp) for s in subset}

            if len(labels) <= 20:
                raw_lp = _score_subset(labels)
                http_calls = 1
            else:
                anchor = labels[0]
                raw_lp = {anchor: 0.0}
                rest = labels[1:]
                http_calls = 0
                for pos in range(0, len(rest), 19):
                    chunk = [anchor, *rest[pos : pos + 19]]
                    sub_lp = _score_subset(chunk)
                    http_calls += 1
                    base_lp = sub_lp[anchor]
                    for tk in chunk[1:]:
                        raw_lp[tk] = sub_lp[tk] - base_lp

            logit_vec = [raw_lp[lbl] for lbl in labels]
            probs_vec = softmax_logits(logit_vec)
            ordered_probs = {k: p for k, p in zip(keys, probs_vec)}
            choice, norm_probs = deterministic_argmax(ordered_probs)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            native_wire: dict[str, Any] = {
                "native_format_version": "vllm_method1a_single_token_v1",
                "endpoint": f"{self.host}:{self.port}",
                "served_model_name": self.served_model_name,
                "k_options": len(keys),
                "http_calls": http_calls,
                "prompt_tokens": prompt_tokens_sum,
                "completion_tokens": completion_tokens_sum,
            }
            if capture_wire:
                native_wire["label_to_key"] = {lbl: k for lbl, k in zip(labels, keys)}
                native_wire["wire_requests"] = wire_requests

            return DecisionResponse(
                status="ok",
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=choice,
                probabilities=norm_probs,
                latency_ms=elapsed_ms,
                raw_logits={k: float(v) for k, v in zip(keys, logit_vec)},
                native_wire=native_wire,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = f"{type(exc).__name__}: {exc}"
            err_status = "model_contract_error" if is_vllm_context_overflow_msg(err_msg) else "error"
            native_wire_err: dict[str, Any] = {
                "native_format_version": "vllm_method1a_single_token_v1",
                "endpoint": f"{self.host}:{self.port}",
                "served_model_name": self.served_model_name,
                "prompt_tokens": prompt_tokens_sum,
                "completion_tokens": completion_tokens_sum,
            }
            if capture_wire and wire_requests:
                native_wire_err["wire_requests"] = wire_requests
            return DecisionResponse(
                status=err_status,
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=None,
                probabilities={},
                latency_ms=elapsed_ms,
                native_wire=native_wire_err,
                error=err_msg,
            )
