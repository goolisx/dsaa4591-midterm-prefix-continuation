"""Sticky GPU-affinity vLLM client for T-043 supporting Stage 1 controlled `tool_choice` & Stage 0 Thinking.

Strictly enforces S1.5 approved_design_spec.md (1326b857...) §2.2 & §2.4:
- Stage 1 (`enable_thinking=False`): frozen Profile N (`temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024`)
  with per-call `tool_choice_override` (`"auto"`, `"none"`, or `{"type": "function", "function": {"name": tool_i}}`).
- Stage 0 (`enable_thinking=True`): official Qwen3.5-4B Thinking presets:
  - `B4-Think-T1`: `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0`
  - `B4-Think-T2`: `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`
  with dynamic `max_tokens = min(32768, max(2048, max_model_len - est_prompt_tokens - 1024))` on `196608` context,
  stripping `reasoning_content` / `<think>` from persistent `message` while recording exact `reasoning_tokens`
  and `reasoning_chars` telemetry.
"""

from __future__ import annotations

from copy import deepcopy
import http.client
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
import urllib.parse
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
for _p in (str(T036_DIR), str(T040_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typesafe_jev_client import estimate_tokens  # type: ignore  # noqa: E402
from vllm_executor_client import DEFAULT_EXECUTOR_MODEL, _normalize_assistant_message  # type: ignore  # noqa: E402

_RESIDUAL_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", flags=re.DOTALL)

THINKING_PRESETS: dict[str, dict[str, Any]] = {
    "B4-Think-T1": {
        "enable_thinking": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    },
    "B4-Think-T2": {
        "enable_thinking": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
    },
}


def estimate_chat_prompt_tokens(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> int:
    raw = json.dumps({"messages": list(messages), "tools": list(tools or [])}, ensure_ascii=False)
    # Conservative 1.15x multiplier for ChatML/Jinja tool schema framing overhead
    return math.ceil(estimate_tokens(raw) * 1.15) + 256


class T043VLLMClient:
    """Thread-safe sticky-endpoint Keep-Alive vLLM client for Stage 1 & Stage 0."""

    def __init__(
        self,
        base_urls: Sequence[str],
        *,
        pinned_endpoint_idx: int | None = None,
        model: str = DEFAULT_EXECUTOR_MODEL,
        timeout_s: float = 360.0,
        max_tokens: int = 1024,
        max_model_len: int = 196608,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        enable_thinking: bool = False,
    ) -> None:
        if not base_urls:
            raise ValueError("At least one vLLM base_url is required")
        self.endpoints: list[tuple[str, int, str]] = []
        for u in base_urls:
            parsed = urllib.parse.urlparse(u.rstrip("/"))
            if parsed.scheme != "http" or not parsed.hostname:
                raise ValueError(f"Expected http:// URL, got {u!r}")
            prefix = parsed.path.rstrip("/")
            if not prefix.endswith("/v1"):
                prefix = f"{prefix}/v1"
            self.endpoints.append((parsed.hostname, parsed.port or 80, prefix))
        self.pinned_endpoint_idx = (
            int(pinned_endpoint_idx) % len(self.endpoints) if pinned_endpoint_idx is not None else 0
        )
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.max_model_len = int(max_model_len)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.presence_penalty = float(presence_penalty)
        self.enable_thinking = bool(enable_thinking)
        self._tls = threading.local()

    @classmethod
    def from_thinking_preset(
        cls,
        base_urls: Sequence[str],
        *,
        preset_arm: str,
        pinned_endpoint_idx: int | None = None,
        max_model_len: int = 196608,
    ) -> "T043VLLMClient":
        if preset_arm not in THINKING_PRESETS:
            raise ValueError(f"Unknown thinking preset arm: {preset_arm!r}")
        cfg = THINKING_PRESETS[preset_arm]
        return cls(
            base_urls,
            pinned_endpoint_idx=pinned_endpoint_idx,
            timeout_s=600.0,
            max_tokens=32768,
            max_model_len=max_model_len,
            temperature=float(cfg["temperature"]),
            top_p=float(cfg["top_p"]),
            top_k=int(cfg["top_k"]),
            presence_penalty=float(cfg["presence_penalty"]),
            enable_thinking=True,
        )

    def _endpoint(self) -> tuple[str, int, str]:
        return self.endpoints[self.pinned_endpoint_idx]

    def _get_conn(self, host: str, port: int) -> tuple[http.client.HTTPConnection, bool]:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        ep: tuple[str, int] | None = getattr(self._tls, "ep", None)
        if conn is not None and (ep != (host, port) or conn.sock is None):
            try:
                conn.close()
            except Exception:
                pass
            conn = None
            self._tls.conn = None
        if conn is None:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
            self._tls.conn = conn
            self._tls.ep = (host, port)
            return conn, False
        return conn, True

    def _close_conn(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        seed: int = 0,
        capture_wire: bool = False,
        tool_choice_override: str | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.enable_thinking and tool_choice_override is not None:
            raise ValueError("Stage 0 thinking mode must always run with native tool_choice='auto'")

        if self.enable_thinking:
            est_prompt = estimate_chat_prompt_tokens(messages, tools)
            eff_max_tokens = min(32768, max(2048, self.max_model_len - est_prompt - 1024))
        else:
            eff_max_tokens = self.max_tokens

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [deepcopy(dict(m)) for m in messages],
            "max_tokens": eff_max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": int(seed),
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if self.presence_penalty != 0.0:
            body["presence_penalty"] = self.presence_penalty

        if tools:
            body["tools"] = [deepcopy(dict(t)) for t in tools]
            if tool_choice_override is None:
                body["tool_choice"] = "auto"
            elif isinstance(tool_choice_override, str):
                body["tool_choice"] = tool_choice_override
            elif isinstance(tool_choice_override, Mapping):
                body["tool_choice"] = deepcopy(dict(tool_choice_override))
            else:
                raise TypeError(f"Unsupported tool_choice_override={tool_choice_override!r}")

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        host, port, prefix = self._endpoint()
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
            "Connection": "keep-alive",
        }
        t0 = time.perf_counter()
        raw = ""
        status = 0
        # Zero implicit generation retries: only if an already-idle Keep-Alive socket was closed by peer
        # (`was_reused=True`, never on `TimeoutError`) may we open one fresh socket; any timeout or fresh-socket
        # failure surfaces immediately so executor work is never silently re-run or undercounted.
        for attempt in range(2):
            conn, was_reused = self._get_conn(host, port)
            try:
                conn.request("POST", f"{prefix}/chat/completions", body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                status = int(resp.status)
                if str(resp.getheader("Connection") or "").lower() == "close":
                    self._close_conn()
                break
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                BrokenPipeError,
                ConnectionResetError,
            ):
                self._close_conn()
                if not was_reused or attempt >= 1:
                    raise
            except Exception:
                self._close_conn()
                raise

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if status != 200:
            raise RuntimeError(f"vLLM HTTP {status} ({host}:{port}): {raw[:500]}")
        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"vLLM empty choices: {raw[:300]}")
        raw_msg = choices[0].get("message") or {}
        reas_str = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
        msg = _normalize_assistant_message(raw_msg)
        # Strip any residual <think>...</think> wrapper from public message content per Qwen3.5 README #4
        if msg.get("content"):
            m_res = _RESIDUAL_THINK_RE.match(msg["content"])
            if m_res:
                reas_str = (reas_str + "\n" + m_res.group(1)).strip()
                msg["content"] = msg["content"][m_res.end() :]

        usage = dict(data.get("usage") or {})
        comp_details = usage.get("completion_tokens_details") or {}
        reas_tokens = int(comp_details.get("reasoning_tokens") or 0) if isinstance(comp_details, Mapping) else 0

        out: dict[str, Any] = {
            "model": data.get("model") or self.model,
            "message": msg,
            "usage": usage,
            "reasoning_tokens": reas_tokens,
            "reasoning_chars": len(reas_str),
            "latency_ms": lat_ms,
        }
        if capture_wire:
            last_msg = body["messages"][-1] if body["messages"] else {}
            first_msg = body["messages"][0] if body["messages"] else {}
            out["_request_wire"] = {
                "model": body["model"],
                "tool_choice": body.get("tool_choice"),
                "enable_thinking": self.enable_thinking,
                "temperature": body["temperature"],
                "top_p": body["top_p"],
                "top_k": body["top_k"],
                "presence_penalty": body.get("presence_penalty", 0.0),
                "max_tokens": body["max_tokens"],
                "seed": body["seed"],
                "pinned_endpoint": f"{host}:{port}",
                "messages_count": len(body["messages"]),
                "roles_sequence": [m.get("role") for m in body["messages"]],
                "tools_count": len(body.get("tools") or []),
                "head_role": first_msg.get("role"),
                "head_content_tail_preview": str(first_msg.get("content") or "")[-400:],
                "tail_role": last_msg.get("role"),
                "tail_content_preview": str(last_msg.get("content") or "")[-500:],
            }
        return out
