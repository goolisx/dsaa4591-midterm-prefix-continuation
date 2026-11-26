"""Lightweight OpenAI-compatible vLLM client for frozen Qwen/Qwen3.5-4B Profile N (T-036).

Strictly matches project Profile N baseline (`local_client.py`):
- `enable_thinking: False` (ZERO `<think>` injection preserving unmodified raw context).
- `temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024` with deterministic per-step seed.
- Never forces `tool_choice` (always `auto` when tools are present, per approved_design_spec.md §4).
- Strips any leaked reasoning fields before returning public assistant message.
- Supports round-robin multi-endpoint load balancing across multiple vLLM replicas.
"""

from __future__ import annotations

from copy import deepcopy
import http.client
import json
import threading
import time
import urllib.parse
from typing import Any, Mapping, Sequence


DEFAULT_EXECUTOR_MODEL = "Qwen/Qwen3.5-4B"


def _normalize_assistant_message(raw_msg: Mapping[str, Any]) -> dict[str, Any]:
    """Return clean public assistant message with zero reasoning fields."""
    content = str(raw_msg.get("content") or "")
    out: dict[str, Any] = {"role": "assistant", "content": content}
    raw_tcs = raw_msg.get("tool_calls") or []
    clean_tcs: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        tname = str(fn.get("name") or "")
        targs = fn.get("arguments")
        if not isinstance(targs, str):
            targs = json.dumps(targs if targs is not None else {}, ensure_ascii=False)
        if tname:
            clean_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {"name": tname, "arguments": targs},
                }
            )
    if clean_tcs:
        out["tool_calls"] = clean_tcs
    return out


class VLLMExecutorClient:
    """Thread-safe multi-replica HTTP client for frozen Qwen3.5-4B Profile N."""

    def __init__(
        self,
        base_urls: Sequence[str],
        *,
        model: str = DEFAULT_EXECUTOR_MODEL,
        timeout_s: float = 180.0,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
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
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self._rr_lock = threading.Lock()
        self._rr_idx = 0

    def _next_endpoint(self) -> tuple[str, int, str]:
        with self._rr_lock:
            ep = self.endpoints[self._rr_idx % len(self.endpoints)]
            self._rr_idx += 1
            return ep

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        seed: int = 0,
        capture_wire: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [deepcopy(dict(m)) for m in messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": int(seed),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = [deepcopy(dict(t)) for t in tools]
            body["tool_choice"] = "auto"

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        host, port, prefix = self._next_endpoint()
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
        try:
            conn.request(
                "POST",
                f"{prefix}/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
        finally:
            conn.close()
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status != 200:
            raise RuntimeError(f"vLLM HTTP {resp.status} ({host}:{port}): {raw[:500]}")
        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"vLLM empty choices: {raw[:300]}")
        msg = _normalize_assistant_message(choices[0].get("message") or {})
        out: dict[str, Any] = {
            "model": data.get("model") or self.model,
            "message": msg,
            "usage": data.get("usage") or {},
            "latency_ms": lat_ms,
        }
        if capture_wire:
            out["_request_wire"] = {
                "model": body["model"],
                "tool_choice": body.get("tool_choice"),
                "enable_thinking": False,
                "seed": body["seed"],
                "messages_count": len(body["messages"]),
                "tools_count": len(body.get("tools") or []),
                "system_tail": str(body["messages"][0].get("content") or "")[-600:] if body["messages"] else "",
            }
        return out
