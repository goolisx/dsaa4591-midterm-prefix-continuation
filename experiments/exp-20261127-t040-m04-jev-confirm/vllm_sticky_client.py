"""Sticky GPU-affinity + Keep-Alive vLLM client for frozen Qwen/Qwen3.5-4B Profile N (T-040).

Zero-behavior-drift acceleration over T-036 `vllm_executor_client.py` (approved_design_spec.md §2 & §5):
- Exact same Profile N parameters (`enable_thinking=False`, `temperature=0.7`, `top_p=0.8`,
  `top_k=20`, `max_tokens=1024`, `tool_choice="auto"`) and exact same `_normalize_assistant_message`.
- Pins an episode to a single GPU replica (`pinned_endpoint_idx`) so vLLM Automatic Prefix Caching
  achieves ~100% KV-cache reuse across sequential turns and parallel microtree regens (instead of
  25% under 4-GPU round-robin), with thread-local HTTP/1.1 Keep-Alive connections.
"""

from __future__ import annotations

from copy import deepcopy
import http.client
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
if str(T036_DIR) not in sys.path:
    sys.path.insert(0, str(T036_DIR))

from vllm_executor_client import (  # type: ignore  # noqa: E402
    DEFAULT_EXECUTOR_MODEL,
    _normalize_assistant_message,
)


class StickyVLLMExecutorClient:
    """Thread-safe vLLM client with per-episode pinned GPU replica + HTTP/1.1 Keep-Alive."""

    def __init__(
        self,
        base_urls: Sequence[str],
        *,
        pinned_endpoint_idx: int | None = None,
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
        self.pinned_endpoint_idx = (
            int(pinned_endpoint_idx) % len(self.endpoints) if pinned_endpoint_idx is not None else 0
        )
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self._tls = threading.local()

    def _endpoint(self) -> tuple[str, int, str]:
        return self.endpoints[self.pinned_endpoint_idx]

    def _get_conn(self, host: str, port: int) -> http.client.HTTPConnection:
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
        return conn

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
        host, port, prefix = self._endpoint()
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
            "Connection": "keep-alive",
        }
        t0 = time.perf_counter()
        raw = ""
        status = 0
        # Local free vLLM over SSH tunnel: bounded reconnect backoff covers ~2-5s SSH tunnel restarts
        # without ever touching TypeSafe judge non-replay semantics.
        retry_delays = (1.0, 2.0, 3.0, 5.0, 8.0)
        for attempt in range(len(retry_delays) + 1):
            conn = self._get_conn(host, port)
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
                ConnectionRefusedError,
                ConnectionResetError,
                BrokenPipeError,
                TimeoutError,
            ):
                self._close_conn()
                if attempt >= len(retry_delays):
                    raise
                time.sleep(retry_delays[attempt])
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
                "pinned_endpoint": f"{host}:{port}",
                "messages_count": len(body["messages"]),
                "tools_count": len(body.get("tools") or []),
                "system_tail": str(body["messages"][0].get("content") or "")[-600:] if body["messages"] else "",
            }
        return out
