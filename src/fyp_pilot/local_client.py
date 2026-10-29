"""Standard-library vLLM client; no automatic retries or hidden prompt truncation.

Wire schemas checked against vLLM v0.32.0:
https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/entrypoints/serve/tokenize/protocol.py
https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/entrypoints/openai/chat_completion/protocol.py

``record(kind, payload)`` receives full requests/raw responses for private run
artifacts. Returned agent messages never contain provider reasoning fields.
Each client has one fixed profile. ``run_local_smoke`` makes four generations;
calling it once each for T and N gives the planned eight-generation smoke.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable


PROFILES = {
    "T": {"enable_thinking": True, "max_output_tokens": 4096,
          "temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "N": {"enable_thinking": False, "max_output_tokens": 1024,
          "temperature": 0.7, "top_p": 0.8, "top_k": 20},
}
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
NAMED_TOOL_CHOICE_MODELS = frozenset({"Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"})
NAMED_TOOL_CHOICE_TOKENIZATION = "same-template-named-choice-decoding-only-v1"


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(value) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _count(value) -> bool:
    return type(value) is int and value >= 0


class LocalClientError(RuntimeError):
    """Explicit failure with accounting metadata; raw bodies go only to record."""
    def __init__(self, code: str, *, usage=None, generated_tokens=None,
                 retryable=False, provider_metadata=None, public_response=None):
        super().__init__(code)
        self.code = code
        self.usage = deepcopy(usage) if isinstance(usage, dict) else None
        self.generated_tokens = generated_tokens
        self.retryable = retryable
        self.provider_metadata = deepcopy(provider_metadata or {})
        self.public_response = deepcopy(public_response)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


class LocalClient:
    def __init__(self, model: str, profile: str = "N", *,
                 base_url: str = "http://127.0.0.1:8000", timeout_s: float = 600,
                 record: Callable[[str, dict], None] | None = None,
                 opener=None, input_cap: int = 7680, max_model_len: int = 16384,
                 tokenizer_base_url: str | None = None):
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"} or parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("base_url must be a loopback HTTP origin without path or credentials")
        if not isinstance(model, str) or not model.strip() or profile not in PROFILES:
            raise ValueError("Specify a model name and profile T or N")
        if timeout_s <= 0 or type(input_cap) is not int or input_cap <= 0 or type(max_model_len) is not int or max_model_len <= input_cap:
            raise ValueError("Invalid timeout or context limits")
        self.model, self.profile = model, profile
        self.base_url, self.timeout_s = base_url.rstrip("/"), timeout_s
        self.input_cap, self.max_model_len = input_cap, max_model_len
        self.record = record
        self._open = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
        self._token_cache = OrderedDict()
        self._cache_lock = threading.Lock()
        if tokenizer_base_url is not None:
            local = urllib.parse.urlsplit(tokenizer_base_url)
            if (local.scheme != "http" or local.hostname != "127.0.0.1" or
                    local.path not in {"", "/"} or local.query or local.fragment or
                    local.username or local.password or not local.port):
                raise ValueError("tokenizer_base_url must be a loopback HTTP origin")
        self.tokenizer_base_url = tokenizer_base_url.rstrip("/") if tokenizer_base_url else None

    def _emit(self, kind, payload):
        if self.record is not None:
            self.record(kind, deepcopy(payload))

    def _post(self, path: str, payload: dict, *, origin: str | None = None,
              timeout_s: float | None = None) -> dict:
        body = _json(payload)
        request = urllib.request.Request((origin or self.base_url) + path, data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
        meta = {"endpoint": path, "request_sha256": hashlib.sha256(body).hexdigest()}
        if origin is not None:
            meta["tokenizer_backend"] = "local-pinned"
        self._emit("local_http_request", {**meta, "payload": payload})
        start = time.perf_counter()
        status, raw = None, b""
        try:
            try:
                response = self._open(request, timeout=self.timeout_s if timeout_s is None else timeout_s)
            except urllib.error.HTTPError as exc:
                response = exc
            with response:
                status = getattr(response, "status", None) or response.getcode()
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            meta.update(elapsed_seconds=time.perf_counter() - start, exception_type=type(exc).__name__)
            self._emit("local_http_error", meta)
            raise LocalClientError("local_network_error", retryable=True,
                generated_tokens=0 if path == "/tokenize" else None, provider_metadata=meta) from exc
        meta.update(status_code=status, elapsed_seconds=time.perf_counter() - start)
        self._emit("local_http_response", {**meta, "raw_body": raw.decode("utf-8", errors="replace"),
                                           "response_exceeded_size_limit": len(raw) > MAX_RESPONSE_BYTES})
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LocalClientError("local_response_too_large", provider_metadata=meta)
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeError):
            raise LocalClientError("local_response_not_json", provider_metadata=meta) from None
        if not isinstance(parsed, dict):
            raise LocalClientError("local_response_not_object", provider_metadata=meta)
        if status != 200 or parsed.get("error"):
            usage = parsed.get("usage")
            generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
            raise LocalClientError("local_http_error", usage=usage,
                generated_tokens=generated if _count(generated) else None,
                retryable=status in {408, 429, 500, 502, 503, 504}, provider_metadata=meta)
        return {"body": parsed, "metadata": meta}

    def _tool_choice(self, request: dict, tools):
        """Validate an optional selector without modifying the visible tool list."""
        if "tool_choice" not in request:
            return None
        choice = request["tool_choice"]
        if choice == "none" and not tools:
            # Explicit RESPOND transport: prevent the server's auto parser from
            # extracting a tool call and then dropping it because tools is empty.
            # No template change, output repair, or business execution is added.
            return choice
        if choice == "auto":
            if not tools:
                raise ValueError("tool_choice requires a nonempty tools list")
            return choice
        if not (isinstance(choice, dict) and set(choice) == {"type", "function"}
                and choice.get("type") == "function" and isinstance(choice.get("function"), dict)
                and set(choice["function"]) == {"name"}
                and isinstance(choice["function"]["name"], str) and choice["function"]["name"].strip()):
            raise ValueError("tool_choice must be auto or an exact named function selector")
        if self.model not in NAMED_TOOL_CHOICE_MODELS:
            raise ValueError("Named tool_choice template policy is unverified for this model")
        name = choice["function"]["name"]
        matches = sum(isinstance(tool, dict) and tool.get("type") == "function"
                      and isinstance(tool.get("function"), dict)
                      and tool["function"].get("name") == name for tool in tools or [])
        if matches != 1:
            raise ValueError("Named tool_choice must select exactly one defined tool")
        return deepcopy(choice)

    @staticmethod
    def _token_cache_key(payload, request):
        # The selector is not a tokenizer field. Keep explicit selectors distinct
        # in the cache even though the verified Qwen template is unchanged.
        return _hash({"template_payload": payload, "tool_choice": request["tool_choice"]}
                     if "tool_choice" in request else payload)

    def _template_payload(self, request: dict) -> dict:
        messages, tools = request.get("messages"), request.get("tools")
        if request.get("reply_decode_policy") is not None:
            if not (request["reply_decode_policy"] == "raw-nonthinking-v1"
                    and self.profile == "N" and self.model in NAMED_TOOL_CHOICE_MODELS
                    and not tools and request.get("tool_choice") == "none"):
                raise ValueError("raw reply decoding requires pinned nonthinking no-tool transport")
        if not isinstance(messages, list) or not messages or (tools is not None and not isinstance(tools, list)):
            raise ValueError("messages must be nonempty and tools must be a list")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError("Only text chat message objects are supported")
            if not isinstance(message.get("content"), (str, type(None))):
                raise ValueError("Multimodal message content is unsupported")
            if "reasoning" in message or "reasoning_content" in message:
                raise ValueError("Do not put provider reasoning in public chat history")
        payload = {"model": self.model, "messages": deepcopy(messages),
            "chat_template_kwargs": {"enable_thinking": PROFILES[self.profile]["enable_thinking"]},
            "add_generation_prompt": True, "continue_final_message": False, "add_special_tokens": False}
        if tools:
            payload["tools"] = deepcopy(tools)
        self._tool_choice(request, tools)
        # vLLM 0.32 TokenizeChatRequest has no tool_choice field. For the pinned
        # Qwen3.5 template, named choice affects constrained decoding only: keep
        # the complete messages/tools and exact template kwargs unchanged here.
        # generate() still rejects any measured/actual prompt-token mismatch.
        return payload

    def count_tokens(self, request: dict) -> int:
        """Count complete server-rendered messages+tools; runner applies its cap.

        The measured result is cached only to avoid a duplicate tokenization in
        generate(). Every explicit count_tokens call still performs a count.
        """
        payload = self._template_payload(request)
        result = None
        if self.tokenizer_base_url:
            try:
                from fyp_pilot.tokenizer_service import IDENTITY
                result = self._post("/tokenize", payload, origin=self.tokenizer_base_url,
                                    timeout_s=min(2.0, self.timeout_s))
                if result["body"].get("tokenizer_identity") != IDENTITY:
                    raise LocalClientError("local_tokenizer_identity_mismatch", generated_tokens=0)
            except LocalClientError as exc:
                # Counting has no inference side effects. Never retry generation.
                self._emit("local_tokenizer_fallback", {"reason": exc.code})
                result = None
        if result is None:
            result = self._post("/tokenize", payload)
        body = result["body"]
        count, maximum = body.get("count"), body.get("max_model_len")
        if not _count(count) or not _count(maximum) or maximum == 0:
            raise LocalClientError("invalid_tokenize_result", generated_tokens=0, provider_metadata=result["metadata"])
        if "tokens" in body and (not isinstance(body["tokens"], list) or len(body["tokens"]) != count):
            raise LocalClientError("invalid_tokenize_token_count", generated_tokens=0, provider_metadata=result["metadata"])
        key = self._token_cache_key(payload, request)
        if isinstance(request.get("tool_choice"), dict):
            self._emit("local_named_tool_choice_tokenization", {
                "strategy": NAMED_TOOL_CHOICE_TOKENIZATION, "model": self.model,
                "requested_tool_choice": request["tool_choice"], "tokenize_tool_choice_field_sent": False,
                "tokenizer_payload_sha256": _hash(payload), "cache_identity_sha256": key,
                "measured_input_tokens": count, "strict_actual_prompt_count_check": True})
        with self._cache_lock:
            self._token_cache[key] = (count, maximum)
            self._token_cache.move_to_end(key)
            while len(self._token_cache) > 256:
                self._token_cache.popitem(last=False)
        return count

    def generate(self, request: dict) -> dict:
        payload = self._template_payload(request)
        key = self._token_cache_key(payload, request)
        with self._cache_lock:
            measured = self._token_cache.get(key)
        if measured is None:
            self.count_tokens(request)
            with self._cache_lock:
                measured = self._token_cache[key]
        count, server_maximum = measured
        output_cap = request.get("max_output_tokens", PROFILES[self.profile]["max_output_tokens"])
        if type(output_cap) is not int or output_cap <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        preflight = {"measured_input_tokens": count, "authorized_output_tokens": output_cap,
                     "generation_dispatched": False, "profile": self.profile}
        if "input_tokens" in request and request["input_tokens"] != count:
            raise LocalClientError("token_count_changed", generated_tokens=0, provider_metadata=preflight)
        if count > self.input_cap:
            raise LocalClientError("input_tokens", generated_tokens=0, provider_metadata=preflight)
        if count + output_cap > min(self.max_model_len, server_maximum):
            raise LocalClientError("combined_tokens", generated_tokens=0, provider_metadata=preflight)
        payload.update({k: v for k, v in PROFILES[self.profile].items() if k not in {"enable_thinking", "max_output_tokens"}})
        payload.update(max_completion_tokens=output_cap, stream=False, n=1,
                       min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0,
                       return_token_ids=True)
        if "seed" in request:
            if type(request["seed"]) is not int:
                raise ValueError("seed must be an integer")
            payload["seed"] = request["seed"]
        if payload.get("tools"):
            payload["tool_choice"] = self._tool_choice(request, request.get("tools")) or "auto"
        elif request.get("tool_choice") == "none":
            payload["tool_choice"] = "none"
        # Do not force parallel_tool_calls=False or inject private reasoning.
        result = self._post("/v1/chat/completions", payload)
        body, metadata = result["body"], result["metadata"]
        usage = body.get("usage")
        metadata.update(requested_model=self.model, resolved_model=body.get("model"),
            response_id=body.get("id"), system_fingerprint=body.get("system_fingerprint"),
            profile=self.profile, measured_input_tokens=count, authorized_output_tokens=output_cap,
            generation_dispatched=True, raw_response_sha256=_hash(body))
        if isinstance(request.get("tool_choice"), dict):
            metadata.update(requested_tool_choice=deepcopy(request["tool_choice"]),
                tool_choice_tokenization_strategy=NAMED_TOOL_CHOICE_TOKENIZATION,
                tokenize_tool_choice_field_sent=False, strict_actual_prompt_count_check=True)

        def fail(code):
            generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
            public_response = None
            options = body.get("choices")
            if isinstance(options, list) and len(options) == 1 and isinstance(options[0], dict):
                candidate = options[0].get("message")
                if isinstance(candidate, dict):
                    safe_message = {k: deepcopy(candidate[k]) for k in ("role", "content", "tool_calls") if k in candidate}
                    text = safe_message.get("content")
                    if isinstance(text, str) and ("<think>" in text or "</think>" in text):
                        safe_message["content"] = None
                    public_response = {"message": safe_message, "usage": deepcopy(usage),
                                       "finish_reason": options[0].get("finish_reason")}
            self._emit("local_generation_rejected", {"code": code, "usage": usage, "provider_metadata": metadata})
            raise LocalClientError(code, usage=usage,
                generated_tokens=generated if _count(generated) else None, provider_metadata=metadata,
                public_response=public_response)

        if not isinstance(usage, dict) or "prompt_tokens" not in usage or "completion_tokens" not in usage:
            fail("missing_usage")
        if not _count(usage["prompt_tokens"]) or not _count(usage["completion_tokens"]):
            fail("invalid_usage")
        if usage["prompt_tokens"] > self.input_cap:
            fail("input_tokens")
        if usage["prompt_tokens"] != count:
            fail("tokenization_mismatch")
        if usage["completion_tokens"] > output_cap:
            fail("output_budget_exceeded")
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            fail("invalid_choices")
        choice = choices[0]
        metadata["finish_reason"] = choice.get("finish_reason")
        if isinstance(choice.get("token_ids"), list):
            metadata["generated_token_ids_sha256"] = _hash(choice["token_ids"])
        if choice.get("finish_reason") == "length":
            fail("output_limit_reached")
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            fail("incomplete_or_filtered_response")
        raw_message = choice.get("message")
        if not isinstance(raw_message, dict) or raw_message.get("role", "assistant") != "assistant":
            fail("invalid_assistant_message")
        content = raw_message.get("content")
        calls = raw_message.get("tool_calls") or []
        if not isinstance(content, (str, type(None))) or not isinstance(calls, list):
            fail("invalid_assistant_message")
        metadata["reasoning_fields"] = {k: {"characters": len(raw_message[k]), "sha256": _hash(raw_message[k])}
            for k in ("reasoning", "reasoning_content") if isinstance(raw_message.get(k), str)}
        if request.get("reply_decode_policy") == "raw-nonthinking-v1":
            # The pinned vLLM parser strips XML even for tool_choice=none.
            # Decode this SAME generation, never ask the model to regenerate.
            # Preserve mixed prose/XML as inert text, not executable tool calls.
            ids = choice.get("token_ids")
            if (calls or not isinstance(ids, list) or len(ids) != usage["completion_tokens"]
                    or not ids or any(type(x) is not int or x < 0 for x in ids)
                    or any(raw_message.get(k) for k in ("reasoning", "reasoning_content"))):
                fail("raw_reply_provenance_unverifiable")
            try:
                decoded = self._post("/detokenize", {"model": self.model, "tokens": ids})["body"].get("prompt")
            except LocalClientError:
                fail("raw_reply_detokenize_failed")
            if not isinstance(decoded, str):
                fail("raw_reply_invalid_decoding")
            # Remove only the documented final chat terminator, not whitespace,
            # XML, argument values, reasoning, or any generated prose.
            content = decoded[:-len("<|im_end|>")] if decoded.endswith("<|im_end|>") else decoded
            self._emit("local_reply_text_decoded", {
                "policy": "raw-nonthinking-v1", "generated_token_ids_sha256": _hash(ids),
                "parsed_content": raw_message.get("content"), "decoded_text": decoded,
                "returned_content": content, "same_generation": True,
                "tool_calls_executed": False, "only_final_chat_terminator_removed": content != decoded})
        if isinstance(content, str) and ("<think>" in content or "</think>" in content):
            fail("unparsed_reasoning_in_content")
        if not calls and not (isinstance(content, str) and content.strip()):
            fail("empty_output")
        # Only action-bearing fields survive. Full response remains in record().
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [{k: deepcopy(c[k]) for k in ("id", "type", "function") if k in c}
                                     if isinstance(c, dict) else c for c in calls]
        metadata["message_sha256"] = _hash(message)
        normalized = {"message": message, "usage": deepcopy(usage), "provider_metadata": metadata}
        self._emit("local_generation_result", normalized)
        return normalized


def run_local_smoke(client: LocalClient) -> dict:
    """Four serial generations for ONE profile; T + N calls total eight.

    This verifies only basic response/tool parsing. It is not tau performance,
    context/VRAM/concurrency stress, or proof of numerical determinism.
    The repeated prompt has the same seed; hashes report observed agreement.
    """
    lookup_tool = {"type": "function", "function": {"name": "lookup_order",
        "description": "Look up an order using its exact order ID.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"], "additionalProperties": False}}}
    cases = {
        "text": {"messages": [{"role": "user", "content": "Reply with exactly READY and nothing else."}],
                 "tools": [], "seed": 101},
        "tool": {"messages": [{"role": "user", "content": 'Call lookup_order with exactly this JSON argument: {"order_id":"#W1234567"}. The leading # is part of the ID value and must be preserved.'}],
                 "tools": [lookup_tool], "seed": 202},
    }
    rows = []
    for repeat in (1, 2):
        for name, case in cases.items():
            request = {**deepcopy(case), "purpose": "deployment_smoke", "role": "smoke",
                       "max_output_tokens": PROFILES[client.profile]["max_output_tokens"]}
            started = time.perf_counter()
            row = {"case": name, "repeat": repeat, "seed": case["seed"]}
            try:
                response = client.generate(request)
                message = response["message"]
                semantic = {"content": message.get("content"), "calls": []}
                for call in message.get("tool_calls") or []:
                    function = call.get("function", {}) if isinstance(call, dict) else {}
                    function = function if isinstance(function, dict) else {}
                    arguments = function.get("arguments")
                    try:
                        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                    except ValueError:
                        pass
                    semantic["calls"].append({"name": function.get("name"), "arguments": arguments})
                checks = ({"exact_ready": (message.get("content") or "").strip() == "READY",
                           "no_tool_call": not semantic["calls"]} if name == "text" else
                          {"exactly_one_tool": len(semantic["calls"]) == 1,
                           "correct_tool_and_arguments": semantic["calls"] == [{"name": "lookup_order", "arguments": {"order_id": "#W1234567"}}]})
                row.update(status="passed" if all(checks.values()) else "semantic_failure",
                           semantic_checks=checks, usage=response["usage"],
                           message_sha256=response["provider_metadata"]["message_sha256"],
                           semantic_sha256=_hash(semantic), provider_metadata=response["provider_metadata"])
            except LocalClientError as exc:
                row.update(status="failed", error_code=exc.code, usage=exc.usage,
                           provider_metadata=exc.provider_metadata, semantic_checks={})
            row["elapsed_seconds"] = time.perf_counter() - started
            rows.append(row)
    agreement = {}
    for name in cases:
        pair = [r for r in rows if r["case"] == name]
        agreement[name] = (pair[0].get("semantic_sha256") == pair[1].get("semantic_sha256")
                           if all("semantic_sha256" in r for r in pair) else None)
    result = {"model": client.model, "profile": client.profile, "generation_attempts": 4,
              "rows": rows, "all_basic_checks_passed": all(r["status"] == "passed" for r in rows),
              "all_semantic_checks_passed": all(r["status"] == "passed" for r in rows),
              "same_seed_semantic_agreement": agreement, "determinism_established": False,
              "context_or_concurrency_stress_tested": False}
    client._emit("local_smoke_summary", result)
    return result
