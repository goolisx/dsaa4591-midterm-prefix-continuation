"""Pinned, text-only Qwen3.5 tokenizer sidecar; no model inference or network.

The normalization below follows the installed vLLM 0.32.0 serializers and
renderers. Unsupported inputs are rejected for the caller's remote fallback.
Only derived copies are normalized; source messages and generation stay intact.
"""
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
from pathlib import Path
import threading
import time

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VERSIONS = {"transformers": "5.19.0", "tokenizers": "0.23.3", "jinja2": "3.1.6"}
FILES = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
}
IDENTITY = hashlib.sha256(json.dumps({"model": MODEL, "revision": REVISION,
    "versions": VERSIONS, "files": FILES, "adapter": "vllm-0.32-text-bfcl-v2",
    "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, sort_keys=True).encode()).hexdigest()


def normalize(payload):
    allowed = {"model", "messages", "tools", "chat_template_kwargs",
               "add_generation_prompt", "continue_final_message", "add_special_tokens"}
    if (set(payload) - allowed or payload.get("model") != MODEL
            or payload.get("add_generation_prompt") is not True
            or payload.get("continue_final_message") is not False
            or payload.get("add_special_tokens") is not False
            or payload.get("chat_template_kwargs") != {"enable_thinking": False}):
        raise ValueError("unsupported_tokenizer_profile")
    messages = deepcopy(payload["messages"])
    if not isinstance(messages, list) or not messages:
        raise ValueError("unsupported_messages")
    for message in messages:
        if (set(message) - {"role", "content", "tool_calls", "tool_call_id", "name"}
                or message.get("role") not in {"system", "user", "assistant", "tool"}
                or not isinstance(message.get("content"), (str, type(None)))):
            raise ValueError("unsupported_message")
        if "x-anthropic-billing-header:" in (message.get("content") or ""):
            raise ValueError("unsupported_billing_header")
        for call in message.get("tool_calls") or []:
            if call.get("type", "function") != "function":
                raise ValueError("unsupported_tool_call")
            arguments = call["function"].get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("unsupported_tool_arguments")
            call["function"]["arguments"] = arguments
    tools = []
    for tool in payload.get("tools") or []:
        function = tool["function"]
        if (set(tool) - {"type", "function"} or tool.get("type") != "function"
                or set(function) - {"name", "description", "parameters", "response"}):
            raise ValueError("unsupported_tool_schema")
        # Pydantic's declaration order (not wire JSON order) enters the template.
        # vLLM 0.32 FunctionDefinition._serialize drops undeclared extra fields,
        # including BFCL's response metadata. Match that server serialization in
        # this derived tokenizer view only; the caller's generation tools retain
        # their complete original definitions. Other unverified extras reject.
        tools.append({"type": "function", "function": {"name": function["name"],
            "description": function.get("description"), "parameters": deepcopy(function.get("parameters"))}})
    return messages, tools or None


class PinnedTokenizer:
    def __init__(self, directory):
        started = time.perf_counter()
        directory = Path(directory)
        for name, expected in FILES.items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError("tokenizer_file_mismatch:" + name)
        for name, expected in VERSIONS.items():
            if importlib.metadata.version(name) != expected:
                raise ValueError("tokenizer_dependency_mismatch:" + name)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                       trust_remote_code=False)
        self.lock = threading.Lock()
        self.initialization_seconds = time.perf_counter() - started

    def tokenize(self, payload):
        started = time.perf_counter()
        messages, tools = normalize(payload)
        with self.lock:
            ids = self.tokenizer.apply_chat_template(messages, tools=tools,
                add_generation_prompt=True, enable_thinking=False, return_dict=False,
                continue_final_message=False)
        return {"count": len(ids), "tokens": ids, "max_model_len": 131072,
                "tokenizer_identity": IDENTITY, "compute_seconds": time.perf_counter() - started}


def serve(directory, port):
    tokenizer = PinnedTokenizer(directory)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, value):
            raw = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200 if self.path == "/health" else 404,
                {"tokenizer_identity": IDENTITY, "initialization_seconds": tokenizer.initialization_seconds})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/tokenize" or not 0 < length <= 16 * 1024 * 1024:
                self.reply(400, {"error": "unsupported_request"})
                return
            try:
                value = tokenizer.tokenize(json.loads(self.rfile.read(length)))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                self.reply(422, {"error": type(exc).__name__})
                return
            self.reply(200, value)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--port", type=int, default=18010)
    args = parser.parse_args()
    serve(args.directory, args.port)
