"""Native transport with an explicit optional empty-signature interceptor."""
from copy import deepcopy
import json
import threading

from benchmark_probe.on_demand import OnDemandProcessor, digest, require
from benchmark_probe.stepwise import is_bfcl_empty_parameters


class NativeContextProcessor(OnDemandProcessor):
    def __init__(self, local_generate, *, condition_id, case_id, max_outer_requests=32, **kwargs):
        require(condition_id in {"N0", "N0Z"}, "native_context_condition")
        kwargs.pop("mode", None)
        super().__init__(local_generate, mode="h0", case_id=case_id, **kwargs)
        require(max_outer_requests is None or (type(max_outer_requests) is int and max_outer_requests > 0), "native_invalid_outer_budget")
        self.condition_id = condition_id
        self.max_outer_requests = max_outer_requests
        self.stats["zero_argument_calls_rewritten"] = 0
        # Parent generate acquires this lock too. Reentrancy keeps the original
        # generation and this wrapper's provenance/record mutation one boundary.
        self.lock = threading.RLock()

    def summary(self):
        return {**super().summary(), "condition_id": self.condition_id,
                "max_outer_requests": self.max_outer_requests,
                "zero_policy_timing": "after_native_generation" if self.condition_id == "N0Z" else "none"}

    def generate(self, request):
        require(self.lock.acquire(blocking=False), "processor_concurrency_not_supported")
        try:
            return self._generate_locked(request)
        except Exception as exc:
            if not self.stats["failed"]:
                self.stats["failed"] = True
                self._emit("processor_stopped", {"error_type": type(exc).__name__,
                                                "code": getattr(exc, "code", None)})
            raise
        finally:
            self.lock.release()

    def _generate_locked(self, request):
        require(self.max_outer_requests is None or self.stats["outer_requests"] < self.max_outer_requests, "native_outer_query_limit")
        # Capture the original business event and emit exactly one final event.
        captured = []
        original_record = self.record
        def intercept(kind, payload):
            if kind == "processor_business_response":
                captured.append(deepcopy(payload))
            elif original_record:
                original_record(kind, payload)
        self.record = intercept
        try:
            response = super().generate(request)
        finally:
            self.record = original_record
        original = deepcopy(response["message"])
        message = deepcopy(original)
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in request["tools"]}
        zero_hashes, actions = {}, []
        calls = message.get("tool_calls") or []
        for call in calls:
            fn = call["function"]
            name = fn["name"]
            if self.condition_id == "N0Z" and name in schemas and is_bfcl_empty_parameters(schemas[name]):
                zero_hashes[name] = digest(schemas[name])
                if fn["arguments"] != "{}":
                    self.stats["zero_argument_calls_rewritten"] += 1
                fn["arguments"] = "{}"
            try:
                arguments = json.loads(fn["arguments"],
                    parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            except (TypeError, ValueError):
                # Preserve native parse errors; the official loop owns feedback.
                arguments = fn["arguments"]
            actions.append({"kind": "tool", "tool_name": name, "arguments": arguments})
        if not calls:
            actions.append({"kind": "message", "content": message.get("content")})
        response = deepcopy(response)
        response["message"] = message
        changed = original != message
        self.stats["executions_validated"] += 1
        provenance = {"source": "native_explicit_empty" if zero_hashes else "native_pass_through",
                      "arguments_rewritten": changed,
                      "wrapper_generated_by_program": bool(zero_hashes),
                      "original_model_message_sha256": digest(original), "fill_model_called": True,
                      "zero_argument_schema_hashes": zero_hashes,
                      "native_semantic_or_schema_validation_added": False}
        if zero_hashes:
            provenance["zero_argument_policy"] = "bfcl-empty-v1"
        event = {"state_id": f"{self.case_id}:r{self.stats['outer_requests'] - 1:03d}",
                 "state_sha256": digest(request),
                 "payload_hash": digest({"native_public_request": request, "condition_id": self.condition_id}),
                 "actions": actions, "message": message, "message_sha256": digest(message),
                 "tool_call_ids": [c["id"] for c in calls], "provenance": provenance}
        if len(actions) == 1:
            event["action"] = actions[0]
        self._emit("processor_execution_validated", event)
        business = captured[0] if captured else {"outer_ordinal": self.stats["outer_requests"] - 1}
        business.update(response=response, h0_exact_pass_through=not changed,
                        response_sha256=digest(response))
        self._emit("processor_business_response", business)
        return response
