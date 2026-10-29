"""Network-free on-demand action processor, shared by native environment loops.

Only a trusted adapter's public messages/tools enter this class. It never sees
task records, snapshots or scores. H0 is exact transport pass-through; self/Jev
share actor, immutable decision payload and a real small-model executor. No
automatic network/format repair, synthetic execution, or environment mutation.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import threading
import time

from fyp_pilot.protocol import (Candidate, DelegationSession, ProtocolError,
    ReservedChoice, TraceRecorder, build_public_state, canonical_json,
    parse_decision_request, validate_execution)
from fyp_pilot.runner import (DECISION_TOOL, DELEGATION_INSTRUCTION,
    EXECUTOR_INSTRUCTION, JUDGE_INSTRUCTION, _assistant_payload)

DESIGN = "public-request-on-demand-v1"
CONTROLLED_ACTIVATION_STRATEGY = "named-tool-candidates-first-actor-v3"
PUBLIC_POLICY = (
    "Follow the original public conversation and tool definitions. The exact ordered "
    "source_messages, including original system instructions, are in observation. "
    "Preserve their instruction priority. Do not assume hidden facts or reference answers."
)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def require(value, code):
    if not value:
        raise ProtocolError(code, code)


def decision_tool(state, *, tool_candidates_only=False):
    """Restrict only the controlled wiring diagnostic, using every public tool."""
    tool = deepcopy(DECISION_TOOL)
    if tool_candidates_only:
        candidates = tool["function"]["parameters"]["properties"]["candidates"]
        candidates["items"] = next(item for item in candidates["items"]["oneOf"]
                                   if item["properties"]["kind"].get("const") == "tool")
        candidates["items"]["properties"]["tool_name"]["enum"] = list(state.tools_by_name)
        tool["function"]["description"] = (
            "Controlled TOOL-CHAIN wiring diagnostic only: propose 2 to 5 single public tool invocations. "
            "Every candidate must have kind=tool and an exact public tool_name. "
            "No message candidates. Use only known public facts and omit unknown argument values.")
    return tool


def validate_candidate_scope(decision, *, tool_candidates_only=False):
    require(not tool_candidates_only or all(candidate.kind == "tool" for candidate in decision.candidates),
            "controlled_tool_candidate_scope_violation")
    return decision


def public_state(request, case_id, ordinal, *, source_format_policy="bfcl-float-v1"):
    """Keep exact ordered messages in observation; old history excludes system.

    BFCL's response schemas and number/format=float annotation stay visible in
    observation, while the protocol's bounded schema validator sees its supported
    representation. No tool source or original transport request is rewritten.
    """
    messages = deepcopy(request["messages"])
    require(source_format_policy in {"bfcl-float-v1", "preserve-v1"}, "invalid_source_format_policy")
    history = []
    for index, message in enumerate(messages):
        require(isinstance(message, dict) and set(message) <=
                {"role", "content", "tool_calls", "tool_call_id", "name"}, "invalid_public_message")
        require(message.get("role") in {"system", "user", "assistant", "tool"}, "invalid_public_role")
        require(isinstance(message.get("content"), (str, type(None))), "public_content_must_be_text")
        if message["role"] != "system":
            history.append({"id": f"m{index:04d}", "content": None, **message})
    tools, annotations = [], {}
    for source in request["tools"]:
        tool = deepcopy(source)
        require(isinstance(tool, dict) and set(tool) == {"type", "function"}
                and tool["type"] == "function" and isinstance(tool["function"], dict), "invalid_public_tool")
        function = tool["function"]
        require(set(function) <= {"name", "description", "parameters", "response", "strict"}, "unknown_tool_fields")
        extras = {}
        if "response" in function:
            extras["response"] = function.pop("response")
        formats = {}
        def normalize(schema, path):
            if isinstance(schema, dict):
                if "format" in schema and source_format_policy == "bfcl-float-v1":
                    require(schema["format"] == "float" and schema.get("type") == "number", "unsupported_source_format")
                    formats[path] = schema.pop("format")
                for key, value in schema.items():
                    if key == "properties" and isinstance(value, dict):
                        for name, child in value.items():
                            normalize(child, path + "/properties/" + name)
                    elif key in {"items", "anyOf", "oneOf", "allOf", "$defs", "definitions", "additionalProperties"}:
                        if key in {"$defs", "definitions"} and isinstance(value, dict):
                            for name, child in value.items():
                                normalize(child, path + "/" + key + "/" + name)
                        else:
                            normalize(value, path + "/" + key)
            elif isinstance(schema, list):
                for index, child in enumerate(schema):
                    normalize(child, path + "/" + str(index))
        normalize(function.get("parameters"), "parameters")
        if formats:
            extras["parameter_format_annotations"] = formats
        if extras:
            annotations[function["name"]] = extras
        tools.append(tool)
    return build_public_state(state_id=f"{case_id}:r{ordinal:03d}", policy=PUBLIC_POLICY,
        tools=tools, observation={"id": "observation", "content": {
            "source_messages": messages, "tool_schema_annotations": annotations}}, history=history)


class _ForwardTrace(TraceRecorder):
    def __init__(self, emit, clock):
        super().__init__(clock=clock)
        self.emit = emit

    def record(self, event, **fields):
        result = super().record(event, **fields)
        self.emit("delegation_" + event, result)
        return result


class OnDemandProcessor:
    def __init__(self, local_generate, *, mode="h0", case_id, record=None,
                 jev_decide=None, max_local_calls=32, max_judge_calls=4,
                 max_total_calls=32, max_output_tokens=4096, seed=0,
                 deadline_seconds=300, clock=time.monotonic,
                 controlled_first_delegation=False, count_tokens=None,
                 max_input_tokens=None, max_model_len=131072):
        require(mode in {"h0", "self", "jev"}, "unsupported_processor_mode")
        require(callable(local_generate) and isinstance(case_id, str) and case_id.strip(), "invalid_processor_config")
        for number in (max_local_calls, max_judge_calls, max_total_calls, max_output_tokens):
            require(type(number) is int and number > 0, "invalid_processor_budget")
        require(type(seed) is int and 0 <= seed < 2**31, "invalid_processor_seed")
        require(type(deadline_seconds) in (int, float) and math.isfinite(deadline_seconds)
                and deadline_seconds > 0, "invalid_processor_deadline")
        require(type(controlled_first_delegation) is bool and
                (not controlled_first_delegation or mode != "h0"), "controlled_h0_not_allowed")
        require(mode != "jev" or callable(jev_decide), "jev_callback_required")
        require(mode != "jev" or callable(count_tokens), "jev_common_token_counter_required")
        max_input_tokens = max_model_len - max_output_tokens if max_input_tokens is None else max_input_tokens
        require(type(max_model_len) is int and type(max_input_tokens) is int and
                0 < max_input_tokens < max_model_len and max_output_tokens < max_model_len,
                "invalid_common_context_budget")
        self.local_generate, self.jev_decide, self.record = local_generate, jev_decide, record
        self.count_tokens, self.input_cap, self.max_model_len = count_tokens, max_input_tokens, max_model_len
        self.mode, self.case_id = mode, case_id
        self.max_local_calls, self.max_judge_calls = max_local_calls, max_judge_calls
        self.max_total_calls, self.cap, self.seed = max_total_calls, max_output_tokens, seed
        self.clock, self.deadline_seconds = clock, float(deadline_seconds)
        self.controlled = controlled_first_delegation
        self.started = clock()
        self.lock = threading.Lock()
        self.stats = dict(outer_requests=0, local_calls_attempted=0, local_responses=0,
            jev_calls_attempted=0, judge_calls_attempted=0, total_calls_attempted=0,
            local_usage={"prompt_tokens": 0, "completion_tokens": 0},
            external_usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": "0"},
            delegations_requested=0, executions_validated=0, information_actions_validated=0,
            usage_unknown_calls=0, common_tokenize_attempts=0, failed=False)

    def _emit(self, kind, value):
        if self.record:
            self.record(kind, deepcopy(value))

    def remaining_seconds(self):
        if getattr(self,'task_clock',None) is not None:
            return self.task_clock.remaining()
        return max(0., self.deadline_seconds - (self.clock() - self.started))

    def _deadline(self):
        require(self.remaining_seconds() > 0, "episode_deadline")

    def summary(self):
        return deepcopy(dict(self.stats, design=DESIGN, mode=self.mode,
            controlled_first_delegation=self.controlled, elapsed_seconds=self.clock() - self.started,
            controlled_activation_strategy=CONTROLLED_ACTIVATION_STRATEGY if self.controlled else None,
            max_total_calls=self.max_total_calls, max_local_calls=self.max_local_calls,
            max_judge_calls=self.max_judge_calls, max_output_tokens=self.cap,
            common_input_cap=self.input_cap, max_model_len=self.max_model_len,
            retry_count=self.stats.get("network_recovery_retries", 0), format_repairs=0,
            message_intent_semantics_verified=False))

    def _external_attempts(self, attempts, unknown):
        if attempts:
            self.stats["provider_http_attempts"] = self.stats.get("provider_http_attempts", 0) + len(attempts)
            self.stats["network_recovery_retries"] = self.stats.get("network_recovery_retries", 0) + len(attempts) - 1
            self.stats["unsettled_http_attempts"] = self.stats.get("unsettled_http_attempts", 0) + len(unknown)

    def _account_usage(self, usage, external, cost=None):
        """Retain every known field, including billed-but-invalid responses."""
        names = ("input_tokens", "output_tokens") if external else ("prompt_tokens", "completion_tokens")
        target = self.stats["external_usage"] if external else self.stats["local_usage"]
        complete = isinstance(usage, dict)
        for key in names:
            value = usage.get(key) if isinstance(usage, dict) else None
            valid = type(value) is int and value >= 0
            if valid:
                target[key] += value
            complete = complete and valid
        if external:
            if cost is None and isinstance(usage, dict):
                cost = usage.get("cost_usd")
            try:
                amount = Decimal(str(cost))
                valid = amount.is_finite() and amount >= 0
            except (InvalidOperation, ValueError):
                valid = False
            if valid:
                target["cost_usd"] = str(Decimal(target["cost_usd"]) + amount)
            complete = complete and valid
        if not complete:
            self.stats["usage_unknown_calls"] += 1
        return complete

    def _external_preflight_request(self, request):
        return {k: v for k, v in request.items() if k not in {"decision_payload", "payload_hash"}}

    def _call(self, role, request, *, external=False):
        self._deadline()
        require(self.stats["total_calls_attempted"] < self.max_total_calls, "total_model_call_limit")
        require(external or self.stats["local_calls_attempted"] < self.max_local_calls, "local_model_call_limit")
        if role == "judge":
            require(self.stats["judge_calls_attempted"] < self.max_judge_calls, "judge_call_limit")
        if external:
            # Apply the same small-model chat-template context limit before any
            # paid request/reservation. This count is not Jev's provider usage.
            visible = self._external_preflight_request(request)
            self.stats["common_tokenize_attempts"] += 1
            count = self.count_tokens(deepcopy(visible))
            require(type(count) is int and count >= 0, "invalid_common_token_count")
            self._emit("processor_common_context_preflight", {"role": role,
                "common_local_template_input_tokens": count, "input_cap": self.input_cap,
                "output_cap": self.cap, "max_model_len": self.max_model_len,
                "visible_request_sha256": digest(visible), "is_jev_provider_usage": False})
            require(count <= self.input_cap, "common_input_tokens")
            require(count + self.cap <= self.max_model_len, "common_combined_tokens")
            self._deadline()
        self.stats["total_calls_attempted"] += 1
        self.stats["jev_calls_attempted" if external else "local_calls_attempted"] += 1
        if role == "judge":
            self.stats["judge_calls_attempted"] += 1
        number = self.stats["total_calls_attempted"]
        start = self.clock()
        self._emit("processor_call_started", {"call_id": number, "role": role,
            "external": external, "request": request, "request_sha256": digest(request),
            "remaining_seconds": self.remaining_seconds()})
        try:
            response = (self.jev_decide if external else self.local_generate)(deepcopy(request))
        except Exception as exc:
            if external:
                self._external_attempts(getattr(exc, "recovery_attempt_ids", []),
                                        getattr(exc, "unresolved_prior_reservation_ids", []))
            usage = getattr(exc, "usage", None)
            if not external and type(getattr(exc, "generated_tokens", None)) is int:
                usage = dict(usage or {})
                usage.setdefault("completion_tokens", exc.generated_tokens)
            cost = getattr(exc, "cost_usd", None)
            self._account_usage(usage, external, cost)
            from benchmark_probe.wait_all_recovery import fault_metadata
            self._emit("processor_call_failed", {"call_id": number, "role": role, "external": external,
                "error_type": type(exc).__name__, "code": getattr(exc, "code", None),
                "fault": fault_metadata(exc),
                "usage": usage, "cost_usd": str(cost) if cost is not None else None,
                "elapsed_seconds": self.clock() - start})
            raise
        self._emit("processor_call_response", {"call_id": number, "role": role,
            "external": external, "response": response, "elapsed_seconds": self.clock() - start})
        if not isinstance(response, dict):
            self.stats["usage_unknown_calls"] += 1
            raise ProtocolError("invalid_role_response", "Response must be an object")
        if external:
            meta = response.get("_transport", {})
            self._external_attempts(meta.get("recovery_attempt_ids", []),
                                    meta.get("unresolved_prior_reservation_ids", []))
        usage = response.get("usage")
        names = ("input_tokens", "output_tokens") if external else ("prompt_tokens", "completion_tokens")
        require(self._account_usage(usage, external), "invalid_role_usage")
        require(usage[names[1]] <= self.cap, "role_output_limit")
        if not external:
            self.stats["local_responses"] += 1
            require(isinstance(response.get("message"), dict), "invalid_role_message")
        self._deadline()
        return deepcopy(response)

    def _request(self, request):
        require(isinstance(request, dict) and set(request) <=
                {"messages", "tools", "max_output_tokens", "seed"}, "unexpected_native_request_fields")
        require(isinstance(request.get("messages"), list) and request["messages"]
                and isinstance(request.get("tools"), list), "invalid_native_request")
        require(request.get("max_output_tokens") == self.cap and type(request.get("max_output_tokens")) is int
                and request.get("seed") == self.seed and type(request.get("seed")) is int, "native_sampling_changed")
        canonical_json(request)

    @staticmethod
    def _action(response):
        message = response["message"]
        for call in message.get("tool_calls") or []:
            require(isinstance(call, dict) and call.get("type") == "function"
                    and isinstance(call.get("id"), str) and call["id"].strip(), "invalid_role_tool_call")
        return _assistant_payload(message)

    def _judge(self, decision):
        request = {"messages": [{"role": "system", "content": JUDGE_INSTRUCTION},
            {"role": "user", "content": decision.payload_json}], "tools": [],
            "max_output_tokens": self.cap, "seed": self.seed,
            "decision_payload": json.loads(decision.payload_json), "payload_hash": decision.payload_hash}
        # Only messages/tools/sampling are sent to the local model transport.
        local = {k: v for k, v in request.items() if k not in {"decision_payload", "payload_hash"}}
        response = self._call("judge", request if self.mode == "jev" else local, external=self.mode == "jev")
        if self.mode == "jev":
            return response.get("choice_id")
        message = response["message"]
        require(not message.get("tool_calls"), "judge_returned_tool_call")
        try:
            value = json.loads(message.get("content", ""))
        except (TypeError, ValueError) as exc:
            raise ProtocolError("invalid_choice", "Judge must return JSON choice_id") from exc
        require(isinstance(value, dict) and set(value) == {"choice_id"}, "invalid_choice")
        return value["choice_id"]

    def _delegate(self, raw, state, *, tool_candidates_only=False):
        value = json.loads(raw) if isinstance(raw, str) else raw
        decision = validate_candidate_scope(parse_decision_request(value, state),
                                            tool_candidates_only=tool_candidates_only)
        self.stats["delegations_requested"] += 1
        self._emit("processor_delegation_requested", {"state_id": state.state_id,
            "payload_hash": decision.payload_hash, "controlled": self.controlled and self.stats["outer_requests"] == 1,
            "candidate_scope": "all_public_tools_only" if tool_candidates_only else "tools_and_messages",
            "decision_payload": json.loads(decision.payload_json)})
        session = DelegationSession(decision, _ForwardTrace(self._emit, self.clock))
        while True:
            choice = session.choose(self._judge(session.request))
            if choice == ReservedChoice.NONE_SUITABLE:
                request = {"messages": [{"role": "system", "content":
                    "Rebuild 2 to 5 distinct candidate intentions once for the SAME complete state. "
                    "Return exactly one decision_request tool call. No business action. "
                    + ("This controlled TOOL-CHAIN diagnostic requires every candidate kind=tool with a public tool_name; no message candidates."
                       if tool_candidates_only else "")},
                    {"role": "user", "content": session.request.payload_json}],
                    "tools": [decision_tool(state, tool_candidates_only=tool_candidates_only)],
                    "max_output_tokens": self.cap, "seed": self.seed}
                kind, raw = self._action(self._call("candidate_rebuild", request))
                require(kind == "decision_request", "invalid_rebuild")
                value = json.loads(raw) if isinstance(raw, str) else raw
                session.rebuild(validate_candidate_scope(parse_decision_request(value, state),
                                                        tool_candidates_only=tool_candidates_only))
                continue
            information = choice == ReservedChoice.NEED_MORE_INFORMATION
            tools = [] if information or session.selection.kind == "message" else [
                t for t in state.as_dict()["tools"] if t["function"]["name"] == session.selection.tool_name]
            instruction = ("Ask exactly one public clarification for the missing information. "
                "No business tool or further delegation is permitted." if information else EXECUTOR_INSTRUCTION)
            selection = {"choice_id": "need_more_information"} if information else session.selection.as_dict()
            request = {"messages": [{"role": "system", "content": instruction},
                {"role": "user", "content": canonical_json({"state": state.as_dict(), "selection": selection})}],
                "tools": tools, "max_output_tokens": self.cap, "seed": self.seed}
            response = self._call("executor", request)
            kind, action = self._action(response)
            require(kind == "action", "executor_must_return_one_action")
            if information:
                validated = session.complete_information_action(action, allowed_query_tools=())
                self.stats["information_actions_validated"] += 1
            else:
                validated = session.complete_execution(action)
                self.stats["executions_validated"] += 1
            self._emit("processor_execution_validated", {"state_id": state.state_id,
                "payload_hash": session.request.payload_hash, "action": validated,
                "message": deepcopy(response["message"]),
                "tool_call_ids": [c["id"] for c in response["message"].get("tool_calls", [])],
                "message_sha256": digest(response["message"]), "information_action": information,
                "message_intent_semantics_verified": False})
            return response

    def generate(self, request):
        require(self.lock.acquire(blocking=False), "processor_concurrency_not_supported")
        try:
            require(not self.stats["failed"], "processor_failed_no_resume")
            self._request(request)
            self._deadline()
            ordinal = self.stats["outer_requests"]
            self.stats["outer_requests"] += 1
            before = deepcopy(self.stats["local_usage"])
            if self.mode == "h0":
                response = self._call("actor", request)
                self._emit("processor_business_response", {"outer_ordinal": ordinal, "h0_exact_pass_through": True,
                    "input_sha256": digest(request), "response_sha256": digest(response), "response": response})
                return response
            state = public_state(request, self.case_id, ordinal)
            enabled = (self.stats["judge_calls_attempted"] < self.max_judge_calls
                       and self.max_total_calls - self.stats["total_calls_attempted"] >= 3)
            controlled = self.controlled and ordinal == 0
            require(not controlled or enabled, "controlled_delegation_budget_unavailable")
            instruction = (DELEGATION_INSTRUCTION if enabled else
                "Act directly using the original business tools or respond; no judge budget remains.")
            instruction += f" Current state_id: {state.state_id}. Public evidence IDs: {canonical_json(sorted(state.evidence_ids))}."
            instruction += " mNNNN refers to the original message's zero-based position; observation contains the exact ordered source messages."
            if controlled:
                instruction += (" This is a controlled TOOL-CHAIN wiring diagnostic, excluded from natural-trigger and benefit metrics. "
                    "Your FIRST response MUST be one decision_request with 2 to 5 real plausible TOOL candidates; "
                    "every candidate must have kind=tool and a tool_name from the complete public tool list. "
                    "Do not propose message candidates or act directly.")
            actor = deepcopy(request)
            actor["messages"] = [{"role": "system", "content": instruction}] + actor["messages"]
            actor["tools"] += [decision_tool(state, tool_candidates_only=controlled)] if enabled else []
            if controlled:
                actor["tool_choice"] = {"type": "function", "function": {"name": "decision_request"}}
                self._emit("processor_controlled_activation", {
                    "strategy": CONTROLLED_ACTIVATION_STRATEGY, "outer_ordinal": ordinal,
                    "candidate_scope": {"allowed_kinds": ["tool"], "tool_names": list(state.tools_by_name),
                                        "task_specific_filtering": False},
                    "tool_choice": actor["tool_choice"], "actor_request_sha256": digest(actor),
                    "original_public_request_sha256": digest(request),
                    "synthetic_candidates_or_actions": False, "included_in_benefit_metrics": False})
            response = self._call("actor", actor)
            kind, action = self._action(response)
            if kind == "decision_request":
                require(enabled, "unauthorized_delegation")
                response = self._delegate(action, state, tool_candidates_only=controlled)
            else:
                require(not controlled, "controlled_delegation_missing")
                for item in action if kind == "actions" else [action]:
                    candidate = (Candidate("native", "tool", "Native action", item["tool_name"])
                                 if item["kind"] == "tool" else Candidate("native", "message", "Native message"))
                    require(candidate.kind != "tool" or candidate.tool_name in state.tools_by_name, "unknown_tool")
                    validate_execution(candidate, item, state)
            # Preserve the real executor/actor message, with explicit aggregate
            # local usage for this official-loop query. Raw responses stay intact.
            response = deepcopy(response)
            response["usage"] = {k: self.stats["local_usage"][k] - before[k] for k in before}
            response["provider_metadata"] = dict(response.get("provider_metadata", {}),
                harness_design=DESIGN, aggregate_local_usage=True, external_usage_included=False,
                outer_ordinal=ordinal, controlled_first_delegation=controlled)
            self._emit("processor_business_response", {"outer_ordinal": ordinal,
                "h0_exact_pass_through": False, "response": response})
            return response
        except Exception as exc:
            self.stats["failed"] = True
            self._emit("processor_stopped", {"error_type": type(exc).__name__, "code": getattr(exc, "code", None)})
            raise
        finally:
            self.lock.release()
