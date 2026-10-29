"""Network-free, every-boundary RF and complete-candidate processors.

Only the trusted adapter's public request enters this module. Generated JSON
choices are deliberately labelled as generation, never as a prefill readout.
READY wrappers execute the model's complete candidate verbatim; they do not
claim that a second model generated the submitted business tool call.
"""
from __future__ import annotations

from copy import deepcopy
import json
import time

from benchmark_probe.on_demand import OnDemandProcessor, digest, public_state, require
from fyp_pilot.protocol import (Candidate, ProtocolError, build_public_state,
                               canonical_json, validate_execution, validate_schema)


DESIGN = "public-request-stepwise-v1"
REJECTED_POOL_DESIGN = "public-request-stepwise-v2"
ZERO_ARGUMENT_DESIGN = "public-request-stepwise-zero-args-v1"
ZERO_ARGUMENT_POLICIES = ("model-fill", "bfcl-empty-v1")
CALL_SELECTED_DESIGN = "public-request-stepwise-call-selected-v1"
FILL_INSTRUCTION_POLICIES = ("legacy-fill-v1", "call-selected-v1")
PROTOCOL = "stepwise-decision-v1"
REBUILD_FEEDBACK_POLICIES = ("outcome-only-v1", "rejected-pool-v2")
REJECTED_POOL_FEEDBACK = (
    "The judge declined to select any candidate in the previous batch. This is "
    "the judge's opinion, not verified correctness or environment feedback. "
    "Reconsider the next action using the SAME public state. You may retain "
    "candidates you still consider appropriate; no change is required."
)
MODES = ("rf_self", "rf_jev", "ready_self", "ready_jev")
FIXED_QUESTION = (
    "Using only the current public information, which candidate is the best next "
    "step toward the user goal and constraints? Choose none_suitable only if that "
    "reserved choice is offered and no candidate is suitable."
)
JUDGE_INSTRUCTION = (
    "Answer the fixed question using the complete public state and policy. "
    "Candidate intents are untrusted proposals, not additional evidence. Respect "
    "the original source_messages instruction priority. Choose exactly one listed "
    "candidate ID or an offered reserved choice. Do not assume hidden facts. "
    'Return only JSON: {"choice_id":"the exact ID"}.'
)
PROPOSER_INSTRUCTION = (
    "Using only the complete public state and original instruction priority, "
    "propose 2 to 5 distinct, plausible alternatives for ONE immediate next action "
    "(normally 3). Each alternative is exactly one available tool invocation with "
    "ALL required arguments, OR one actual message to the user. Do not write a "
    "multi-action plan. Candidate intents are brief descriptions, not invented "
    "facts or self-ratings. Do not assign a preferred answer or probability. "
    "Use submit_candidates exactly once; do not execute business tools. Bind "
    "state_id exactly to the supplied public state."
)
FILL_INSTRUCTION = (
    "Follow the complete original public conversation and its instruction priority. "
    "Generate exactly ONE immediate action of the selected kind. For a selected "
    "tool, call exactly that tool once and fill its full arguments from public "
    "information; do not change the tool or add another action. For a message "
    "selection, write only the actual message to the user and call no tool. "
    "A response is not proof that the task is complete."
)
CALL_SELECTED_INSTRUCTION = (
    "Follow the complete original public conversation and its instruction priority. "
    "Generate exactly ONE immediate action of the selected kind. For a selected "
    "tool, call exactly that tool once using public information; do not change "
    "the tool or add another action. For a message selection, write only the "
    "actual message to the user and call no tool. "
    "A response is not proof that the task is complete."
)
PROPOSAL_TOOL_NAME = "submit_candidates"


def _object(value, keys, code):
    require(isinstance(value, dict) and set(value) == set(keys), code)
    return value


def _text(value, code):
    require(isinstance(value, str) and bool(value.strip()), code)
    return value


def _json(raw, code):
    """Reject duplicate object keys and nonfinite JSON before interpretation."""
    require(isinstance(raw, str), code)
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, code)
            result[key] = value
        return result
    def constant(_):
        raise ProtocolError(code, code)
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError(code, code) from exc


def rf_candidates(state):
    """Complete public menu in public tool order, followed by RESPOND."""
    result = []
    for index, (name, definition) in enumerate(state.tools_by_name.items()):
        description = definition.get("description", "")
        result.append({"id": f"TOOL_{index:03d}", "kind": "tool",
            "intent": f"Use public tool {name}" + (f": {description}" if description else ""),
            "tool_name": name})
    result.append({"id": "RESPOND", "kind": "message",
        "intent": "Respond to the user using current public information"})
    return result


def is_bfcl_empty_parameters(schema):
    """Recognize the explicit empty signature used by the pinned BFCL adapter.

    This is a BFCL function-signature convention, not a claim that JSON Schema
    closes objects by default. Missing properties/required, optional parameters,
    explicit free-form keys and richer schemas deliberately stay with the model.
    """
    return (isinstance(schema, dict)
            and set(schema) <= {"type", "properties", "required", "additionalProperties",
                                "description", "title"}
            and schema.get("type") == "object"
            and schema.get("properties") == {}
            and schema.get("required") == []
            and ("additionalProperties" not in schema or schema["additionalProperties"] is False))


def validate_ready_candidates(candidates, state):
    require(isinstance(candidates, list) and 2 <= len(candidates) <= 5,
            "stepwise_candidate_count")
    ids, actions = set(), set()
    result = []
    for item in candidates:
        require(isinstance(item, dict), "stepwise_invalid_candidate")
        kind = item.get("kind")
        fields = {"id", "kind", "intent"}
        if kind == "tool":
            fields |= {"tool_name", "arguments"}
        elif kind == "message":
            fields |= {"content"}
        else:
            raise ProtocolError("stepwise_invalid_candidate", "Unknown candidate kind")
        _object(item, fields, "stepwise_invalid_candidate")
        cid = _text(item["id"], "stepwise_candidate_id")
        require(cid not in {"none_suitable", "need_more_information"} and cid not in ids,
                "stepwise_candidate_id")
        _text(item["intent"], "stepwise_candidate_intent")
        ids.add(cid)
        if kind == "tool":
            require(isinstance(item["tool_name"], str) and item["tool_name"] in state.tools_by_name,
                    "stepwise_unknown_tool")
            require(isinstance(item["arguments"], dict), "stepwise_invalid_arguments")
            validate_schema(item["arguments"], state.tools_by_name[item["tool_name"]]["parameters"])
            action = {"kind": "tool", "tool_name": item["tool_name"], "arguments": item["arguments"]}
        else:
            _text(item["content"], "stepwise_message_content")
            action = {"kind": "message", "content": item["content"]}
        # Match the execution trust boundary before either judge can see/pay for
        # the pool, including nested private-field names in permissive schemas.
        validate_execution(Candidate(cid, kind, item["intent"], item.get("tool_name"),
            canonical_json(item.get("arguments", {}))), action, state)
        key = canonical_json(action)
        require(key not in actions, "stepwise_duplicate_action")
        actions.add(key)
        result.append(deepcopy(item))
    return result


def validate_judge_payload(payload):
    """Strict detached envelope used by both local and external judge adapters."""
    _object(payload, {"protocol", "variant", "state", "question", "candidates",
                      "reserved_choices"}, "stepwise_invalid_envelope")
    require(payload["protocol"] == PROTOCOL and payload["variant"] in ("rf", "ready"),
            "stepwise_invalid_protocol")
    require(payload["question"] == FIXED_QUESTION, "stepwise_question_changed")
    _object(payload["state"], {"state_id", "policy", "tools", "observation", "history"},
            "stepwise_invalid_state")
    state = build_public_state(**payload["state"])
    if payload["variant"] == "rf":
        require(payload["candidates"] == rf_candidates(state), "stepwise_incomplete_menu")
        require(payload["reserved_choices"] == [], "stepwise_reserved_choices")
        require(len(payload["candidates"]) <= 255, "stepwise_menu_too_large")
    else:
        validate_ready_candidates(payload["candidates"], state)
        require(payload["reserved_choices"] == ["none_suitable"], "stepwise_reserved_choices")
    return json.loads(canonical_json(payload))


def build_judge_payload(state, variant, candidates):
    return validate_judge_payload({"protocol": PROTOCOL, "variant": variant,
        "state": state.as_dict(), "question": FIXED_QUESTION, "candidates": candidates,
        "reserved_choices": ["none_suitable"] if variant == "ready" else []})


def proposal_tool(state):
    """A generated proposal is not a business action; its full schema is public."""
    base = {"id": {"type": "string", "minLength": 1},
            "intent": {"type": "string", "minLength": 1}}
    variants = [{"type": "object", "properties": dict(base,
        kind={"type": "string", "const": "message"},
        content={"type": "string", "minLength": 1}),
        "required": ["id", "intent", "kind", "content"], "additionalProperties": False}]
    for name, definition in state.tools_by_name.items():
        def contains_ref(value):
            if isinstance(value, dict):
                return "$ref" in value or any(contains_ref(v) for v in value.values())
            if isinstance(value, list):
                return any(contains_ref(v) for v in value)
            return False
        # Embedding a root-relative schema changes the root. Reject instead of
        # submitting a subtly different constraint; a later variant may rebase.
        require(not contains_ref(definition["parameters"]), "stepwise_embedded_ref_not_supported")
        variants.append({"type": "object", "properties": dict(base,
            kind={"type": "string", "const": "tool"},
            tool_name={"type": "string", "const": name},
            arguments=deepcopy(definition["parameters"])),
            "required": ["id", "intent", "kind", "tool_name", "arguments"],
            "additionalProperties": False})
    return {"type": "function", "function": {"name": PROPOSAL_TOOL_NAME,
        "description": "Submit alternatives for one immediate next action; no business action is executed.",
        "parameters": {"type": "object", "properties": {
            "state_id": {"type": "string", "const": state.state_id},
            "candidates": {"type": "array", "minItems": 2, "maxItems": 5,
                           "items": {"oneOf": variants}}},
            "required": ["state_id", "candidates"], "additionalProperties": False}}}


class StepwiseProcessor(OnDemandProcessor):
    def __init__(self, local_generate, *, mode="rf_self", case_id, record=None,
                 jev_decide=None, max_outer_requests=32, max_local_calls=128,
                 max_judge_calls=64, max_total_calls=128, max_output_tokens=4096,
                 seed=0, deadline_seconds=600, clock=time.monotonic,
                 count_tokens=None, max_input_tokens=None, max_model_len=131072,
                 candidate_rebuild_feedback="outcome-only-v1", zero_argument_policy="model-fill",
                 fill_instruction_policy="legacy-fill-v1"):
        require(mode in MODES, "stepwise_unsupported_mode")
        require(candidate_rebuild_feedback in REBUILD_FEEDBACK_POLICIES,
                "stepwise_unsupported_rebuild_feedback")
        require(candidate_rebuild_feedback == "outcome-only-v1" or mode.startswith("ready_"),
                "stepwise_rejected_pool_feedback_ready_only")
        require(zero_argument_policy in ZERO_ARGUMENT_POLICIES,
                "stepwise_unsupported_zero_argument_policy")
        require(zero_argument_policy == "model-fill" or mode.startswith("rf_"),
                "stepwise_zero_arguments_rf_only")
        require(fill_instruction_policy in FILL_INSTRUCTION_POLICIES,
                "stepwise_unsupported_fill_instruction_policy")
        require(fill_instruction_policy == "legacy-fill-v1" or mode.startswith("rf_"),
                "stepwise_fill_instruction_rf_only")
        require(max_outer_requests is None or (type(max_outer_requests) is int and max_outer_requests > 0),
                "stepwise_invalid_outer_budget")
        super().__init__(local_generate, mode="jev" if mode.endswith("_jev") else "self",
            case_id=case_id, record=record, jev_decide=jev_decide,
            max_local_calls=max_local_calls, max_judge_calls=max_judge_calls,
            max_total_calls=max_total_calls, max_output_tokens=max_output_tokens,
            seed=seed, deadline_seconds=deadline_seconds, clock=clock,
            count_tokens=count_tokens, max_input_tokens=max_input_tokens,
            max_model_len=max_model_len)
        self.mode = mode
        self.variant = "ready" if mode.startswith("ready_") else "rf"
        self.external_judge = mode.endswith("_jev")
        self.candidate_rebuild_feedback = candidate_rebuild_feedback
        self.design = REJECTED_POOL_DESIGN if candidate_rebuild_feedback == "rejected-pool-v2" else DESIGN
        self.zero_argument_policy = zero_argument_policy
        if zero_argument_policy != "model-fill":
            self.design = ZERO_ARGUMENT_DESIGN
        self.fill_instruction_policy = fill_instruction_policy
        self.fill_instruction = (FILL_INSTRUCTION if fill_instruction_policy == "legacy-fill-v1"
                                 else CALL_SELECTED_INSTRUCTION)
        if fill_instruction_policy != "legacy-fill-v1":
            self.design = CALL_SELECTED_DESIGN
        self.max_outer_requests = max_outer_requests
        self.stats.update(selection_boundaries=0, candidate_batches=0,
            candidate_batches_invalid=0, candidates_rejected=0, fills_attempted=0,
            exact_candidates_executed=0, singleton_routes=0)
        if zero_argument_policy != "model-fill":
            self.stats["zero_argument_calls_constructed"] = 0

    def summary(self):
        result = super().summary()
        result.update(design=self.design, mode=self.mode, variant=self.variant,
            candidate_rebuild_feedback=self.candidate_rebuild_feedback,
            max_outer_requests=self.max_outer_requests,
            judge_readout="jev-decisions" if self.external_judge else "generated-choice-json",
            max_candidate_batches_per_state=2 if self.variant == "ready" else 0,
            automatic_network_retries=0, model_format_repair_calls=0,
            explicit_candidate_rebuild_limit=1 if self.variant == "ready" else 0,
            ready_has_independent_executor=False)
        if self.zero_argument_policy != "model-fill":
            result["zero_argument_policy"] = self.zero_argument_policy
        if self.fill_instruction_policy != "legacy-fill-v1":
            result.update(fill_instruction_policy=self.fill_instruction_policy,
                          fill_instruction_sha256=digest(self.fill_instruction))
        return result

    def _select(self, payload):
        payload = validate_judge_payload(payload)
        self._emit("processor_selection_requested", {"state_id": payload["state"]["state_id"],
            "state_sha256": digest(payload["state"]), "payload_hash": digest(payload),
            "decision_payload": payload, "judge_readout": self.summary()["judge_readout"]})
        if self.variant == "rf" and len(payload["candidates"]) == 1:
            choice = payload["candidates"][0]["id"]
            self.stats["singleton_routes"] += 1
            self._emit("processor_singleton_route", {"state_id": payload["state"]["state_id"],
                "choice_id": choice, "judge_called": False, "routing_benefit_measurable": False})
        else:
            req = {"messages": [{"role": "system", "content": JUDGE_INSTRUCTION},
                {"role": "user", "content": canonical_json(payload)}], "tools": [],
                "max_output_tokens": self.cap, "seed": self.seed}
            if self.external_judge:
                req.update(decision_payload=payload, payload_hash=digest(payload))
            response = self._call("judge", req, external=self.external_judge)
            if self.external_judge:
                choice = response.get("choice_id")
            else:
                message = response["message"]
                require(not message.get("tool_calls"), "stepwise_judge_tool_call")
                value = _json(message.get("content"), "stepwise_invalid_choice")
                _object(value, {"choice_id"}, "stepwise_invalid_choice")
                choice = value["choice_id"]
            require(isinstance(choice, str) and choice in
                    [c["id"] for c in payload["candidates"]] + payload["reserved_choices"],
                    "stepwise_invalid_choice")
        self._emit("processor_selection_chosen", {"state_id": payload["state"]["state_id"],
            "payload_hash": digest(payload), "choice_id": choice})
        return choice

    @staticmethod
    def _one_tool_call(message, name=None):
        require(isinstance(message, dict) and isinstance(message.get("content"), (str, type(None)))
                and not (message.get("content") or "").strip(),
                "stepwise_mixed_tool_output")
        calls = message.get("tool_calls")
        require(isinstance(calls, list) and len(calls) == 1, "stepwise_one_tool_call_required")
        call = calls[0]
        require(isinstance(call, dict) and call.get("type") == "function" and
                isinstance(call.get("function"), dict), "stepwise_invalid_tool_call")
        _text(call.get("id"), "stepwise_invalid_tool_call_id")
        require(name is None or call["function"].get("name") == name, "stepwise_tool_changed")
        return call

    def _record_execution(self, state, payload, selected, response, action, provenance):
        if self.fill_instruction_policy != "legacy-fill-v1":
            provenance = dict(provenance,
                fill_instruction_policy=self.fill_instruction_policy,
                fill_instruction_sha256=digest(self.fill_instruction),
                fill_instruction_applied=provenance["source"] == "model_fill")
        self.stats["executions_validated"] += 1
        self._emit("processor_execution_validated", {"state_id": state.state_id,
            "state_sha256": digest(state.as_dict()), "payload_hash": digest(payload),
            "choice_id": selected["id"], "selected_candidate": selected,
            "action": action, "message": response["message"],
            "tool_call_ids": [c["id"] for c in response["message"].get("tool_calls") or []],
            "message_sha256": digest(response["message"]),
            "provenance": dict(provenance, candidate_pool_sha256=digest(payload["candidates"]),
                               arguments_rewritten=False)})

    def _fill_tool_call(self, message, name):
        return self._one_tool_call(message, name)

    def _public_state(self, request, ordinal):
        return public_state(request, self.case_id, ordinal)

    def _validate_fill(self, locked, action, state):
        return validate_execution(locked, action, state)

    def _fill_request(self, state, payload, selected, tools):
        """Historical worksheet representation; subclasses may preserve chat."""
        req = {"messages": [{"role": "system", "content": self.fill_instruction},
            {"role": "user", "content": canonical_json({"state": state.as_dict(),
                "selection": selected, "decision_payload_sha256": digest(payload)})}],
            "tools": tools, "max_output_tokens": self.cap, "seed": self.seed}
        if tools:
            req["tool_choice"] = {"type": "function", "function": {"name": selected["tool_name"]}}
        return req

    def _rf(self, state):
        payload = build_judge_payload(state, "rf", rf_candidates(state))
        choice = self._select(payload)
        selected = next(c for c in payload["candidates"] if c["id"] == choice)
        tools = [] if selected["kind"] == "message" else [t for t in state.as_dict()["tools"]
            if t["function"]["name"] == selected["tool_name"]]
        if (self.zero_argument_policy == "bfcl-empty-v1" and tools
                and is_bfcl_empty_parameters(tools[0]["function"].get("parameters"))):
            self._deadline()
            schema = tools[0]["function"]["parameters"]
            action = {"kind": "tool", "tool_name": selected["tool_name"], "arguments": {}}
            locked = Candidate(selected["id"], "tool", selected["intent"], selected["tool_name"])
            action = validate_execution(locked, action, state)
            call_id = "stepwise_zero_" + digest({"state_id": state.state_id,
                "payload_hash": digest(payload), "choice_id": choice})[:32]
            response = {"message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": call_id, "type": "function", "function": {
                    "name": selected["tool_name"], "arguments": "{}"}}]},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "provider_metadata": {"submitted_business_message_generated_by_wrapper": True,
                    "independent_executor_generation": False, "zero_argument_policy": self.zero_argument_policy}}
            self.stats["zero_argument_calls_constructed"] += 1
            self._record_execution(state, payload, selected, response, action,
                {"source": "program_zero_args", "wrapper_generated_by_program": True,
                 "zero_argument_policy": self.zero_argument_policy,
                 "parameter_schema_sha256": digest(schema), "fill_model_called": False})
            return response
        req = self._fill_request(state, payload, selected, tools)
        self.stats["fills_attempted"] += 1
        response = self._call("fill", req)
        if tools:
            call = self._fill_tool_call(response["message"], selected["tool_name"])
            action = {"kind": "tool", "tool_name": call["function"]["name"],
                      "arguments": _json(call["function"].get("arguments"), "stepwise_invalid_arguments")}
        else:
            require(not response["message"].get("tool_calls"), "stepwise_tool_changed")
            action = {"kind": "message", "content": response["message"].get("content")}
        locked = Candidate(selected["id"], selected["kind"], selected["intent"],
                           selected.get("tool_name"))
        action = self._validate_fill(locked, action, state)
        self._record_execution(state, payload, selected, response, action,
                               {"source": "model_fill", "wrapper_generated_by_program": False})
        return response

    def _ready(self, state):
        previous = None
        for batch in range(2):
            self.stats["candidate_batches"] += 1
            content = {"state": state.as_dict(), "fixed_question": FIXED_QUESTION,
                       "candidate_batch": batch + 1, "max_batches": 2}
            if previous is not None:
                content["previous_batch_outcome"] = previous
            req = {"messages": [{"role": "system", "content": PROPOSER_INSTRUCTION},
                {"role": "user", "content": canonical_json(content)}],
                "tools": [proposal_tool(state)], "max_output_tokens": self.cap, "seed": self.seed,
                "tool_choice": {"type": "function", "function": {"name": PROPOSAL_TOOL_NAME}}}
            role = "candidate_proposer" if batch == 0 else "candidate_rebuild"
            response = self._call(role, req)
            proposer_call_id = self.stats["total_calls_attempted"]
            try:
                call = self._one_tool_call(response["message"], PROPOSAL_TOOL_NAME)
                value = _json(call["function"].get("arguments"), "stepwise_invalid_proposal_json")
                _object(value, {"state_id", "candidates"}, "stepwise_invalid_proposal")
                require(value["state_id"] == state.state_id, "stepwise_state_mismatch")
                payload = build_judge_payload(state, "ready", value["candidates"])
            except ProtocolError as exc:
                self.stats["candidate_batches_invalid"] += 1
                previous = {"type": "invalid_candidate_batch", "code": exc.code}
                self._emit("processor_candidate_batch_invalid", {"state_id": state.state_id,
                    "state_sha256": digest(state.as_dict()), "batch": batch + 1,
                    "code": exc.code, "proposer_call_id": proposer_call_id,
                    "raw_message": response["message"], "rebuild_remaining": 1 - batch})
                if batch == 1:
                    raise ProtocolError("stepwise_candidate_batches_exhausted",
                        "stepwise_candidate_batches_exhausted: " + exc.code) from exc
                continue
            self._emit("processor_candidate_batch_validated", {"state_id": state.state_id,
                "state_sha256": digest(state.as_dict()), "batch": batch + 1,
                "payload_hash": digest(payload), "candidate_pool_sha256": digest(payload["candidates"]),
                "candidates": payload["candidates"], "proposer_call_id": proposer_call_id,
                "proposer_tool_call_id": call["id"]})
            choice = self._select(payload)
            if choice == "none_suitable":
                self.stats["candidates_rejected"] += 1
                previous = {"type": "judge_rejected_candidate_batch", "choice_id": choice}
                if self.candidate_rebuild_feedback == "rejected-pool-v2":
                    previous.update(candidates=deepcopy(payload["candidates"]),
                        payload_hash=digest(payload), judgment_is_ground_truth=False,
                        feedback=REJECTED_POOL_FEEDBACK)
                self._emit("processor_candidate_batch_rejected", {"state_id": state.state_id,
                    "payload_hash": digest(payload), "batch": batch + 1,
                    "rebuild_remaining": 1 - batch, "is_ground_truth": False,
                    "candidate_rebuild_feedback": self.candidate_rebuild_feedback,
                    "rebuild_feedback": deepcopy(previous),
                    "feedback_source": "judge_choice_not_environment_observation"})
                require(batch == 0, "stepwise_candidate_batches_exhausted")
                continue
            selected = next(c for c in payload["candidates"] if c["id"] == choice)
            if selected["kind"] == "tool":
                action = {"kind": "tool", "tool_name": selected["tool_name"],
                          "arguments": deepcopy(selected["arguments"])}
                wrapper_id = "stepwise_" + digest({"state": state.as_dict(),
                    "payload_hash": digest(payload), "choice_id": choice})[:32]
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": wrapper_id, "type": "function", "function": {
                        "name": selected["tool_name"], "arguments": canonical_json(selected["arguments"])}}]}
            else:
                action = {"kind": "message", "content": selected["content"]}
                message = {"role": "assistant", "content": selected["content"]}
            locked = Candidate(selected["id"], selected["kind"], selected["intent"],
                selected.get("tool_name"), canonical_json(selected.get("arguments", {})))
            action = validate_execution(locked, action, state)
            result = deepcopy(response)
            result["message"] = message
            result["provider_metadata"] = dict(result.get("provider_metadata", {}),
                original_proposer_message_sha256=digest(response["message"]),
                submitted_business_message_generated_by_wrapper=True,
                independent_executor_generation=False)
            self.stats["exact_candidates_executed"] += 1
            self._record_execution(state, payload, selected, result, action,
                {"source": "model_generated_complete_candidate", "wrapper_generated_by_program": True,
                 "proposer_call_id": proposer_call_id, "proposer_tool_call_id": call["id"],
                 "proposer_message_sha256": digest(response["message"])})
            return result
        raise ProtocolError("stepwise_candidate_batches_exhausted", "No executable candidate selected")

    def generate(self, request):
        require(self.lock.acquire(blocking=False), "processor_concurrency_not_supported")
        try:
            require(not self.stats["failed"], "processor_failed_no_resume")
            self._request(request)
            self._deadline()
            require(self.max_outer_requests is None or self.stats["outer_requests"] < self.max_outer_requests, "stepwise_outer_request_limit")
            ordinal = self.stats["outer_requests"]
            self.stats["outer_requests"] += 1
            self.stats["selection_boundaries"] += 1
            state = self._public_state(request, ordinal)
            before = deepcopy(self.stats["local_usage"])
            boundary = {"outer_ordinal": ordinal,
                "state_id": state.state_id, "state_sha256": digest(state.as_dict()),
                "public_request_sha256": digest(request), "variant": self.variant}
            if self.fill_instruction_policy != "legacy-fill-v1":
                boundary.update(design=self.design, fill_instruction_policy=self.fill_instruction_policy,
                    fill_instruction_sha256=digest(self.fill_instruction),
                    zero_argument_policy=self.zero_argument_policy)
            self._emit("processor_stepwise_boundary", boundary)
            response = self._rf(state) if self.variant == "rf" else self._ready(state)
            response = deepcopy(response)
            response["usage"] = {k: self.stats["local_usage"][k] - before[k] for k in before}
            response["provider_metadata"] = dict(response.get("provider_metadata", {}),
                harness_design=self.design, aggregate_local_usage=True,
                external_usage_included=False, outer_ordinal=ordinal, variant=self.variant)
            self._emit("processor_business_response", {"outer_ordinal": ordinal,
                "h0_exact_pass_through": False, "response": response})
            return response
        except Exception as exc:
            self.stats["failed"] = True
            self._emit("processor_stopped", {"error_type": type(exc).__name__,
                                             "code": getattr(exc, "code", None)})
            raise
        finally:
            self.lock.release()
