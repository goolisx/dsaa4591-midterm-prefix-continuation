"""Internal, bounded read_context loops; no internal action reaches BFCL.

Jev sees the complete previously public history. The executor sees exactly the
deterministic view, with restored blocks inserted in original roles and order.
"""
from __future__ import annotations

from copy import deepcopy

from benchmark_probe.context_history import ContextHistory
from benchmark_probe.on_demand import digest, require
from benchmark_probe.stepwise import (FILL_INSTRUCTION, StepwiseProcessor, _json,
    _object, build_judge_payload, is_bfcl_empty_parameters, rf_candidates)
from fyp_pilot.protocol import Candidate, build_public_state, canonical_json, validate_execution


DESIGN = "public-request-recoverable-context-v1"
READ_TOOL = {"type": "function", "function": {"name": "read_context",
    "description": "Read one complete previously public history block by its directory ID. "
                   "This internal action does not execute a business tool.",
    "parameters": {"type": "object", "properties": {"block_id": {"type": "string"}},
                   "required": ["block_id"], "additionalProperties": False}}}
FILL_LOOKUP_INSTRUCTION = FILL_INSTRUCTION + (
    " You may instead call read_context once to request a previously public history "
    "block listed in context_directory. Otherwise execute the selected business "
    "action. Return exactly one tool call OR one actual user response. Directory "
    "entries contain metadata only. Internal lookup feedback is not environment "
    "truth. Original source_messages retain their roles and instruction priority."
)


def _metadata_state(state, directory, feedback):
    data = state.as_dict()
    content = data["observation"]["content"]
    content["context_directory"] = deepcopy(directory)
    content["internal_lookup_feedback"] = deepcopy(feedback)
    return build_public_state(**data)


class LookupProcessor(StepwiseProcessor):
    def __init__(self, local_generate, *, mode="L2", case_id, jev_decide,
                 lookup_decide=None, max_new_blocks_per_boundary=2,
                 max_new_blocks_per_episode=6, max_read_attempts_per_boundary=3,
                 max_read_attempts_per_episode=12, max_internal_boundaries=64, **kwargs):
        require(mode in {"L1", "L2", "L3", "L4"}, "lookup_invalid_mode")
        require(mode not in {"L3", "L4"} or callable(lookup_decide), "lookup_callback_required")
        for value in (max_new_blocks_per_boundary, max_new_blocks_per_episode,
                      max_read_attempts_per_boundary, max_read_attempts_per_episode,
                      max_internal_boundaries):
            require(type(value) is int and value > 0, "lookup_invalid_limit")
        route_callback = jev_decide
        def dispatch(request):
            protocol = request.get("decision_payload", {}).get("protocol")
            return (lookup_decide if protocol in {"lookup-approval-v1", "lookup-routing-v1"}
                    else route_callback)(request)
        kwargs.setdefault("zero_argument_policy", "bfcl-empty-v1")
        super().__init__(local_generate, mode="rf_jev", case_id=case_id,
                         jev_decide=dispatch, **kwargs)
        self.lookup_mode, self.design = mode, DESIGN
        self.history_store = ContextHistory()
        self.feedback = []
        self.max_new_boundary = max_new_blocks_per_boundary
        self.max_new_episode = max_new_blocks_per_episode
        self.max_reads_boundary = max_read_attempts_per_boundary
        self.max_reads_episode = max_read_attempts_per_episode
        self.max_internal = max_internal_boundaries
        self.stats.update(internal_boundaries=0, read_attempts=0, blocks_restored=0,
            reads_allowed=0, reads_denied=0, reads_unknown=0, reads_context_cap=0,
            reads_cached=0, proactive_reads=0)

    def summary(self):
        result = super().summary()
        result.update(design=DESIGN, mode=self.lookup_mode,
            visible_history="full" if self.lookup_mode == "L1" else "omitted_with_directory",
            judge_visible_history="full_previously_public_history",
            restored_blocks=sorted(self.history_store.restored),
            zero_argument_timing="after_lookup_or_business_choice",
            internal_calls_forwarded_to_official_executor=False,
            max_read_attempts_per_boundary=self.max_reads_boundary,
            max_read_attempts_per_episode=self.max_reads_episode,
            max_new_blocks_per_boundary=self.max_new_boundary,
            max_new_blocks_per_episode=self.max_new_episode,
            max_internal_boundaries=self.max_internal)
        return result

    def _record_execution(self, state, payload, selected, response, action, provenance):
        # This branch may normalize an explicit empty signature AFTER generation,
        # so the old Stepwise provenance's unconditional False does not apply.
        self.stats["executions_validated"] += 1
        self._emit("processor_execution_validated", {"state_id": state.state_id,
            "state_sha256": digest(state.as_dict()), "payload_hash": digest(payload),
            "choice_id": selected["id"], "selected_candidate": selected,
            "action": action, "message": response["message"],
            "tool_call_ids": [c["id"] for c in response["message"].get("tool_calls") or []],
            "message_sha256": digest(response["message"]),
            "provenance": dict(provenance, candidate_pool_sha256=digest(payload["candidates"]))})

    def _view_state(self, ordinal, *, additionally_restored=()):
        data = self._base_state.as_dict()
        indices = self.history_store.visible_indices(full=self.lookup_mode == "L1",
            additionally_restored=additionally_restored)
        messages = data["observation"]["content"]["source_messages"]
        data["observation"]["content"]["source_messages"] = [messages[i] for i in indices]
        visible_ids = {f"m{i:04d}" for i in indices}
        data["history"] = [m for m in data["history"] if m["id"] in visible_ids]
        state = build_public_state(**data)
        return _metadata_state(state, self.history_store.directory(), self.feedback)

    def _choice(self, protocol, state, questions, *, block=None):
        from benchmark_probe.context_bridge import make_choice_request
        binding = {"snapshot_id": state.state_id, "snapshot_sha256": digest(state.as_dict())}
        if block is not None:
            binding.update(block_id=block["block_id"], block_sha256=block["sha256"])
        req = make_choice_request(protocol, binding, state.as_dict(), questions,
                                  seed=self.seed, call_index=self.stats["total_calls_attempted"] + 1)
        # All lookup judgments use the same counters/deadline/transport ledger.
        req["max_output_tokens"] = self.cap
        response = self._call("judge", req, external=True)
        require(response.get("binding") == binding and response.get("payload_hash") == req["payload_hash"],
                "lookup_judgment_binding_mismatch")
        answers = response.get("answers")
        require(isinstance(answers, dict) and set(answers) == set(questions), "lookup_missing_answer")
        result = {}
        for key, question in questions.items():
            item = answers[key]
            require(isinstance(item, dict) and item.get("type") == "choice"
                    and item.get("choice") in question["criteria"], "lookup_invalid_choice")
            result[key] = item["choice"]
        self._emit("processor_lookup_judgment", {"protocol": protocol, "binding": binding,
            "payload_hash": req["payload_hash"], "answers": result})
        return result

    def _route(self, state):
        candidates = rf_candidates(state)
        payload = build_judge_payload(state, "rf", candidates)
        if self.lookup_mode != "L4" or not self.history_store.blocks:
            choice = self._select(payload)
        else:
            criteria = {c["id"]: canonical_json(c) for c in candidates}
            for item in self.history_store.directory():
                criteria["READ_" + item["block_id"]] = canonical_json({"kind": "internal_read", **item})
            choice = self._choice("lookup-routing-v1", state, {"decision": {"type": "choice",
                "instructions": "Choose one immediate business action or read a public history block. "
                    "Read only if useful for current user goal and constraints; do not assume hidden facts.",
                "criteria": criteria}})["decision"]
        return choice, payload, candidates

    def _fill_request(self, state, selected=None):
        data = state.as_dict()
        tools = [deepcopy(READ_TOOL)]
        tools += [t for t in data["tools"] if selected is None or
                  t["function"]["name"] == selected.get("tool_name")]
        return {"messages": [{"role": "system", "content": FILL_LOOKUP_INSTRUCTION},
            {"role": "user", "content": canonical_json({"state": data, "selection": selected})}],
            "tools": tools, "tool_choice": "auto", "max_output_tokens": self.cap, "seed": self.seed}

    def _read(self, block_id, full_state, ordinal, *, proactive=False, call=None):
        require(self._boundary_reads < self.max_reads_boundary
                and self.stats["read_attempts"] < self.max_reads_episode, "lookup_exhausted")
        self._boundary_reads += 1
        self.stats["read_attempts"] += 1
        block = self.history_store.get(block_id)
        cached = block_id in self.history_store.restored
        if not cached:
            require(self._boundary_new < self.max_new_boundary
                    and self.stats["blocks_restored"] < self.max_new_episode, "lookup_exhausted")
        if proactive:
            self.stats["proactive_reads"] += 1
        decision = "ALLOW"
        if self.lookup_mode in {"L3", "L4"} and not proactive:
            decision = self._choice("lookup-approval-v1", full_state, {"approval": {
                "type": "choice", "instructions": "Should the executor read this exact previously "
                    "public block to perform the current requested action? Use full public history. "
                    "Choose UNKNOWN when relevance cannot be determined.",
                "criteria": {"ALLOW": "Reading the requested block is relevant.",
                    "DENY": "Reading the requested block is unnecessary or irrelevant.",
                    "UNKNOWN": "Cannot determine whether this block is relevant."}}}, block=block)["approval"]
        status = {"DENY": "judge_declined", "UNKNOWN": "undetermined"}.get(decision, "restored")
        if decision == "ALLOW":
            candidate = self._view_state(ordinal, additionally_restored=[block_id])
            req = self._fill_request(candidate)
            self.stats["common_tokenize_attempts"] += 1
            count = self.count_tokens(deepcopy(req))
            require(type(count) is int and count >= 0, "invalid_common_token_count")
            if count > self.input_cap or count + self.cap > self.max_model_len:
                status = "CONTEXT_CAP"
                self.stats["reads_context_cap"] += 1
            else:
                if self.history_store.restore(block_id):
                    self._boundary_new += 1
                    self.stats["blocks_restored"] += 1
                else:
                    self.stats["reads_cached"] += 1
                self.stats["reads_allowed"] += 1
        elif decision == "DENY":
            self.stats["reads_denied"] += 1
        else:
            self.stats["reads_unknown"] += 1
        feedback = {"block_id": block_id, "block_sha256": block["sha256"], "status": status,
            "approval_is_environment_truth": False, "proactive": proactive,
            "tool_call": deepcopy(call)}
        self.feedback.append(feedback)
        self._emit("processor_context_read", dict(feedback,
            source_messages_sha256=digest(block["messages"]),
            original_roles=[m["role"] for m in block["messages"]],
            forwarded_to_official_executor=False, block_was_cached=cached))

    def _rf(self, state):
        self._base_state = state
        self.history_store.update(state.as_dict()["observation"]["content"]["source_messages"])
        require("read_context" not in state.tools_by_name, "lookup_business_name_collision")
        ordinal = self.stats["outer_requests"] - 1
        self._boundary_reads = self._boundary_new = 0
        while True:
            self._deadline()
            require(self.stats["internal_boundaries"] < self.max_internal, "lookup_internal_boundary_limit")
            self.stats["internal_boundaries"] += 1
            full_state = _metadata_state(state, self.history_store.directory(), self.feedback)
            visible = self._view_state(ordinal)
            self._emit("processor_context_view", {"state_id": state.state_id,
                "full_state_sha256": digest(full_state.as_dict()),
                "executor_view_sha256": digest(visible.as_dict()),
                "restored_blocks": sorted(self.history_store.restored),
                "directory": self.history_store.directory(), "mode": self.lookup_mode,
                "executor_source_messages": visible.as_dict()["observation"]["content"]["source_messages"]})
            choice, payload, candidates = self._route(full_state)
            if choice.startswith("READ_"):
                self._read(choice[5:], full_state, ordinal, proactive=True)
                continue
            selected = next(c for c in candidates if c["id"] == choice)
            self.stats["fills_attempted"] += 1
            response = self._call("fill", self._fill_request(visible, selected))
            message = response["message"]
            calls = message.get("tool_calls")
            if calls:
                call = self._one_tool_call(message)
                name = call["function"].get("name")
                arguments = _json(call["function"].get("arguments"), "lookup_invalid_arguments")
                if name == "read_context":
                    _object(arguments, {"block_id"}, "lookup_invalid_read_arguments")
                    self._read(arguments["block_id"], full_state, ordinal, call=call)
                    continue
                require(selected["kind"] == "tool" and name == selected["tool_name"], "lookup_tool_changed")
                action = {"kind": "tool", "tool_name": name, "arguments": arguments}
            else:
                action = {"kind": "message", "content": message.get("content")}
            source = "model_fill"
            arguments_rewritten = False
            if (action["kind"] == "tool" and self.zero_argument_policy == "bfcl-empty-v1"
                    and is_bfcl_empty_parameters(state.tools_by_name[action["tool_name"]]["parameters"])):
                action["arguments"] = {}
                arguments_rewritten = arguments != {}
                response = deepcopy(response)
                response["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
                self.stats["zero_argument_calls_constructed"] += 1
                source = "program_zero_args_after_lookup_choice"
            action = validate_execution(Candidate(selected["id"], selected["kind"], selected["intent"],
                selected.get("tool_name")), action, state)
            self._record_execution(state, payload, selected, response, action, {
                "source": source, "wrapper_generated_by_program": source != "model_fill",
                "arguments_rewritten": arguments_rewritten,
                "lookup_mode": self.lookup_mode, "executor_view_sha256": digest(visible.as_dict()),
                "full_state_sha256": digest(full_state.as_dict()),
                "original_model_message_sha256": digest(message),
                **({"zero_argument_policy": self.zero_argument_policy,
                    "parameter_schema_sha256": digest(state.tools_by_name[action["tool_name"]]["parameters"]),
                    "fill_model_called": True} if source != "model_fill" else {})})
            return response
