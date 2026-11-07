"""Opt-in function-goal episodes with fixed or confidence-based review windows.

Business tools and final-message interpretation belong to the original agent.
The controller emits explicit-empty target calls directly or prepares a derived
model request. It does not classify or repair semantic execution errors.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR
import math
import random

from benchmark_probe.on_demand import OnDemandProcessor, digest, public_state, require
from benchmark_probe.stepwise import (
    JUDGE_INSTRUCTION, build_judge_payload, is_bfcl_empty_parameters, rf_candidates,
)
from fyp_pilot.protocol import ProtocolError, canonical_json

DESIGN = "function-goal-window-v2"
DIRECT_EMPTY_DESIGN = "function-goal-window-v3"
DIRECT_EMPTY_POLICY = "selected-empty-direct-v1"
LEGACY_EMPTY_POLICY = "post-generation-v1"
EMPTY_TARGET_POLICIES = (DIRECT_EMPTY_POLICY, LEGACY_EMPTY_POLICY)
WINDOW_POLICIES = ("fixed", "confidence", "reference-random")


def validated_distribution(answer, candidate_ids):
    """Keep provider values; display-rounding tolerance is not a routing cutoff."""
    require(isinstance(answer, dict), "goal_distribution_missing")
    confidence, probabilities = answer.get("confidence"), answer.get("probabilities")
    require(type(confidence) in (int, float) and math.isfinite(confidence)
            and 0 <= confidence <= 1, "goal_invalid_confidence")
    require(isinstance(probabilities, dict) and set(probabilities) == set(candidate_ids),
            "goal_probability_menu_mismatch")
    require(all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1
                for p in probabilities.values()), "goal_invalid_probability")
    require(abs(sum(probabilities.values()) - 1) <= 0.020000001,
            "goal_probability_mass")
    choice = answer.get("choice")
    require(choice in probabilities and probabilities[choice] == max(probabilities.values()),
            "goal_probability_choice_mismatch")
    return {"choice": choice, "confidence": confidence,
            "probabilities": deepcopy(probabilities), "option_count": len(probabilities)}


def confidence_window(confidence, maximum):
    """Equal-width bins; c=0 and c=1 have defined bounded endpoints."""
    require(type(maximum) is int and maximum >= 1, "goal_invalid_window")
    require(type(confidence) in (int, float) and math.isfinite(confidence)
            and 0 <= confidence <= 1, "goal_invalid_confidence")
    bucket = int((Decimal(str(confidence)) * maximum).to_integral_value(rounding=ROUND_FLOOR))
    return min(maximum, 1 + bucket)


def guarded_native_message(message, tools):
    """Same explicit-empty rule as N0Z, applied after actual native generation."""
    executed = deepcopy(message)
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    changes = []
    for call in executed.get("tool_calls") or []:
        function = call.get("function", {})
        name = function.get("name")
        if name in schemas and is_bfcl_empty_parameters(schemas[name]):
            original = function.get("arguments")
            function["arguments"] = "{}"
            changes.append({"call_id": call.get("id"), "tool_name": name,
                            "schema_sha256": digest(schemas[name]),
                            "changed": original != "{}", "raw_arguments": original})
    return executed, changes


def _calls(message):
    """A read-only call identity; business argument validity stays with the host."""
    calls = message.get("tool_calls") or []
    require(isinstance(calls, list), "goal_invalid_call_batch")
    seen, result = set(), []
    for call in calls:
        require(isinstance(call, dict) and call.get("type") == "function",
                "goal_invalid_call_envelope")
        cid, function = call.get("id"), call.get("function")
        require(isinstance(cid, str) and cid and cid not in seen,
                "goal_duplicate_or_missing_call_id")
        require(isinstance(function, dict) and isinstance(function.get("name"), str)
                and isinstance(function.get("arguments"), str), "goal_invalid_call_envelope")
        seen.add(cid)
        result.append({"id": cid, "function": deepcopy(function)})
    return result


class GoalWindowProcessor(OnDemandProcessor):
    def __init__(self, local_generate, *, window_policy, max_window,
                 max_outer_requests=32, reference_confidences=None,
                 repeat_checkpoint=False, empty_target_policy=DIRECT_EMPTY_POLICY,
                 planner_mode="jev", max_planning_calls=None, **kwargs):
        require(planner_mode in {"jev", "local-function-name-v1", "isolated-numbered-planner-v1"}, "goal_unknown_planner_mode")
        super().__init__(local_generate, mode="jev" if planner_mode == "jev" else "self", **kwargs)
        self.planner_mode = planner_mode
        self.active_local_planning = False
        self.max_planning_calls = self.max_judge_calls if max_planning_calls is None else max_planning_calls
        require(type(self.max_planning_calls) is int and self.max_planning_calls > 0,
                "goal_invalid_planning_budget")
        require(window_policy in WINDOW_POLICIES, "goal_unknown_window_policy")
        require(planner_mode == "jev" or window_policy == "fixed",
                "local_planner_requires_fixed_window")
        require(type(max_window) is int and max_window >= 1, "goal_invalid_window")
        require(max_outer_requests is None or (type(max_outer_requests) is int and max_outer_requests > 0),
                "goal_invalid_outer_budget")
        require(type(repeat_checkpoint) is bool, "goal_invalid_repeat_setting")
        require(empty_target_policy in EMPTY_TARGET_POLICIES, "goal_invalid_empty_target_policy")
        self.empty_target_policy = empty_target_policy
        self.window_policy, self.max_window = window_policy, max_window
        self.max_outer_requests, self.repeat_checkpoint = max_outer_requests, repeat_checkpoint
        self.reference = tuple(reference_confidences or ())
        if window_policy == "reference-random":
            require(bool(self.reference), "goal_reference_distribution_required")
            for value in self.reference:
                confidence_window(value, max_window)
        else:
            require(not self.reference, "goal_unexpected_reference_distribution")
        self.rng = random.Random(digest({"case": self.case_id, "seed": self.seed,
                                       "schedule": "reference-random-v1"}))
        self.stage = None
        self.previous_source = None
        self.previous_tools = None
        self.pending_message = None
        self.last_batch_fingerprint = None
        self.stats.update(goal_stages=0, goal_window_only_handoffs=0,
                          goal_target_handoffs=0, goal_non_target_tool_responses=0,
                          goal_metadata_unusable=0, goal_confidence_fallback_windows=0,
                          zero_argument_calls_rewritten=0, zero_argument_calls_constructed=0,
                          goal_retained_responses=0, planning_calls_attempted=0,
                          planning_local_calls_attempted=0, planning_jev_calls_attempted=0)

    def summary(self):
        return dict(super().summary(), design=(DIRECT_EMPTY_DESIGN
                    if self.empty_target_policy == DIRECT_EMPTY_POLICY else DESIGN),
                    empty_target_policy=self.empty_target_policy,
                    planner_mode=self.planner_mode, max_planning_calls=self.max_planning_calls,
                    window_policy=self.window_policy,
                    max_window=self.max_window, max_outer_requests=self.max_outer_requests,
                    reference_distribution_sha256=digest(self.reference) if self.reference else None,
                    repeat_checkpoint=self.repeat_checkpoint,
                    active_stage=deepcopy(self.stage),
                    parameter_semantic_judgment_added=False,
                    parameter_view_optimization_enabled=False,
                    original_agent_terminal_semantics_preserved=True)

    def _external_preflight_request(self, request):
        return deepcopy(self._current_source)

    @staticmethod
    def goal_note(selected):
        target = ("Prepare a user-facing response using the original conversation."
                  if selected["kind"] == "message" else
                  "Work toward an invocation of function " + repr(selected["tool_name"]) + ".")
        return {"role": "user", "content":
                "Planner goal for the current execution segment: " + target +
                " Respect the original conversation and its instructions. "
                "Use any currently available tools to obtain prerequisites or adjust your approach. "
                "Choose argument values yourself from the available evidence. "
                "An ordinary text response is a response to the user, not an internal completion signal. "
                "The program will handle the next planning checkpoint. "
                "This goal is not evidence that the overall task is complete."}

    def _observe(self, request):
        messages = request["messages"]
        if self.previous_source is None:
            return ["initial"], None
        previous = self.previous_source
        require(len(messages) >= len(previous) and messages[:len(previous)] == previous,
                "goal_source_not_append_only")
        delta = messages[len(previous):]
        reasons = []
        if any(m.get("role") in {"user", "system"} for m in delta):
            reasons.append("new_instruction")
        if request["tools"] != self.previous_tools:
            reasons.append("tools_changed")
        expected = _calls(self.pending_message or {})
        batches = [m for m in delta if m.get("role") == "assistant" and m.get("tool_calls")]
        results = [m for m in delta if m.get("role") == "tool"]
        observation = None
        if expected:
            require(len(batches) == 1 and _calls(batches[0]) == expected,
                    "goal_host_call_changed_or_missing")
            ids = [c["id"] for c in expected]
            observed_ids = [m.get("tool_call_id") for m in results]
            require(len(observed_ids) == len(ids) and set(observed_ids) == set(ids),
                    "goal_unresolved_or_duplicate_receipt")
            # Do not declare success, normalize business data, or stop on an error string.
            paired = [{"function": c["function"], "result": deepcopy(next(
                m for m in results if m["tool_call_id"] == c["id"]))} for c in expected]
            fingerprint_rows = []
            for pair in paired:
                receipt = deepcopy(pair["result"])
                receipt.pop("tool_call_id", None)
                fingerprint_rows.append({"function": pair["function"], "receipt": receipt})
            fingerprint = digest(fingerprint_rows)
            names = [c["function"]["name"] for c in expected]
            if self.stage and self.stage["target_name"] in names:
                reasons.append("target_attempt_returned")
            if self.repeat_checkpoint and fingerprint == self.last_batch_fingerprint:
                reasons.append("repeat_checkpoint")
            self.last_batch_fingerprint = fingerprint
            observation = {"call_ids": ids, "functions": names,
                           "complete_batch": True, "batch_sha256": fingerprint,
                           "source_positions": list(range(len(previous), len(messages))),
                           "success_inferred": False}
        else:
            require(not batches and not results, "goal_unattributed_environment_events")
        if self.stage and self.stage["responses_used"] >= self.stage["window"]:
            reasons.append("stage_window")
        return reasons, observation

    def _select_goal(self, request, ordinal, reasons):
        state = public_state(request, self.case_id, ordinal, source_format_policy="preserve-v1")
        candidates = rf_candidates(state)
        payload = build_judge_payload(state, "rf", candidates)
        distribution = None
        raw_distribution = None
        metadata_issue = None
        window_source = "singleton"
        if len(candidates) == 1:
            selected = candidates[0]
            window, source_confidence = 1, None
        elif self.planner_mode != "jev":
            from benchmark_probe.local_goal_planner import (
                build_local_planner_request, parse_local_goal,
            )
            numbered = self.planner_mode == "isolated-numbered-planner-v1"
            if numbered:
                from benchmark_probe.numbered_local_planner import build_numbered_planner_request, parse_numbered_plan
            planner = (build_numbered_planner_request if numbered else build_local_planner_request)(request)
            answer = self._planning_call("planner", planner, external=False)
            name = parse_numbered_plan(answer, request)["function_name"] if numbered else parse_local_goal(answer, request)
            selected = next(c for c in candidates if
                (c["kind"] == "message" and name == "RESPOND")
                or (c["kind"] == "tool" and c["tool_name"] == name))
            window, source_confidence, window_source = self.max_window, None, "fixed"
            payload = {"protocol": self.planner_mode, "request": planner}
            self._emit("processor_local_goal_selected", {
                "planner_call_id": self.stats["total_calls_attempted"],
                "raw_model_message": answer["message"], "selected_function_name": name,
                "selected": selected, "source_request_sha256": digest(request),
                "planner_request_sha256": digest(planner), "output_repaired": False,
                "arguments_generated_by_planner": False})
        else:
            judge = {"messages": [{"role": "system", "content": JUDGE_INSTRUCTION},
                                  {"role": "user", "content": canonical_json(payload)}],
                     "tools": [], "seed": self.seed, "max_output_tokens": self.cap,
                     "decision_payload": payload, "payload_hash": digest(payload),
                     "decision_metadata_policy": "goal-confidence-v1"}
            answer = self._planning_call("judge", judge, external=True)
            raw_distribution = deepcopy(answer.get("decision_distribution"))
            # Missing transport wiring is a protocol fault. Bad provider metadata
            # is a separately observed input, never a reason to invent confidence.
            require(isinstance(raw_distribution, dict) and
                    raw_distribution.get("choice") == answer.get("choice_id"),
                    "goal_decision_metadata_transport_missing_or_mismatched")
            require(answer.get("choice_id") in {c["id"] for c in candidates},
                    "goal_invalid_selected_option")
            try:
                distribution = validated_distribution(raw_distribution, [c["id"] for c in candidates])
            except ProtocolError as exc:
                metadata_issue = exc.code
                self.stats["goal_metadata_unusable"] += 1
            selected = next(c for c in candidates if c["id"] == answer["choice_id"])
            source_confidence = distribution["confidence"] if distribution is not None else None
            if self.window_policy == "fixed":
                window = self.max_window
                window_source = "fixed"
            elif self.window_policy == "confidence":
                if distribution is None:
                    window = 1
                    window_source = "metadata-unusable-one-response-fallback"
                    self.stats["goal_confidence_fallback_windows"] += 1
                else:
                    window = confidence_window(source_confidence, self.max_window)
                    window_source = "provider-confidence"
            else:
                source_confidence = self.rng.choice(self.reference)
                window = confidence_window(source_confidence, self.max_window)
                window_source = "frozen-reference-random"
        if self.stage is not None:
            self._emit("processor_goal_closed", {"stage": self.stage, "reasons": reasons,
                       "target_success_claimed": False, "source_sha256": digest(request)})
        self.stats["goal_stages"] += 1
        self.stage = {"ordinal": self.stats["goal_stages"] - 1, "selected": selected,
                      "target_name": selected.get("tool_name"), "window": window,
                      "responses_used": 0, "source_start": len(request["messages"]),
                      "tools_sha256": digest(request["tools"]),
                      "distribution": distribution, "raw_distribution": raw_distribution,
                      "metadata_issue": metadata_issue, "window_source": window_source,
                      "schedule_confidence": source_confidence}
        self._emit("processor_goal_started", {"stage": self.stage, "reasons": reasons,
                   "payload_hash": digest(payload), "source_sha256": digest(request),
                   "decision_payload": payload, "window_policy": self.window_policy,
                   "planner_mode": self.planner_mode})

    def _planning_call(self, role, request, *, external):
        require(self.stats["planning_calls_attempted"] < self.max_planning_calls,
                "planning_call_limit")
        before = self.stats["total_calls_attempted"]
        prior_planning = self.active_local_planning
        self.active_local_planning = not external
        try:
            return self._call(role, request, external=external)
        finally:
            self.active_local_planning = prior_planning
            attempted = self.stats["total_calls_attempted"] - before
            self.stats["planning_calls_attempted"] += attempted
            key = "planning_jev_calls_attempted" if external else "planning_local_calls_attempted"
            self.stats[key] += attempted

    def _direct_empty_target(self, request, ordinal):
        """Emit one host-executed call per planner assignment, never a model reply.

        Receipt validation and subsequent handoffs still use _observe. In T+V,
        CONTINUE renews a window, not the planner assignment: it must not
        silently repeat this call (which may have side effects).
        """
        if (self.empty_target_policy != DIRECT_EMPTY_POLICY
                or self.stage["selected"]["kind"] != "tool"
                or self.stage.get("direct_empty_target_emitted", False)):
            return None
        name = self.stage["target_name"]
        matches = [t["function"] for t in request["tools"]
                   if t["function"]["name"] == name]
        require(len(matches) == 1, "goal_selected_tool_missing_or_duplicate")
        schema = matches[0].get("parameters")
        if not is_bfcl_empty_parameters(schema):
            return None
        self._deadline()
        source_hash = digest(request)
        call_id = "goal_zero_" + digest({"case": self.case_id, "source": source_hash,
            "stage": self.stage["ordinal"], "outer": ordinal, "tool": name})[:32]
        executed = {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {
                "name": name, "arguments": "{}"}}]}
        provenance = {"source": "program_selected_empty", "wrapper_generated_by_program": True,
            "fill_model_called": False, "empty_target_policy": self.empty_target_policy,
            "parameter_schema_sha256": digest(schema), "semantic_success_inferred": False}
        result = {"message": executed, "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "provider_metadata": {**provenance, "independent_executor_generation": False,
                "submitted_business_message_generated_by_wrapper": True}}
        self.stage["direct_empty_target_emitted"] = True
        self.stage["responses_used"] += 1
        self.stats["zero_argument_calls_constructed"] += 1
        assignment = getattr(self, "assignment", None)
        identity = {"assignment_id": assignment["assignment_id"]} if assignment is not None else {}
        self._emit("processor_goal_execution", {
            "raw_model_message": None, "executed_message": executed, "zero_guard": [],
            "selected": self.stage["selected"], "stage_ordinal": self.stage["ordinal"],
            "source_request_sha256": source_hash, "actor_call_id": None,
            "provenance": provenance, "parameter_semantic_check_or_repair_added": False,
            **identity})
        self.previous_source = deepcopy(request["messages"])
        self.previous_tools = deepcopy(request["tools"])
        self.pending_message = deepcopy(executed)
        self._emit("processor_business_response", {"outer_ordinal": ordinal,
            "response": result, "h0_exact_pass_through": False, "actor_call_id": None,
            "provenance": provenance, **identity})
        return result

    def generate(self, request):
        require(self.lock.acquire(blocking=False), "processor_concurrency_not_supported")
        try:
            require(not self.stats["failed"], "processor_failed_no_resume")
            self._request(request)
            self._deadline()
            require(self.max_outer_requests is None or self.stats["outer_requests"] < self.max_outer_requests, "goal_outer_limit")
            source_hash = digest(request)
            self._current_source = deepcopy(request)
            ordinal = self.stats["outer_requests"]
            reasons, observation = self._observe(request)
            self.stats["outer_requests"] += 1
            if observation:
                self._emit("processor_goal_observation", observation)
            if reasons:
                if reasons == ["stage_window"]:
                    self.stats["goal_window_only_handoffs"] += 1
                if "target_attempt_returned" in reasons:
                    self.stats["goal_target_handoffs"] += 1
                self._select_goal(request, ordinal, reasons)
            else:
                self.stats["goal_retained_responses"] += 1
            direct = self._direct_empty_target(request, ordinal)
            if direct is not None:
                return direct
            actor = deepcopy(request)
            actor["messages"].append(self.goal_note(self.stage["selected"]))
            self._emit("processor_goal_executor_view", {
                "source_request_sha256": source_hash,
                "original_messages_sha256": digest(request["messages"]),
                "original_messages_are_exact_prefix": actor["messages"][:-1] == request["messages"],
                "original_tools_preserved": actor["tools"] == request["tools"],
                "forced_tool_choice": False, "temporary_note": actor["messages"][-1],
                "actor_request_sha256": digest(actor), "stage_ordinal": self.stage["ordinal"]})
            response = self._call("actor", actor)
            raw = deepcopy(response["message"])
            executed, changes = guarded_native_message(raw, request["tools"])
            actual = _calls(executed)
            self.stage["responses_used"] += 1
            if actual and self.stage["target_name"] not in [c["function"]["name"] for c in actual]:
                self.stats["goal_non_target_tool_responses"] += 1
            self.stats["zero_argument_calls_rewritten"] += sum(c["changed"] for c in changes)
            result = deepcopy(response)
            result["message"] = executed
            self._emit("processor_goal_execution", {"raw_model_message": raw,
                       "executed_message": executed, "zero_guard": changes,
                       "selected": self.stage["selected"], "stage_ordinal": self.stage["ordinal"],
                       "parameter_semantic_check_or_repair_added": False})
            require(digest(request) == source_hash, "goal_source_mutated")
            self.previous_source = deepcopy(request["messages"])
            self.previous_tools = deepcopy(request["tools"])
            self.pending_message = deepcopy(executed)
            self._emit("processor_business_response", {"outer_ordinal": ordinal,
                       "response": result, "h0_exact_pass_through": False})
            return result
        except Exception as exc:
            self.stats["failed"] = True
            self._emit("processor_stopped", {"error_type": type(exc).__name__,
                       "code": getattr(exc, "code", None)})
            raise
        finally:
            self.lock.release()
