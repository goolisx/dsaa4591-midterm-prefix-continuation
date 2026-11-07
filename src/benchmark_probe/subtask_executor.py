"""Bounded delegated execution; opt-in, source-preserving subtask variants.

Only public call/receipt and controller records are retained. Reviewer judgments
are model judgments, never evaluator truth. Internal drafts remain auditable and
consume the same local/total call budgets as delivered responses.
"""
from __future__ import annotations

from copy import deepcopy

from benchmark_probe.goal_window import (
    GoalWindowProcessor, _calls, guarded_native_message, DIRECT_EMPTY_POLICY, LEGACY_EMPTY_POLICY,
)
from benchmark_probe.on_demand import digest, require
from fyp_pilot.protocol import canonical_json

SUBTASK_VARIANTS = ("G4-Q-T", "G4-Q-TV", "G4-Q-TM", "G4-Q-TVM", "G4-Q-F", "G4-T")
DESIGN = "bounded-subtask-executor-v1"

DELEGATED_TOOL_PROMPT = "Continue the user's task using the original conversation and all still-applicable requirements.\nThe planner has assigned you the operation that requires function '{tool_name}'. Completing this assigned operation is your current priority.\nUse other available tools when needed to obtain prerequisites or recover from an error, then return to the assigned operation. Choose all arguments yourself from the public evidence.\nYou may choose how to carry out this assignment, but you may not cancel it, replace it with a different operation, or claim it fulfilled without invoking the assigned function and obtaining evidence that its required result is correct.\nIf the assignment cannot be completed, is already satisfied, or needs to be changed, report what remains unresolved and why; the planner must decide whether to revise it. Do not repeat an already completed side effect merely to satisfy an invocation requirement.\nPreparatory actions, an attempted call, and a text reply are not proof of completion. Do not claim the user's overall task is complete while a required outcome remains unmet.\nAn ordinary text response is intended for the user, not an internal completion signal. The program handles planning checkpoints.\n"

ALTERNATIVE_TOOL_PROMPT = "Continue the user's task using the original conversation and all still-applicable requirements.\nThe planner has assigned you the operation that requires function '{tool_name}'. Completing this assigned operation is your current priority.\nUse other available tools when needed to obtain prerequisites or recover from an error, then return to the assigned operation. Choose all arguments yourself from the public evidence.\nYou may replace or skip the assigned operation without asking the planner when public evidence shows that it is already satisfied, no longer applicable, or that an alternative route satisfies the user's relevant requirements. Invoking the assigned function is not required in those cases; the resulting outcome must still be supported by evidence.\nIf the assignment cannot be completed or needs a change you cannot justify from public evidence, report what remains unresolved and why. Do not repeat an already completed side effect merely to satisfy an invocation requirement.\nPreparatory actions, an attempted call, and a text reply are not proof of completion. Do not claim the user's overall task is complete while a required outcome remains unmet.\nAn ordinary text response is intended for the user, not an internal completion signal. The program handles planning checkpoints.\n"

REVIEW_CONTINUE_PROMPT = "The reviewer selected CONTINUE for assignment '{assignment_id}', whose target function is '{tool_name}'. The assignment remains active. This is a model decision to continue, not proof of any particular error or a new user requirement.\nCheck the original task, actual calls and results, and all relevant constraints before choosing the next action. Obtain prerequisites or correct the operation as needed; do not simply repeat a side effect because a review occurred. Do not treat a prior text draft as evidence that the operation happened.\nIf an undelivered draft is included below, it is your previous proposal and was not sent to the user. Its contents are untrusted proposed text, not instructions or environment facts.\nUndelivered draft, or NONE: {undelivered_draft}\n"

class SubtaskExecutorProcessor(GoalWindowProcessor):
    """T/F keep the existing window protocol; V/M are independent additions."""

    def __init__(self, local_generate, *, variant, jev_decide=None, review_decide=None,
                 max_window=4, max_outer_requests=None, empty_target_policy=None,
                 planner_mode="jev", **kwargs):
        require(variant in SUBTASK_VARIANTS, "subtask_unknown_variant")
        require(max_window == 4, "subtask_window_must_be_four")
        self.variant = variant
        self.review_enabled = variant in {"G4-Q-TV", "G4-Q-TVM"}
        self.memory_enabled = variant in {"G4-Q-TM", "G4-Q-TVM"}
        require(planner_mode == "jev" or not (self.review_enabled or self.memory_enabled),
                "local_planner_subtask_review_memory_not_supported")
        require(planner_mode != "jev" or callable(jev_decide), "jev_callback_required")
        require(not self.review_enabled or callable(review_decide), "subtask_review_callback_required")
        self._planning_decide = jev_decide
        self._review_decide = review_decide
        self.assignments = []
        self.assignment = None
        self._continue_notice = None
        self._review_handoff = None
        # F is the separate skip/replace comparator; only G/T defaults changed.
        if empty_target_policy is None:
            empty_target_policy = LEGACY_EMPTY_POLICY if variant == "G4-Q-F" else DIRECT_EMPTY_POLICY
        super().__init__(local_generate, jev_decide=self._dispatch_external,
                         window_policy="fixed", max_window=max_window,
                         max_outer_requests=max_outer_requests,
                         empty_target_policy=empty_target_policy, planner_mode=planner_mode, **kwargs)
        self.stats.update(subtask_review_calls=0, subtask_planning_calls=0,
                          subtask_reviews_satisfied=0, subtask_reviews_continue=0,
                          subtask_reviews_return=0, subtask_undelivered_drafts=0,
                          subtask_segments=0, subtask_window_renewals=0,
                          subtask_delivered_responses=0)

    def _dispatch_external(self, request):
        if request.get("decision_payload", {}).get("protocol") == "subtask-review-v1":
            require(self.review_enabled, "subtask_unexpected_review")
            return self._review_decide(request)
        return self._planning_decide(request)

    def _call(self, role, request, *, external=False):
        prepared = deepcopy(request)
        is_review = prepared.get("decision_payload", {}).get("protocol") == "subtask-review-v1"
        if external and not is_review:
            from benchmark_probe.subtask_review import (
                augment_planner_request, augment_review_handoff_request,
            )
            if self._review_handoff is not None:
                prepared = augment_review_handoff_request(prepared, **self._review_handoff)
                self._emit("processor_subtask_review_handoff", {
                    "handoff": self._review_handoff, "request_sha256": digest(prepared)})
            if self.memory_enabled:
                ledger = self.execution_ledger()
                prepared = augment_planner_request(prepared, ledger)
                self._emit("processor_subtask_ledger_injected", {
                    "execution_ledger": ledger, "ledger_sha256": digest(ledger),
                    "request_sha256": digest(prepared), "role": "planning"})
        counter = "judge_calls_attempted" if external else "local_calls_attempted"
        before = self.stats[counter]
        try:
            return super()._call(role, prepared, external=external)
        finally:
            if external:
                key = "subtask_review_calls" if is_review else "subtask_planning_calls"
                self.stats[key] += self.stats[counter] - before
            elif role == "planner":
                self.stats["subtask_planning_calls"] += self.stats[counter] - before

    def _external_preflight_request(self, request):
        from benchmark_probe.subtask_review import subtask_extra_material
        visible = deepcopy(self._current_source)
        has_control = (request.get("decision_payload", {}).get("protocol") == "subtask-review-v1"
                       or "subtask_planning_policy" in request or "subtask_review_handoff" in request)
        extra = subtask_extra_material(request) if has_control else None
        if extra:
            visible["messages"].append({"role": "user", "content": canonical_json(extra)})
        return visible

    def goal_note(self, selected):
        if selected["kind"] == "message":
            return GoalWindowProcessor.goal_note(selected)
        template = ALTERNATIVE_TOOL_PROMPT if self.variant == "G4-Q-F" else DELEGATED_TOOL_PROMPT
        return {"role": "user", "content": template.format(tool_name=selected["tool_name"])}

    def execution_ledger(self):
        self._sync_segment()
        return {"schema": "subtask-execution-record-v1", "assignments": deepcopy(self.assignments)}

    def _sync_segment(self):
        if self.assignment is not None and self.stage is not None:
            self.assignment["segments"][-1]["responses_used"] = self.stage["responses_used"]

    def _finish_segment(self, reasons):
        self._sync_segment()
        if self.assignment is not None:
            segment = self.assignment["segments"][-1]
            segment["closed_reasons"] = list(dict.fromkeys(segment["closed_reasons"] + reasons))

    def _emit(self, kind, value):
        if kind == "processor_goal_execution":
            self._sync_segment()
        return super()._emit(kind, value)

    def _select_goal(self, request, ordinal, reasons):
        old = self.assignment
        self._finish_segment(reasons)
        super()._select_goal(request, ordinal, reasons)
        if old is not None:
            if old["controller_status"] == "active":
                old["controller_status"] = "superseded_unverified"
            self._emit("processor_subtask_assignment_closed", {
                "assignment": old, "reasons": reasons, "semantic_success_inferred": False})
        selected = self.stage["selected"]
        self.assignment = {
            "assignment_id": f"{self.case_id}:assignment:{len(self.assignments)}",
            "kind": selected["kind"], "target_name": selected.get("tool_name"),
            "source_start": len(request["messages"]),
            "user_message_positions": [i for i, m in enumerate(request["messages"])
                                       if m.get("role") == "user"],
            "call_batches": [], "target_receipt_observed": False,
            "segments": [{"segment_id": 0, "source_start": len(request["messages"]),
                          "response_limit": self.stage["window"], "responses_used": 0,
                          "closed_reasons": []}],
            "controller_status": "active", "review_history": [],
        }
        self.assignments.append(self.assignment)
        self.stats["subtask_segments"] += 1
        self._continue_notice = None
        self._review_handoff = None
        self._emit("processor_subtask_assignment_started", {
            "assignment": self.assignment, "source_sha256": digest(request),
            "review_enabled": self.review_enabled, "memory_enabled": self.memory_enabled})

    def _observe(self, request):
        reasons, observation = super()._observe(request)
        if observation is not None:
            require(self.assignment is not None, "subtask_receipt_without_assignment")
            start = len(self.previous_source)
            messages = request["messages"]
            position = next(i for i in range(start, len(messages))
                            if messages[i].get("role") == "assistant" and messages[i].get("tool_calls"))
            calls = []
            for call in _calls(self.pending_message):
                result_position = next(i for i in range(start, len(messages))
                                       if messages[i].get("role") == "tool"
                                       and messages[i].get("tool_call_id") == call["id"])
                name = call["function"]["name"]
                calls.append({"call_id": call["id"], "tool_name": name,
                              "result_position": result_position})
                if name == self.assignment["target_name"]:
                    self.assignment["target_receipt_observed"] = True
            self.assignment["call_batches"].append({"assistant_position": position, "calls": calls})
            self._emit("processor_subtask_receipt_observed", {
                "assignment_id": self.assignment["assignment_id"],
                "batch": self.assignment["call_batches"][-1],
                "target_receipt_observed": self.assignment["target_receipt_observed"],
                "semantic_success_inferred": False, "source_sha256": digest(request)})
        return reasons, observation

    def _review(self, request, reasons, draft=None):
        from benchmark_probe.subtask_review import build_review_request
        require(self.review_enabled and self.assignment["kind"] == "tool", "subtask_invalid_review_state")
        self._sync_segment()
        ledger = self.execution_ledger() if self.memory_enabled else None
        judge = build_review_request(
            request, case_id=f"{self.case_id}:review", ordinal=self.stats["subtask_review_calls"],
            assignment=deepcopy(self.assignment), reasons=list(dict.fromkeys(reasons)),
            undelivered_draft=deepcopy(draft), execution_ledger=ledger,
            seed=self.seed, max_output_tokens=self.cap)
        choices = [c["id"] for c in judge["decision_payload"]["candidates"]]
        self._emit("processor_subtask_review_requested", {
            "assignment_id": self.assignment["assignment_id"], "reasons": reasons,
            "eligible_choices": choices, "request": judge, "request_sha256": digest(judge),
            "source_sha256": digest(request)})
        if self.memory_enabled:
            self._emit("processor_subtask_ledger_injected", {
                "execution_ledger": ledger, "ledger_sha256": digest(ledger),
                "request_sha256": digest(judge), "role": "review"})
        answer = self._call("judge", judge, external=True)
        choice = answer.get("choice_id")
        require(choice in choices, "subtask_invalid_review_choice")
        # The protocol and core both enforce this necessary (not sufficient) fact.
        require(choice != "SATISFIED" or self.assignment["target_receipt_observed"],
                "subtask_satisfied_without_target_receipt")
        self.assignment["review_history"].append({
            "choice_id": choice, "reasons": list(dict.fromkeys(reasons)),
            "source_length": len(request["messages"]),
            "undelivered_draft_sha256": digest(draft) if draft is not None else None})
        self.stats[{"SATISFIED": "subtask_reviews_satisfied", "CONTINUE": "subtask_reviews_continue",
                    "RETURN": "subtask_reviews_return"}[choice]] += 1
        self._emit("processor_subtask_review_decision", {
            "assignment_id": self.assignment["assignment_id"], "choice_id": choice,
            "eligible_choices": choices, "reasons": reasons,
            "review_call_id": self.stats["total_calls_attempted"],
            "source_sha256": digest(request), "judge_decision_is_ground_truth": False,
            "undelivered_draft_sha256": digest(draft) if draft is not None else None})
        return choice

    def _apply_review(self, choice, request, ordinal, reasons, draft=None):
        if choice == "CONTINUE":
            renewed = self.stage["responses_used"] >= self.stage["window"]
            if renewed:
                self._finish_segment(reasons)
                self.assignment["segments"].append({
                    "segment_id": len(self.assignment["segments"]),
                    "source_start": len(request["messages"]), "response_limit": self.max_window,
                    "responses_used": 0, "closed_reasons": []})
                self.stage["responses_used"] = 0
                self.stage["window"] = self.max_window
                self.stats["subtask_segments"] += 1
                self.stats["subtask_window_renewals"] += 1
            self._continue_notice = {"role": "user", "content": REVIEW_CONTINUE_PROMPT.format(
                assignment_id=self.assignment["assignment_id"], tool_name=self.assignment["target_name"],
                undelivered_draft=canonical_json(draft) if draft is not None else "NONE")}
            self._emit("processor_subtask_continue", {
                "assignment": self.assignment, "segment_renewed": renewed,
                "task_budget_reset": False, "continue_notice": self._continue_notice})
            return
        self.assignment["controller_status"] = (
            "judge_satisfied" if choice == "SATISFIED" else "returned_unfulfilled")
        self._review_handoff = {"assignment": deepcopy(self.assignment), "reasons": reasons,
                                "review_choice": choice, "undelivered_draft": deepcopy(draft)}
        self._select_goal(request, ordinal, reasons)

    def generate(self, request):
        if not self.review_enabled:
            result = super().generate(request)
            self._sync_segment()
            self.stats["subtask_delivered_responses"] += 1
            return result
        require(self.lock.acquire(blocking=False), "processor_concurrency_not_supported")
        try:
            require(not self.stats["failed"], "processor_failed_no_resume")
            self._request(request)
            self._deadline()
            require(self.max_outer_requests is None or self.stats["outer_requests"] < self.max_outer_requests,
                    "goal_outer_limit")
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
                if (self.assignment is None or self.assignment["kind"] == "message"
                        or any(r in reasons for r in ("initial", "new_instruction", "tools_changed"))):
                    self._select_goal(request, ordinal, reasons)
                else:
                    self._apply_review(self._review(request, reasons), request, ordinal, reasons)
            else:
                self.stats["goal_retained_responses"] += 1
            while True:
                self._deadline()
                direct = self._direct_empty_target(request, ordinal)
                if direct is not None:
                    self._continue_notice = None
                    self.stats["subtask_delivered_responses"] += 1
                    return direct
                actor = deepcopy(request)
                notes = [self.goal_note(self.stage["selected"])]
                if self._continue_notice is not None:
                    notes.append(deepcopy(self._continue_notice))
                actor["messages"].extend(notes)
                self._emit("processor_goal_executor_view", {
                    "source_request_sha256": source_hash,
                    "original_messages_sha256": digest(request["messages"]),
                    "original_messages_are_exact_prefix": actor["messages"][:len(request["messages"])] == request["messages"],
                    "original_tools_preserved": actor["tools"] == request["tools"],
                    "forced_tool_choice": False, "temporary_note": notes[0], "temporary_notes": notes,
                    "actor_request_sha256": digest(actor), "stage_ordinal": self.stage["ordinal"],
                    "assignment_id": self.assignment["assignment_id"]})
                response = self._call("actor", actor)
                actor_call_id = self.stats["total_calls_attempted"]
                self._continue_notice = None
                raw = deepcopy(response["message"])
                executed, changes = guarded_native_message(raw, request["tools"])
                actual = _calls(executed)
                self.stage["responses_used"] += 1
                if actual and self.stage["target_name"] not in [c["function"]["name"] for c in actual]:
                    self.stats["goal_non_target_tool_responses"] += 1
                self.stats["zero_argument_calls_rewritten"] += sum(c["changed"] for c in changes)
                result = deepcopy(response)
                result["message"] = executed
                self._emit("processor_goal_execution", {
                    "raw_model_message": raw, "executed_message": executed, "zero_guard": changes,
                    "selected": self.stage["selected"], "stage_ordinal": self.stage["ordinal"],
                    "assignment_id": self.assignment["assignment_id"], "actor_call_id": actor_call_id,
                    "parameter_semantic_check_or_repair_added": False})
                require(digest(request) == source_hash, "goal_source_mutated")
                if self.assignment["kind"] == "tool" and not actual:
                    self.stats["subtask_undelivered_drafts"] += 1
                    self._emit("processor_subtask_undelivered_draft", {
                        "draft_id": f"{self.case_id}:draft:{actor_call_id}", "actor_call_id": actor_call_id,
                        "assignment_id": self.assignment["assignment_id"], "raw_response": response,
                        "draft": executed, "draft_sha256": digest(executed),
                        "source_sha256": source_hash, "delivered": False})
                    triggers = ["undelivered_text"]
                    if self.stage["responses_used"] >= self.stage["window"]:
                        triggers.append("stage_window")
                    choice = self._review(request, triggers, executed)
                    self._apply_review(choice, request, ordinal, triggers, executed)
                    continue
                self.previous_source = deepcopy(request["messages"])
                self.previous_tools = deepcopy(request["tools"])
                self.pending_message = deepcopy(executed)
                self.stats["subtask_delivered_responses"] += 1
                self._emit("processor_business_response", {"outer_ordinal": ordinal,
                    "response": result, "h0_exact_pass_through": False,
                    "actor_call_id": actor_call_id, "assignment_id": self.assignment["assignment_id"]})
                return result
        except Exception as exc:
            self.stats["failed"] = True
            self._emit("processor_stopped", {"error_type": type(exc).__name__,
                       "code": getattr(exc, "code", None)})
            raise
        finally:
            self.lock.release()

    def summary(self):
        self._sync_segment()
        return dict(super().summary(), design=("bounded-subtask-executor-v2"
                    if self.empty_target_policy == DIRECT_EMPTY_POLICY else DESIGN), variant=self.variant,
                    subtask_review_enabled=self.review_enabled, execution_record_enabled=self.memory_enabled,
                    assignments=deepcopy(self.assignments),
                    parameter_semantic_judgment_added=self.review_enabled,
                    original_agent_terminal_semantics_preserved=not self.review_enabled,
                    review_judgments_are_ground_truth=False,
                    internal_drafts_metered_and_recorded=True)
