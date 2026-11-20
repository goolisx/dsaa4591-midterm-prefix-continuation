"""Benchmark-agnostic HD-SpecTree-v2.1 Harness Core parameterized via TurnAffordanceProjector.

Zero benchmark conditionals exist in this module. TurnAffordanceProjector operates strictly
on PublicState with zero private lookahead (H-A1, H-A2, H-A3). When a stubborn Q2-A stop
conflict requires counterfactual branch arbitration, callers may optionally supply an
isolated sandbox_evaluator callback; environment-specific command builders, sandboxes, and
error predicates live strictly outside this core module.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from benchmark_probe.affordance_projector import (
    AffordanceConfig,
    ProjectedStateTypeSafe,
    TurnAffordanceProjector,
    is_empty_object_parameters,
    verify_response_public_feasibility,
)
from benchmark_probe.goal_window import _calls, guarded_native_message
from benchmark_probe.on_demand import digest, require
from benchmark_probe.subtask_executor import DELEGATED_TOOL_PROMPT

EPHEMERAL_STOP_ADV_PROMPT = (
    "Advisory checkpoint (non-binding): Before ending this turn, check whether operation "
    "'{tool_name}' (or a prerequisite lookup for it) is still required to satisfy every part "
    "of the user's current request.\n"
    "- If a required operation remains unexecuted, invoke the appropriate tool(s) now, copying "
    "all literal strings, numbers, identifiers, and formatting constraints verbatim from the "
    "user's original message.\n"
    "- If public tool results already confirm that the user's current request is completely "
    "satisfied (or cannot proceed without missing user information), you may reply to the user directly.\n"
)

EPHEMERAL_Q3_ADV_PROMPT = (
    "Advisory checkpoint (non-binding): Consider whether invoking '{tool_name}' first (for example, "
    "as a prerequisite lookup, state setup, or primary target operation) is more appropriate at this step.\n"
    "- If '{tool_name}' is appropriate and its required inputs are available in the conversation, invoke "
    "'{tool_name}' now while preserving all literal strings, identifiers, and constraints verbatim.\n"
    "- Otherwise, proceed with the most accurate tool call for the current state.\n"
)


def default_tool_error_str(content: str) -> bool:
    low = str(content or "").lower()
    return any(
        k in low
        for k in (
            '"error"',
            "'error'",
            "exception",
            "invalid",
            "not found",
            "no such file",
            "permission denied",
            "failed",
            "cannot ",
            "unauthorized",
            "does not exist",
            '"tool_error"',
        )
    )


def sanitize_public_message(msg: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = {"role", "content", "tool_calls", "tool_call_id", "name"}
    return {k: deepcopy(v) for k, v in msg.items() if k in allowed_keys}


def first_action_name(resp: dict[str, Any]) -> str:
    calls = _calls(resp["message"])
    if not calls:
        return "RESPOND"
    return calls[0]["function"]["name"]


def extract_turn_clean_tools(
    messages: list[dict[str, Any]], error_fn: Callable[[str], bool] = default_tool_error_str
) -> set[str]:
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx
    if last_user_idx < 0:
        return set()

    call_id_to_name: dict[str, str] = {}
    clean_tools: set[str] = set()
    for msg in messages[last_user_idx + 1 :]:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                cid = tc.get("id")
                fn = (tc.get("function") or {}).get("name")
                if cid and fn:
                    call_id_to_name[cid] = fn
        elif role == "tool":
            cid = msg.get("tool_call_id")
            fn = call_id_to_name.get(cid) or msg.get("name")
            if fn and not error_fn(msg.get("content", "")):
                clean_tools.add(fn)
    return clean_tools


def emit_direct_empty_response(
    request: dict[str, Any], tool_name: str, task_id: str, arm: str, outer_ordinal: int
) -> dict[str, Any] | None:
    matches = [t["function"] for t in request["tools"] if t["function"]["name"] == tool_name]
    if len(matches) != 1:
        return None
    schema = matches[0].get("parameters")
    if not is_empty_object_parameters(schema):
        return None
    call_id = "hd2_zero_" + digest(
        {"task": task_id, "arm": arm, "ordinal": outer_ordinal, "tool": tool_name}
    )[:27]
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": "{}"}}
        ],
    }
    return {"message": msg, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


class HDSpecTreeV21Core:
    """Unified HD-SpecTree-v2 / v2.1 Harness Core.

    TurnAffordanceProjector (H-A1/H-A2/H-A3) uses PublicState with zero lookahead;
    optional sandbox_evaluator handles isolated counterfactual Q2-A microtree rollouts.
    """

    def __init__(
        self,
        *,
        arm: str,
        task_id: str,
        seed: int,
        local_generate,
        jev_helper: ProjectedStateTypeSafe | None,
        record,
        config: AffordanceConfig,
        projector: TurnAffordanceProjector,
        n0_tape: dict[str, Any] | None = None,
        is_n0: bool = False,
        max_local_calls: int = 192,
        max_stop_checks: int | None = None,
        max_q3_checks: int | None = None,
        allow_repeat_stall_trigger: bool = False,
        enforce_single_q3_per_turn: bool = True,
        dedup_clean_tools_on_stop: bool = True,
        error_fn: Callable[[str], bool] = default_tool_error_str,
        sandbox_evaluator: Callable[..., tuple[int, dict[str, Any]]] | None = None,
        clock_before_fn: Callable[[], int] | None = None,
        clock_truncate_fn: Callable[[int], None] | None = None,
    ):
        self.arm = arm
        self.task_id = task_id
        self.seed = seed
        self.local_generate = local_generate
        self.jev = jev_helper
        self.record = record
        self.config = config
        self.projector = projector
        self.n0_tape = n0_tape
        self.is_n0 = bool(is_n0)
        self.max_local_calls = max_local_calls
        self.max_stop_checks = max_stop_checks
        self.max_q3_checks = max_q3_checks
        self.allow_repeat_stall_trigger = allow_repeat_stall_trigger
        self.enforce_single_q3_per_turn = enforce_single_q3_per_turn
        self.dedup_clean_tools_on_stop = dedup_clean_tools_on_stop
        self.error_fn = error_fn
        self.sandbox_evaluator = sandbox_evaluator
        self.clock_before_fn = clock_before_fn
        self.clock_truncate_fn = clock_truncate_fn

        self.outer_ordinal = 0
        self.local_calls = 0
        self.replayed_prefix_steps = 0
        self.diverged = bool(is_n0 or n0_tape is None)
        self.bifurcation_ordinal: int | None = None
        self.state_hashes_verified = 0
        self.sandbox_isolation_verifications = 0
        self.zero_arg_constructed = 0
        self.zero_arg_rewritten = 0

        self.triggers_evaluated = 0
        self.interventions_fired = 0
        self.quadrant_1_consensus = 0
        self.quadrant_2b_asym_passthrough = 0
        self.quadrant_2a_stop_conflicts = 0
        self.quadrant_3_tool_conflicts = 0
        self.post_advisory_consensus = 0
        self.q3_informed_refusals = 0
        self.q3_refusal_prefix_kept = 0
        self.feasibility_vetoes = 0
        self.stop_dedup_skipped = 0
        self.deleg_confirmed_stop = 0
        self.microtrees_spawned = 0
        self.microtrees_resolved_d1 = 0
        self.microtrees_expanded_d2 = 0
        self.microtree_branch1_wins = 0
        self.microtree_branch0_wins = 0

        self.last_user_count = 0
        self.turn_index = -1
        self.step_in_turn = 0
        self.stop_checked_in_turn = False
        self.q3_intervened_in_turn = False
        self.stop_checks_used = 0
        self.q3_checks_used = 0
        self.last_step_had_tool_error = False
        self.repeat_stall_detected = False
        self.prev_msg_len = 0
        self.prev_state_digest: str | None = None
        self.pending_prereq_target: str | None = None
        self.recorded_steps: list[dict[str, Any]] = []

    def _update_signals(self, request: dict[str, Any], cur_state_digest: str) -> None:
        msgs = request["messages"]
        user_cnt = sum(1 for m in msgs if m.get("role") == "user")
        new_msgs = msgs[self.prev_msg_len :]
        self.prev_msg_len = len(msgs)

        if user_cnt > self.last_user_count:
            self.turn_index += 1
            self.last_user_count = user_cnt
            self.step_in_turn = 0
            self.last_step_had_tool_error = False
            self.stop_checked_in_turn = False
            self.q3_intervened_in_turn = False
            self.pending_prereq_target = None
        else:
            tool_msgs = [m for m in new_msgs if m.get("role") == "tool"]
            if tool_msgs:
                self.last_step_had_tool_error = any(self.error_fn(m.get("content", "")) for m in tool_msgs)
            elif not self.enforce_single_q3_per_turn:
                self.last_step_had_tool_error = False

        self.repeat_stall_detected = False
        if self.allow_repeat_stall_trigger:
            assistants = [m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")]
            if len(assistants) >= 2:
                if (
                    digest(assistants[-1]["tool_calls"]) == digest(assistants[-2]["tool_calls"])
                    and self.prev_state_digest == cur_state_digest
                ):
                    self.repeat_stall_detected = True
        self.prev_state_digest = cur_state_digest

    def _should_check_boundary(self, is_stop: bool, ordinal: int) -> bool:
        if self.is_n0:
            return False
        if is_stop:
            if self.max_stop_checks is not None:
                return self.stop_checks_used < self.max_stop_checks
            return not self.stop_checked_in_turn
        if self.max_q3_checks is not None and self.q3_checks_used >= self.max_q3_checks:
            return False
        if self.enforce_single_q3_per_turn and self.q3_intervened_in_turn:
            return False
        if self.config.disable_step0_q3_trigger and ordinal == 0 and self.step_in_turn == 0 and (not self.last_step_had_tool_error):
            return self.repeat_stall_detected
        if self.step_in_turn == 0 or self.last_step_had_tool_error or self.repeat_stall_detected:
            return True
        return False

    def call_local(self, req: dict[str, Any], *, ephemeral_tag: str | None = None) -> dict[str, Any]:
        require(self.local_calls < self.max_local_calls, "local_call_budget_exceeded")
        self.local_calls += 1
        resp = self.local_generate(req)
        raw_msg = deepcopy(resp["message"])
        executed, changes = guarded_native_message(raw_msg, req.get("tools") or [])
        self.zero_arg_rewritten += sum(1 for c in changes if c["changed"])
        out = deepcopy(resp)
        out["message"] = executed
        self.record(
            "hd_v2_local_generation",
            {
                "ordinal": self.outer_ordinal,
                "ephemeral_tag": ephemeral_tag,
                "zero_guard_changes": changes,
                "first_action": first_action_name(out),
            },
        )
        return out

    def _emit_direct_empty(self, request: dict[str, Any], tool_name: str) -> dict[str, Any] | None:
        resp = emit_direct_empty_response(request, tool_name, self.task_id, self.arm, self.outer_ordinal)
        if resp is not None:
            self.zero_arg_constructed += 1
        return resp

    def _execute_adv(self, request: dict[str, Any], source_hash: str, tool_name: str, *, is_stop_conflict: bool) -> dict[str, Any]:
        adv_req = deepcopy(request)
        tmpl = EPHEMERAL_STOP_ADV_PROMPT if is_stop_conflict else EPHEMERAL_Q3_ADV_PROMPT
        adv_req["messages"].append({"role": "user", "content": tmpl.format(tool_name=tool_name)})
        require(adv_req["messages"][:-1] == request["messages"], "adv_prefix_corrupted")
        resp = self.call_local(adv_req, ephemeral_tag=f"J-ADV:{tool_name}")
        require(digest(request) == source_hash, "source_mutated_during_adv")
        return resp

    def _generate_delegated_branch1(self, request: dict[str, Any], source_hash: str, tool_name: str) -> dict[str, Any]:
        direct = self._emit_direct_empty(request, tool_name)
        if direct is not None:
            return direct
        deleg_req = deepcopy(request)
        deleg_req["messages"].append(
            {"role": "user", "content": DELEGATED_TOOL_PROMPT.format(tool_name=tool_name)}
        )
        require(deleg_req["messages"][:-1] == request["messages"], "b1_deleg_prefix_corrupted")
        resp = self.call_local(deleg_req, ephemeral_tag=f"B1-DELEG:{tool_name}")
        require(digest(request) == source_hash, "source_mutated_during_b1_deleg")
        return resp

    def _diverge(self, ordinal: int, clock_before: int | None, on_n0_prefix: bool) -> None:
        if on_n0_prefix:
            if clock_before is not None and self.clock_truncate_fn is not None:
                self.clock_truncate_fn(clock_before)
            self.diverged = True
            self.bifurcation_ordinal = ordinal

    def _keep_prefix(self, resp_0: dict[str, Any], on_n0_prefix: bool) -> dict[str, Any]:
        if on_n0_prefix:
            self.replayed_prefix_steps += 1
        return resp_0

    def _handle_boundary_decision(
        self,
        *,
        request: dict[str, Any],
        source_hash: str,
        resp_0: dict[str, Any],
        ordinal: int,
        clock_before: int | None,
        on_n0_prefix: bool,
    ) -> dict[str, Any]:
        a_4b = first_action_name(resp_0)
        is_stop = a_4b == "RESPOND"
        if is_stop:
            self.stop_checked_in_turn = True
            self.stop_checks_used += 1
        else:
            self.q3_checks_used += 1

        self.triggers_evaluated += 1
        assert self.jev is not None
        decision = self.jev.decide_state(request, self.task_id, ordinal)
        c_jev = decision["jev_action"]

        if a_4b == c_jev:
            self.quadrant_1_consensus += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        if a_4b != "RESPOND" and c_jev == "RESPOND":
            self.quadrant_2b_asym_passthrough += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        if is_stop:
            self.quadrant_2a_stop_conflicts += 1
        else:
            self.quadrant_3_tool_conflicts += 1
            self.q3_intervened_in_turn = True

        resp_adv = self._execute_adv(request, source_hash, c_jev, is_stop_conflict=is_stop)
        a_adv = first_action_name(resp_adv)

        veto_enabled = self.config.enable_feasibility_monotonic_veto
        f_0 = (
            verify_response_public_feasibility(self.projector, request, resp_0, self.task_id, ordinal)
            if veto_enabled
            else None
        )
        f_adv = (
            verify_response_public_feasibility(self.projector, request, resp_adv, self.task_id, ordinal)
            if veto_enabled
            else None
        )

        # H-A3 (Q3): Monotonic feasibility invariant - never overwrite feasible baseline with infeasible advisory
        if (not is_stop) and veto_enabled and f_0 is not None and f_adv is not None:
            if f_0.feasible and (not f_adv.feasible):
                self.feasibility_vetoes += 1
                self.record(
                    "hd_v21_feasibility_veto",
                    {
                        "ordinal": ordinal,
                        "stage": "q3_adv_rejected",
                        "a_4b": a_4b,
                        "c_jev": c_jev,
                        "a_adv": a_adv,
                        "f0_reasons": list(f_0.reasons),
                        "fadv_reasons": list(f_adv.reasons),
                        "on_n0_prefix": on_n0_prefix,
                    },
                )
                return self._keep_prefix(resp_0, on_n0_prefix)

        adv_consensus = (not is_stop and a_adv == c_jev) or (is_stop and a_adv != "RESPOND")
        if adv_consensus:
            # H-A3 (Q2-A): Only accept J-ADV fast-path if adv itself is publicly feasible; else escalate to delegated branch 1
            if is_stop and veto_enabled and f_adv is not None and (not f_adv.feasible):
                self.feasibility_vetoes += 1
                self.record(
                    "hd_v21_feasibility_veto",
                    {
                        "ordinal": ordinal,
                        "stage": "q2a_adv_infeasible_escalate_b1",
                        "a_adv": a_adv,
                        "c_jev": c_jev,
                        "fadv_reasons": list(f_adv.reasons),
                    },
                )
            else:
                self.post_advisory_consensus += 1
                self.interventions_fired += 1
                self._diverge(ordinal, clock_before, on_n0_prefix)
                return resp_adv

        if not is_stop:
            self.q3_informed_refusals += 1
            self.record(
                "hd_v2_q3_informed_refusal",
                {
                    "ordinal": ordinal,
                    "a_4b": a_4b,
                    "c_jev": c_jev,
                    "a_adv": a_adv,
                    "kept_n0_prefix": bool(on_n0_prefix and a_adv == a_4b),
                },
            )
            if on_n0_prefix and a_adv == a_4b:
                self.q3_refusal_prefix_kept += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            self.interventions_fired += 1
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return resp_adv

        turn_clean = (
            extract_turn_clean_tools(request["messages"], error_fn=self.error_fn)
            if self.dedup_clean_tools_on_stop
            else set()
        )
        tool_in_menu = any(t["function"]["name"] == c_jev for t in request.get("tools", []))
        if c_jev in turn_clean or not tool_in_menu:
            if c_jev in turn_clean:
                self.stop_dedup_skipped += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        resp_1 = self._generate_delegated_branch1(request, source_hash, c_jev)
        d_act = first_action_name(resp_1)
        if d_act == "RESPOND":
            self.deleg_confirmed_stop += 1
            self.record(
                "hd_v2_deleg_confirmed_stop",
                {"ordinal": ordinal, "c_jev": c_jev, "on_n0_prefix": on_n0_prefix},
            )
            return self._keep_prefix(resp_0, on_n0_prefix)

        if self.sandbox_evaluator is None:
            # Pure public-feasibility microtree fallback when no counterfactual simulator is supplied
            if veto_enabled:
                f_1 = verify_response_public_feasibility(self.projector, request, resp_1, self.task_id, ordinal)
                if not f_1.feasible:
                    self.feasibility_vetoes += 1
                    return self._keep_prefix(resp_0, on_n0_prefix)
            self.interventions_fired += 1
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return resp_1

        if veto_enabled:
            f_1 = verify_response_public_feasibility(self.projector, request, resp_1, self.task_id, ordinal)
            if not f_1.feasible:
                self.feasibility_vetoes += 1
                self.microtrees_spawned += 1
                self.microtrees_resolved_d1 += 1
                self.microtree_branch0_wins += 1
                self.record(
                    "hd_v2_microtree_resolved",
                    {
                        "ordinal": ordinal,
                        "arm": self.arm,
                        "on_n0_prefix": on_n0_prefix,
                        "a_4b": a_4b,
                        "c_jev": c_jev,
                        "d_act": d_act,
                        "tree_audit": {
                            "depth_used": 0,
                            "winner": 0,
                            "reason": "v21_public_feasibility_precheck_rejected_b1",
                            "reasons": list(f_1.reasons),
                        },
                    },
                )
                return self._keep_prefix(resp_0, on_n0_prefix)

        winner, tree_audit = self.sandbox_evaluator(
            request=request,
            source_hash=source_hash,
            resp_0=resp_0,
            resp_1=resp_1,
            decision_root=decision,
            ordinal=ordinal,
        )
        self.record(
            "hd_v2_microtree_resolved",
            {
                "ordinal": ordinal,
                "arm": self.arm,
                "on_n0_prefix": on_n0_prefix,
                "a_4b": a_4b,
                "c_jev": c_jev,
                "d_act": d_act,
                "tree_audit": tree_audit,
            },
        )
        if winner == 1:
            self.microtree_branch1_wins += 1
            self.interventions_fired += 1
            if d_act != c_jev:
                self.pending_prereq_target = c_jev
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return resp_1

        self.microtree_branch0_wins += 1
        return self._keep_prefix(resp_0, on_n0_prefix)

    def generate(self, request: dict[str, Any], *, current_state_digest: str) -> dict[str, Any]:
        source_hash = digest(request)
        self._update_signals(request, current_state_digest)
        clock_before = self.clock_before_fn() if self.clock_before_fn is not None else None
        ordinal = self.outer_ordinal

        if self.is_n0:
            resp = self.call_local(deepcopy(request), ephemeral_tag="N0")
            is_stop = len(_calls(resp["message"])) == 0
            rec: dict[str, Any] = {
                "ordinal": ordinal,
                "turn_index": self.turn_index,
                "step_in_turn": self.step_in_turn,
                "request_sha256": source_hash,
                "pre_state_digest": current_state_digest,
                "response": deepcopy(resp),
                "is_stop": is_stop,
            }
            if clock_before is not None:
                rec["clock_cursor_before"] = clock_before
            self.recorded_steps.append(rec)
            self.step_in_turn += 1
            self.outer_ordinal += 1
            require(digest(request) == source_hash, "n0_source_mutated")
            return resp

        if not self.diverged and self.n0_tape is not None:
            n0_steps = self.n0_tape["steps"]
            require(ordinal < len(n0_steps), "prefix_exceeded_n0_steps")
            ref_step = n0_steps[ordinal]
            require(source_hash == ref_step["request_sha256"], f"prefix_request_hash_mismatch_at_{ordinal}")
            require(current_state_digest == ref_step["pre_state_digest"], f"prefix_state_digest_mismatch_at_{ordinal}")
            if clock_before is not None and "clock_cursor_before" in ref_step:
                require(clock_before == ref_step["clock_cursor_before"], f"prefix_clock_cursor_mismatch_at_{ordinal}")
            self.state_hashes_verified += 1

            resp_0 = deepcopy(ref_step["response"])
            is_stop = bool(ref_step["is_stop"])
            if self._should_check_boundary(is_stop, ordinal):
                chosen = self._handle_boundary_decision(
                    request=request,
                    source_hash=source_hash,
                    resp_0=resp_0,
                    ordinal=ordinal,
                    clock_before=clock_before,
                    on_n0_prefix=True,
                )
            else:
                self.replayed_prefix_steps += 1
                chosen = resp_0
            self.step_in_turn += 1
            self.outer_ordinal += 1
            require(digest(request) == source_hash, "prefix_source_mutated")
            return chosen

        if self.pending_prereq_target is not None:
            target = self.pending_prereq_target
            self.pending_prereq_target = None
            prereq_req = deepcopy(request)
            prereq_req["messages"].append(
                {"role": "user", "content": DELEGATED_TOOL_PROMPT.format(tool_name=target)}
            )
            require(prereq_req["messages"][:-1] == request["messages"], "prereq_prefix_corrupted")
            self.record("hd_v2_prereq_followup_injected", {"ordinal": ordinal, "target_tool": target})
            resp_0 = self.call_local(prereq_req, ephemeral_tag=f"PREREQ-NEXT:{target}")
            require(digest(request) == source_hash, "prereq_source_mutated")
        else:
            resp_0 = self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")

        is_stop = len(_calls(resp_0["message"])) == 0
        if self._should_check_boundary(is_stop, ordinal):
            chosen = self._handle_boundary_decision(
                request=request,
                source_hash=source_hash,
                resp_0=resp_0,
                ordinal=ordinal,
                clock_before=clock_before,
                on_n0_prefix=False,
            )
        else:
            chosen = resp_0
        self.step_in_turn += 1
        self.outer_ordinal += 1
        require(digest(request) == source_hash, "live_suffix_source_mutated")
        return chosen

    def summary_stats(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "config_tag": self.config.tag(),
            "outer_requests": self.outer_ordinal,
            "local_calls_attempted": self.local_calls,
            "replayed_prefix_steps": self.replayed_prefix_steps,
            "diverged_from_n0": self.diverged,
            "bifurcation_ordinal": self.bifurcation_ordinal,
            "state_hashes_verified": self.state_hashes_verified,
            "sandbox_isolation_verifications": self.sandbox_isolation_verifications,
            "zero_argument_calls_constructed": self.zero_arg_constructed,
            "zero_argument_calls_rewritten": self.zero_arg_rewritten,
            "triggers_evaluated": self.triggers_evaluated,
            "interventions_fired": self.interventions_fired,
            "quadrant_1_consensus": self.quadrant_1_consensus,
            "quadrant_2b_asym_passthrough": self.quadrant_2b_asym_passthrough,
            "quadrant_2a_stop_conflicts": self.quadrant_2a_stop_conflicts,
            "quadrant_3_tool_conflicts": self.quadrant_3_tool_conflicts,
            "post_advisory_consensus": self.post_advisory_consensus,
            "q3_informed_refusals": self.q3_informed_refusals,
            "q3_refusal_prefix_kept": self.q3_refusal_prefix_kept,
            "feasibility_vetoes": self.feasibility_vetoes,
            "stop_dedup_skipped": self.stop_dedup_skipped,
            "deleg_confirmed_stop": self.deleg_confirmed_stop,
            "microtrees_spawned": self.microtrees_spawned,
            "microtrees_resolved_d1": self.microtrees_resolved_d1,
            "microtrees_expanded_d2": self.microtrees_expanded_d2,
            "microtree_branch1_wins": self.microtree_branch1_wins,
            "microtree_branch0_wins": self.microtree_branch0_wins,
            "jev_effective_calls": self.jev.effective_calls if self.jev else 0,
            "jev_unique_http_calls": self.jev.unique_http_calls if self.jev else 0,
            "jev_cache_hits": self.jev.cache_hits if self.jev else 0,
            "jev_singleton_routes": self.jev.singleton_routes if self.jev else 0,
            "jev_failed_or_unknown_http_calls": int(getattr(self.jev, "failed_or_unknown_http_calls", 0)) if self.jev else 0,
            "jev_skipped_over_30k": self.jev.skipped_over_30k if self.jev else 0,
            "jev_effective_cost_usd": str(self.jev.effective_cost_usd) if self.jev else "0",
            "jev_unique_cost_usd": str(self.jev.unique_cost_usd) if self.jev else "0",
        }
