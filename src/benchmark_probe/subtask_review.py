"""Opt-in, source-bound subtask reviews and planner execution records.

No model, environment, credential or ledger is read here. Old RF validation is
unchanged. New review/record views retain the complete public source and fail
before transport if their full derived view exceeds the common estimated cap.
"""
from copy import deepcopy
import re

from benchmark_probe.on_demand import PUBLIC_POLICY, digest, public_state, require
from benchmark_probe.stepwise_bridge import stepwise_jev_payload
from benchmark_probe.jev_context import (
    ESTIMATE_MARGIN, ESTIMATE_OVERHEAD, FIT_TARGET, JevContextError,
    _complete_transactions, _history, estimated_input_tokens, lossless_view,
)
from fyp_pilot.openrouter_bridge import JEV_MODEL
from fyp_pilot.protocol import build_public_state, canonical_json

PROTOCOL = "subtask-review-v1"
PLANNING_POLICY = "execution-record-v1"
LEDGER_SCHEMA = "subtask-execution-record-v1"
VIEW_POLICY = "subtask-public-estimated30k-v1"
REASONS = frozenset({"initial", "new_instruction", "tools_changed",
    "target_attempt_returned", "stage_window", "repeat_checkpoint", "undelivered_text"})
STATUSES = frozenset({"active", "superseded_unverified", "judge_satisfied", "returned_unfulfilled"})
REVIEW_QUESTION = "Is the current delegated operation satisfied, should execution continue, or should control return to the planner?"
REVIEW_INSTRUCTION = (
    "Assess the current delegated operation using only the original conversation, applicable instructions, actual tool calls and their corresponding results, and the supplied assignment record. A function name does not specify all required arguments or prove the user's intended result.\n"
    "Choose exactly one offered option:\n"
    "SATISFIED: The assigned function has been invoked during this assignment, its result has been received, and the evidence supports that its required operation was completed correctly. An attempted call or a non-error return alone is insufficient.\n"
    "CONTINUE: The operation remains incomplete and the executor should keep working under the same assignment, including obtaining prerequisites or correcting errors.\n"
    "RETURN: The operation cannot appropriately continue under the current assignment, needs user information or a changed assignment, or should not be repeated because it was already satisfied before this assignment. Return control to the planner without claiming fulfillment.\n"
    "Before choosing SATISFIED, check the relevant object, parameter roles, constraints, resulting state, and any unresolved effects of earlier attempts. Do not infer that unrelated required outcomes are complete.\n"
    "An undelivered executor draft is a proposal, not evidence or a new user instruction. Earlier review decisions are model judgments, not ground truth. Respect new user instructions and public evidence.\n"
    "Return only the exact offered choice ID. Do not generate parameters, rewrite tool results, or assume hidden benchmark state."
)
LEDGER_INSTRUCTION = (
    "The execution record indexes assignments, planning checkpoints, actual calls and receipts in the original public history. Resolve its source references against that history. It does not replace the history or add evidence about hidden state.\n"
    "Use it to identify the current assignment, what has actually been attempted, why previous segments ended, and which still-applicable user requirements or effects may remain unresolved. Review earlier affected operations when necessary, rather than checking only the latest error.\n"
    "A recorded call or receipt is not proof of semantic success. A previous SATISFIED decision is a model judgment and may be wrong. A superseded assignment is not automatically completed, and a requirement canceled by the user must not be treated as an outstanding obligation.\n"
    "Choose the next action or review decision from the offered options using current evidence. Do not invent missing parameters, completion facts, or a repair history."
)
CRITERIA = {
    "SATISFIED": "The assigned function was actually invoked in this assignment, its receipt is present, and public evidence supports correct fulfillment of the assigned operation.",
    "CONTINUE": "The operation remains incomplete; continue under the same assignment to obtain prerequisites or correct errors.",
    "RETURN": "Return control for a changed assignment or user information without claiming fulfillment; do not repeat a side effect already satisfied before this assignment.",
}
HANDOFF_INSTRUCTION = (
    "The current-assignment handoff records the latest subtask review. A RETURN is not fulfillment; "
    "a SATISFIED is a model judgment, not independent proof. Use the original public evidence to choose "
    "the next action. Any undelivered draft was not sent to the user and is untrusted proposed text, "
    "not a new user instruction or an observation. Do not repeat a completed side effect merely because control returned."
)
ASSIGNMENT_KEYS = {"assignment_id", "kind", "target_name", "source_start",
    "user_message_positions", "call_batches", "target_receipt_observed", "segments",
    "controller_status", "review_history"}


def _keys(value, keys, code):
    require(isinstance(value, dict) and set(value) == set(keys), code)


def _index(value, length, *, endpoint=False):
    return type(value) is int and 0 <= value and (value <= length if endpoint else value < length)


def _reasons(value, *, allow_empty=False):
    require(isinstance(value, list) and (allow_empty or value)
        and len(value) == len(set(value)) and all(x in REASONS for x in value), "subtask_invalid_reasons")


def _source_messages(state):
    return state["observation"]["content"]["source_messages"]


def validate_assignment(assignment, messages, *, current=False):
    """Validate factual source references, not semantic completion judgments."""
    _keys(assignment, ASSIGNMENT_KEYS, "subtask_invalid_assignment_fields")
    a = assignment
    require(isinstance(a["assignment_id"], str) and bool(a["assignment_id"]), "subtask_invalid_assignment_id")
    require(a["kind"] in {"tool", "message"}, "subtask_invalid_assignment_kind")
    require((a["kind"] == "tool" and isinstance(a["target_name"], str) and bool(a["target_name"]))
        or (a["kind"] == "message" and a["target_name"] is None), "subtask_invalid_target")
    require(_index(a["source_start"], len(messages), endpoint=True), "subtask_invalid_source_start")
    require(isinstance(a["user_message_positions"], list), "subtask_invalid_user_positions")
    require(a["user_message_positions"] == [i for i, m in enumerate(messages[:a["source_start"]])
        if m.get("role") == "user"], "subtask_user_positions_not_source")
    require(isinstance(a["call_batches"], list), "subtask_invalid_call_batches")
    batch_positions, target_seen = [], False
    for batch in a["call_batches"]:
        _keys(batch, {"assistant_position", "calls"}, "subtask_invalid_batch_fields")
        pos = batch["assistant_position"]
        require(_index(pos, len(messages)) and pos >= a["source_start"], "subtask_invalid_batch_position")
        source = messages[pos]
        require(source.get("role") == "assistant" and bool(source.get("tool_calls")), "subtask_batch_not_actual_call")
        calls = batch["calls"]
        require(isinstance(calls, list) and len(calls) == len(source["tool_calls"]), "subtask_batch_call_count")
        result_positions = []
        for ref, call in zip(calls, source["tool_calls"]):
            _keys(ref, {"call_id", "tool_name", "result_position"}, "subtask_invalid_call_reference")
            result = ref["result_position"]
            require(_index(result, len(messages)) and result > pos, "subtask_invalid_result_position")
            require(ref["call_id"] == call["id"] and ref["tool_name"] == call["function"]["name"],
                "subtask_call_reference_changed")
            receipt = messages[result]
            require(receipt.get("role") == "tool" and receipt.get("tool_call_id") == ref["call_id"],
                "subtask_receipt_reference_changed")
            require(all(m.get("role") == "tool" for m in messages[pos+1:result+1]), "subtask_noncontiguous_receipt")
            require(sum(m.get("tool_call_id") == ref["call_id"] for m in messages if m.get("role") == "tool") == 1,
                "subtask_ambiguous_receipt")
            result_positions.append(result)
            target_seen |= a["kind"] == "tool" and ref["tool_name"] == a["target_name"]
        require(len(set(result_positions)) == len(result_positions), "subtask_duplicate_result_reference")
        batch_positions.append(pos)
    require(batch_positions == sorted(set(batch_positions)), "subtask_duplicate_or_unordered_batches")
    require(type(a["target_receipt_observed"]) is bool and a["target_receipt_observed"] == target_seen,
        "subtask_target_receipt_flag_not_source")
    require(isinstance(a["segments"], list) and bool(a["segments"]), "subtask_invalid_segments")
    segment_ids, starts = [], []
    for segment in a["segments"]:
        _keys(segment, {"segment_id", "source_start", "response_limit", "responses_used", "closed_reasons"},
            "subtask_invalid_segment_fields")
        require(type(segment["segment_id"]) is int and segment["segment_id"] >= 0, "subtask_invalid_segment_id")
        require(_index(segment["source_start"], len(messages), endpoint=True)
            and segment["source_start"] >= a["source_start"], "subtask_invalid_segment_start")
        require(type(segment["response_limit"]) is int and 1 <= segment["response_limit"] <= 4,
            "subtask_invalid_response_limit")
        require(type(segment["responses_used"]) is int and 0 <= segment["responses_used"] <= segment["response_limit"],
            "subtask_invalid_responses_used")
        _reasons(segment["closed_reasons"], allow_empty=True)
        segment_ids.append(segment["segment_id"]); starts.append(segment["source_start"])
    require(segment_ids == sorted(set(segment_ids)) and starts == sorted(starts), "subtask_unordered_segments")
    require(starts[0] == a["source_start"], "subtask_first_segment_start")
    require(a["controller_status"] in STATUSES, "subtask_invalid_controller_status")
    require(not current or (a["kind"] == "tool" and a["controller_status"] == "active"), "subtask_review_requires_active_tool")
    require(isinstance(a["review_history"], list), "subtask_invalid_review_history")
    for review in a["review_history"]:
        _keys(review, {"choice_id", "reasons", "source_length", "undelivered_draft_sha256"}, "subtask_invalid_review_record")
        require(review["choice_id"] in CRITERIA, "subtask_invalid_prior_review_choice")
        _reasons(review["reasons"])
        require(_index(review["source_length"], len(messages), endpoint=True)
            and review["source_length"] >= a["source_start"], "subtask_invalid_review_length")
        value = review["undelivered_draft_sha256"]
        require(value is None or (isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)), "subtask_invalid_draft_hash")
    if a["controller_status"] in {"judge_satisfied", "returned_unfulfilled"}:
        expected = "SATISFIED" if a["controller_status"] == "judge_satisfied" else "RETURN"
        require(a["review_history"] and a["review_history"][-1]["choice_id"] == expected,
            "subtask_status_without_review")
        require(expected != "SATISFIED" or target_seen, "subtask_satisfied_without_target_receipt")
    if current:
        actual = [g[0] for g in _complete_transactions(messages) if g[0] >= a["source_start"]]
        require(actual == batch_positions, "subtask_current_record_omits_actual_batch")
    return deepcopy(a)


def validate_execution_ledger(ledger, messages):
    _keys(ledger, {"schema", "assignments"}, "subtask_invalid_ledger_fields")
    require(ledger["schema"] == LEDGER_SCHEMA and isinstance(ledger["assignments"], list), "subtask_invalid_ledger_schema")
    ids, starts = [], []
    for assignment in ledger["assignments"]:
        validate_assignment(assignment, messages)
        ids.append(assignment["assignment_id"]); starts.append(assignment["source_start"])
    require(len(ids) == len(set(ids)) and starts == sorted(starts), "subtask_ledger_assignment_order")
    for previous, following in zip(ledger["assignments"], ledger["assignments"][1:]):
        require(all(b["assistant_position"] < following["source_start"] for b in previous["call_batches"]),
            "subtask_ledger_cross_assignment_calls")
    actual_positions = [group[0] for group in _complete_transactions(messages)]
    for index, assignment in enumerate(ledger["assignments"]):
        end = starts[index + 1] if index + 1 < len(starts) else len(messages)
        expected = [position for position in actual_positions
                    if assignment["source_start"] <= position < end]
        require([batch["assistant_position"] for batch in assignment["call_batches"]] == expected,
            "subtask_ledger_omits_actual_batch")
    return deepcopy(ledger)


def _validate_draft(draft):
    if draft is None:
        return
    require(isinstance(draft, dict) and set(draft) <= {"role", "content", "tool_calls"}
        and draft.get("role") == "assistant" and isinstance(draft.get("content"), (str, type(None)))
        and draft.get("tool_calls") in (None, []), "subtask_invalid_undelivered_draft")


def review_candidates(assignment):
    ids = ["SATISFIED", "CONTINUE", "RETURN"] if assignment["target_receipt_observed"] else ["CONTINUE", "RETURN"]
    return [{"id": name, "intent": CRITERIA[name]} for name in ids]


def validate_review_payload(payload):
    _keys(payload, {"protocol", "variant", "state", "question", "assignment", "reasons",
        "undelivered_draft", "execution_ledger", "candidates", "reserved_choices"}, "subtask_invalid_review_payload_fields")
    require(payload["protocol"] == PROTOCOL and payload["variant"] == "subtask-review"
        and payload["question"] == REVIEW_QUESTION and payload["reserved_choices"] == [], "subtask_invalid_review_identity")
    _keys(payload["state"], {"state_id", "policy", "tools", "observation", "history"}, "subtask_invalid_public_state")
    require(payload["state"]["policy"] == PUBLIC_POLICY, "subtask_public_policy_changed")
    _keys(payload["state"]["observation"], {"id", "content"}, "subtask_invalid_observation")
    require(payload["state"]["observation"]["id"] == "observation", "subtask_observation_id_changed")
    _keys(payload["state"]["observation"]["content"], {"source_messages", "tool_schema_annotations"},
        "subtask_invalid_observation_content")
    state = build_public_state(**payload["state"])
    require(state.as_dict() == payload["state"], "subtask_public_state_normalized")
    messages = _source_messages(payload["state"])
    require(payload["state"]["history"] == _history(messages), "subtask_source_history_not_redundant")
    assignment = validate_assignment(payload["assignment"], messages, current=True)
    require(assignment["target_name"] in state.tools_by_name, "subtask_review_target_unavailable")
    _reasons(payload["reasons"])
    _validate_draft(payload["undelivered_draft"])
    require(("undelivered_text" in payload["reasons"]) == (payload["undelivered_draft"] is not None), "subtask_draft_reason_mismatch")
    require(payload["candidates"] == review_candidates(assignment), "subtask_review_candidates_changed")
    if payload["execution_ledger"] is not None:
        ledger = validate_execution_ledger(payload["execution_ledger"], messages)
        require(ledger["assignments"] and ledger["assignments"][-1] == assignment, "subtask_review_current_ledger_mismatch")
    return deepcopy(payload)


def build_review_request(source_request, *, case_id, ordinal, assignment, reasons,
                         undelivered_draft=None, execution_ledger=None, seed=0, max_output_tokens=4096):
    state = public_state(source_request, case_id, ordinal, source_format_policy="preserve-v1")
    payload = validate_review_payload({"protocol": PROTOCOL, "variant": "subtask-review",
        "state": state.as_dict(), "question": REVIEW_QUESTION, "assignment": deepcopy(assignment),
        "reasons": deepcopy(reasons), "undelivered_draft": deepcopy(undelivered_draft),
        "execution_ledger": deepcopy(execution_ledger), "candidates": review_candidates(assignment), "reserved_choices": []})
    return {"messages": [{"role": "system", "content": REVIEW_INSTRUCTION},
        {"role": "user", "content": canonical_json(payload)}], "tools": [], "seed": seed,
        "max_output_tokens": max_output_tokens, "decision_payload": payload,
        "payload_hash": digest(payload), "subtask_review_policy": PROTOCOL}


def augment_planner_request(request, execution_ledger):
    stepwise_jev_payload(request)
    require(not any(k in request for k in ("subtask_review_policy", "subtask_planning_policy", "execution_ledger", "execution_ledger_hash")),
        "subtask_planning_record_already_present")
    ledger = validate_execution_ledger(execution_ledger, _source_messages(request["decision_payload"]["state"]))
    result = deepcopy(request)
    result.update(subtask_planning_policy=PLANNING_POLICY, execution_ledger=ledger, execution_ledger_hash=digest(ledger))
    return result


def _validate_handoff(handoff, messages):
    _keys(handoff, {"assignment", "reasons", "review_choice", "undelivered_draft"}, "subtask_invalid_handoff_fields")
    assignment = validate_assignment(handoff["assignment"], messages)
    _reasons(handoff["reasons"])
    _validate_draft(handoff["undelivered_draft"])
    choice = handoff["review_choice"]
    require(choice in {"SATISFIED", "RETURN"}, "subtask_invalid_handoff_choice")
    require(assignment["controller_status"] == ("judge_satisfied" if choice == "SATISFIED" else "returned_unfulfilled"),
        "subtask_handoff_status_mismatch")
    expected = {"choice_id": choice, "reasons": handoff["reasons"], "source_length": len(messages),
        "undelivered_draft_sha256": None if handoff["undelivered_draft"] is None else digest(handoff["undelivered_draft"])}
    require(assignment["review_history"] and assignment["review_history"][-1] == expected, "subtask_handoff_not_latest_review")
    return deepcopy(handoff)


def augment_review_handoff_request(request, *, assignment, reasons, review_choice, undelivered_draft=None):
    stepwise_jev_payload(request)
    require("subtask_review_policy" not in request and "subtask_review_handoff" not in request
        and "subtask_review_handoff_hash" not in request, "subtask_handoff_already_present")
    handoff = _validate_handoff({"assignment": deepcopy(assignment), "reasons": deepcopy(reasons),
        "review_choice": review_choice, "undelivered_draft": deepcopy(undelivered_draft)},
        _source_messages(request["decision_payload"]["state"]))
    result = deepcopy(request)
    result.update(subtask_review_handoff=handoff, subtask_review_handoff_hash=digest(handoff))
    return result


def is_subtask_request(request):
    return (any(k in request for k in ("subtask_review_policy", "subtask_planning_policy", "execution_ledger", "execution_ledger_hash",
                                      "subtask_review_handoff", "subtask_review_handoff_hash"))
        or request.get("decision_payload", {}).get("protocol") == PROTOCOL)


def _validated_review_request(request):
    require(request.get("subtask_review_policy") == PROTOCOL and "subtask_planning_policy" not in request
        and "execution_ledger" not in request and "execution_ledger_hash" not in request
        and "subtask_review_handoff" not in request and "subtask_review_handoff_hash" not in request, "subtask_invalid_review_opt_in")
    payload = validate_review_payload(request["decision_payload"])
    require(request.get("payload_hash") == digest(payload), "subtask_review_payload_hash")
    require(request.get("messages") == [{"role": "system", "content": REVIEW_INSTRUCTION},
        {"role": "user", "content": canonical_json(payload)}], "subtask_review_messages_changed")
    require(request.get("tools") == [], "subtask_review_tools_present")
    require(type(request.get("seed")) is int and 0 <= request["seed"] < 2**63, "subtask_invalid_seed")
    require(type(request.get("max_output_tokens")) is int and request["max_output_tokens"] > 0, "subtask_invalid_output_cap")
    return payload


def subtask_extra_material(request):
    """Additional derived material for the actor-template capacity preflight."""
    if "subtask_review_policy" in request or request.get("decision_payload", {}).get("protocol") == PROTOCOL:
        payload = _validated_review_request(request)
        result = {"review_instruction": REVIEW_INSTRUCTION, "question": REVIEW_QUESTION,
            **{k: deepcopy(payload[k]) for k in ("assignment", "reasons", "undelivered_draft", "candidates")}}
        ledger = payload["execution_ledger"]
    else:
        stepwise_jev_payload(request)
        messages = _source_messages(request["decision_payload"]["state"])
        ledger = None
        result = {}
        if any(k in request for k in ("subtask_planning_policy", "execution_ledger", "execution_ledger_hash")):
            require(request.get("subtask_planning_policy") == PLANNING_POLICY, "subtask_invalid_planning_opt_in")
            ledger = validate_execution_ledger(request["execution_ledger"], messages)
            require(request.get("execution_ledger_hash") == digest(ledger), "subtask_ledger_hash_changed")
        if any(k in request for k in ("subtask_review_handoff", "subtask_review_handoff_hash")):
            handoff = _validate_handoff(request["subtask_review_handoff"], messages)
            require(request.get("subtask_review_handoff_hash") == digest(handoff), "subtask_handoff_hash_changed")
            result.update(review_handoff_instruction=HANDOFF_INSTRUCTION, subtask_review_handoff=handoff)
        require(ledger is not None or "subtask_review_handoff" in result, "subtask_missing_planner_control")
    if ledger is not None:
        result.update(execution_record_instruction=LEDGER_INSTRUCTION, execution_ledger=deepcopy(ledger))
    return result


def prepare_subtask_view(request):
    """New requests only. No added elision, excerpting, source or argument edits."""
    extra = subtask_extra_material(request)
    is_review = "subtask_review_policy" in request
    if is_review:
        payload = _validated_review_request(request)
        criteria = {c["id"]: canonical_json(c) for c in payload["candidates"]}
        original = {"model": JEV_MODEL, "state": payload,
            "questions": {"decision": {"type": "choice", "instructions": REVIEW_INSTRUCTION, "criteria": criteria}}}
        view = deepcopy(original)
        del view["state"]["state"]["history"]
        del view["state"]["candidates"]
        messages = _source_messages(payload["state"])
        view["state"]["view_manifest"] = {"policy": VIEW_POLICY,
            "source_body_sha256": digest(original), "source_messages_sha256": digest(messages),
            "candidate_order": list(criteria), "source_message_indices": list(range(len(messages))),
            "omitted_transactions": [], "view_is_lossy": False}
    else:
        view = lossless_view(request)
        view["state"]["view_manifest"]["policy"] = VIEW_POLICY
        if "execution_ledger" in extra:
            view["state"]["execution_ledger"] = deepcopy(extra["execution_ledger"])
        if "subtask_review_handoff" in extra:
            view["state"]["subtask_review_handoff"] = deepcopy(extra["subtask_review_handoff"])
            view["state"]["view_manifest"]["review_handoff_sha256"] = digest(extra["subtask_review_handoff"])
            view["questions"]["decision"]["instructions"] += "\n\n" + HANDOFF_INSTRUCTION
    if "execution_ledger" in extra:
        view["questions"]["decision"]["instructions"] += "\n\n" + LEDGER_INSTRUCTION
        view["state"]["view_manifest"]["execution_ledger_sha256"] = digest(extra["execution_ledger"])
    initial = estimated_input_tokens(view)
    receipt = {"policy": VIEW_POLICY, "protocol": request["decision_payload"]["protocol"],
        "estimated_limit": FIT_TARGET, "estimate_margin": ESTIMATE_MARGIN, "estimate_overhead": ESTIMATE_OVERHEAD,
        "initial_estimated_tokens": initial, "estimated_input_tokens": initial,
        "exact_input_tokens": None, "strict_tokenizer_guarantee": False,
        "view_is_lossy": False, "omitted_transactions": [], "abridged_results": [],
        "source_overwritten": False, "source_body_sha256": view["state"]["view_manifest"]["source_body_sha256"],
        "view_body_sha256": digest(view), "admitted": initial <= FIT_TARGET}
    if not receipt["admitted"]:
        raise JevContextError("subtask_public_material_exceeds_estimated30k", receipt)
    policy = request.get("recent_result_policy", "history")
    from benchmark_probe.recent_result_view import POLICIES, _latest_group, _relocate
    require(policy in POLICIES, "recent_invalid_policy")
    if policy == "history":
        return view, receipt
    group, reason = _latest_group(request, view)
    relocation = {"policy": policy, "applied": False, "baseline_body_sha256": digest(view),
        "source_overwritten": False, "executor_edited": False, "additional_elision": False}
    if group is not None:
        state_view, question_view = _relocate(view, group, "state"), _relocate(view, group, "question")
        estimates = {"state": estimated_input_tokens(state_view), "question": estimated_input_tokens(question_view)}
        relocation.update(paired_estimated_tokens=estimates, moved_source_indices=list(group))
        if max(estimates.values()) <= FIT_TARGET:
            view = state_view if policy == "state" else question_view
            relocation.update(applied=True, reason=None,
                block_sha256=view["state"]["view_manifest"]["recent_result_relocation"]["block_sha256"])
            receipt.update(estimated_input_tokens=estimates[policy], view_body_sha256=digest(view))
        else:
            relocation["reason"] = "paired_placement_exceeds_estimated_budget"
    else:
        relocation["reason"] = reason
    receipt["recent_result"] = relocation
    return view, receipt
