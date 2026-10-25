"""Action/provenance/official-feedback checks for native and context variants.

This checks trace consistency, not semantic correctness or task success. No
benchmark reference is opened. An official score remains a separate field.
"""
from __future__ import annotations

from copy import deepcopy
import json
import re

from benchmark_probe.on_demand import digest
from benchmark_probe.stepwise import _json, is_bfcl_empty_parameters
from fyp_pilot.protocol import canonical_json


ZERO_SOURCES = {"native_explicit_empty", "program_zero_args",
                "program_zero_args_after_lookup_choice"}
HARD_SOURCES = {"parameter_program_binding", "program_bound_parameters"}
HARD_CONDITIONS = {"P1", "P2", "P3", "P1-SELF", "P2-SELF", "P3-SELF"}
ZERO_CONDITIONS = {"N0Z", "RSZ", "RJZ", "PLANZ", "L1", "L2", "L3", "L4",
                   "PC", "P1", "P2", "P2S", "P3", "P1-SELF", "P2-SELF", "P3-SELF"}
MODEL_SOURCES = {"model_fill", "native_pass_through", "small_llm_completion",
                 "model_fill_with_labels"}


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _actions(message, *, native=False):
    if not isinstance(message, dict):
        raise ValueError("message_not_object")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("tool_calls_not_list")
    if calls:
        ids, actions = [], []
        for call in calls:
            if not (isinstance(call, dict) and call.get("type") == "function"
                    and isinstance(call.get("id"), str) and call["id"].strip()
                    and isinstance(call.get("function"), dict)):
                raise ValueError("invalid_tool_call")
            ids.append(call["id"])
            function = call["function"]
            if native:
                try:
                    arguments = json.loads(function.get("arguments"),
                        parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
                except (TypeError, ValueError):
                    arguments = function.get("arguments")
            else:
                arguments = _json(function.get("arguments"), "evidence_invalid_json")
            if not native and not isinstance(arguments, dict):
                raise ValueError("arguments_not_object")
            if not native and function.get("name") == "read_context":
                raise ValueError("internal_read_forwarded_to_official")
            actions.append({"kind": "tool", "tool_name": function.get("name"), "arguments": arguments})
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate_tool_call_id")
        return actions, ids
    if not native and (not isinstance(message.get("content"), str) or not message["content"].strip()):
        raise ValueError("empty_user_response")
    return [{"kind": "message", "content": message["content"]}], []


class ContextEvidence:
    def __init__(self, condition_id=None, **_):
        self.condition_id, self.outer = condition_id, -1
        self.requests, self.validated, self.responses = {}, {}, {}
        self.feedback, self.model_messages, self.model_calls = {}, {}, []
        self.issues = []

    def observe(self, kind, payload):
        payload = deepcopy(payload)
        if kind == "bfcl_agent_request":
            self.outer = payload["outer_request_index"]
            if self.outer in self.requests:
                self.issues.append("duplicate_outer_request")
            self.requests[self.outer] = payload["request"]
        elif kind == "processor_execution_validated":
            if self.outer in self.validated:
                self.issues.append("multiple_validated_actions_at_one_boundary")
            self.validated[self.outer] = payload
        elif kind == "bfcl_agent_response":
            ordinal = payload["outer_request_index"]
            if ordinal in self.responses:
                self.issues.append("duplicate_outer_response")
            self.responses[ordinal] = payload["response"]
        elif kind == "processor_call_response":
            response = payload.get("response", {})
            self.model_calls.append({"outer": self.outer, **payload})
            if payload.get("external") is False and isinstance(response.get("message"), dict):
                message = response["message"]
                self.model_messages[(self.outer, digest(message))] = message
        elif kind == "native_model_response":
            message = payload.get("response", payload).get("message")
            if isinstance(message, dict):
                self.model_messages[(self.outer, digest(message))] = message
        elif kind == "bfcl_tool_feedback":
            message = payload.get("message", {})
            outer = payload.get("outer_request_index")
            for ordinal, event in self.validated.items():
                if outer != ordinal + 1:
                    continue
                for call in event.get("message", {}).get("tool_calls") or []:
                    if call.get("id") == message.get("tool_call_id"):
                        self.feedback[(ordinal, call["id"])] = {"outer_request_index": ordinal,
                            "tool_call_id": call["id"], "source": "next_query_matching_call_id",
                            "feedback_sha256": digest(message)}

    def official_metadata(self, metadata):
        """Pinned BFCL logs omit call IDs: bind exact input and ordered actions."""
        ordinal = 0
        for turn in metadata.get("inference_log", []):
            if not isinstance(turn, dict):
                continue
            for name, rows in turn.items():
                if not name.startswith("step_") or not isinstance(rows, list):
                    continue
                inputs = [r.get("content") for r in rows if isinstance(r, dict)
                          and r.get("role") == "inference_input"]
                if not inputs:
                    continue
                event = self.validated.get(ordinal, {})
                calls = event.get("message", {}).get("tool_calls") or []
                expected = [{call.get("function", {}).get("name"):
                             call.get("function", {}).get("arguments")} for call in calls]
                assistants = [r.get("content") for r in rows if isinstance(r, dict)
                              and r.get("role") == "assistant"]
                tools = [r for r in rows if isinstance(r, dict) and r.get("role") == "tool"]
                if (calls and inputs == [self.requests.get(ordinal)] and assistants == [expected]
                        and len(tools) == len(calls)):
                    for call, tool in zip(calls, tools):
                        key = (ordinal, call.get("id"))
                        self.feedback.setdefault(key, {"outer_request_index": ordinal,
                            "tool_call_id": call.get("id"),
                            "source": "official_step_exact_input_and_ordered_actions",
                            "feedback_sha256": digest(tool)})
                ordinal += 1

    def _zero(self, ordinal, event, actions, provenance, original):
        issues = []
        if self.condition_id not in ZERO_CONDITIONS:
            issues.append("zero_policy_not_allowed_for_condition")
        if provenance.get("zero_argument_policy") != "bfcl-empty-v1":
            issues.append("zero_policy_missing")
        tools = {t.get("function", {}).get("name"): t.get("function", {}).get("parameters")
                 for t in self.requests.get(ordinal, {}).get("tools", [])}
        zero_hashes = provenance.get("zero_argument_schema_hashes", {})
        zero_names = set(zero_hashes)
        if "parameter_schema_sha256" in provenance and len(actions) == 1:
            zero_names.add(actions[0].get("tool_name"))
            zero_hashes = {**zero_hashes, actions[0].get("tool_name"): provenance["parameter_schema_sha256"]}
        if not zero_names:
            issues.append("zero_schema_binding_missing")
        for action in actions:
            name = action.get("tool_name")
            if name in zero_names and not (action.get("kind") == "tool"
                    and is_bfcl_empty_parameters(tools.get(name)) and action.get("arguments") == {}
                    and zero_hashes[name] == digest(tools[name])):
                issues.append("zero_signature_or_arguments_mismatch")
        if not zero_names <= {a.get("tool_name") for a in actions}:
            issues.append("zero_schema_names_not_executed")
        if provenance.get("wrapper_generated_by_program") is not True:
            issues.append("zero_wrapper_provenance_missing")
        if provenance.get("fill_model_called") is not False:
            if not isinstance(original, dict):
                issues.append("zero_original_model_message_missing")
            else:
                expected = deepcopy(original)
                for call in expected.get("tool_calls") or []:
                    if call.get("function", {}).get("name") in zero_names:
                        call["function"]["arguments"] = "{}"
                if expected != event.get("message"):
                    issues.append("zero_rewrote_nonempty_signature_or_other_message_fields")
        elif provenance.get("arguments_rewritten") is not False:
            issues.append("zero_bypass_cannot_claim_model_arguments_rewritten")
        return issues

    def _hard(self, event, actions, provenance, original):
        issues = []
        if self.condition_id not in HARD_CONDITIONS:
            issues.append("hard_binding_not_allowed_for_condition")
        if not (_hash(provenance.get("snapshot_sha256")) and _hash(provenance.get("pool_sha256"))):
            issues.append("hard_binding_source_hash_missing")
        if not isinstance(original, dict) or len(actions) != 1 or actions[0].get("kind") != "tool":
            return issues + ["hard_binding_original_model_message_missing"]
        try:
            before, _ = _actions(original)
        except Exception:
            return issues + ["hard_binding_original_model_action_invalid"]
        if len(before) != 1 or before[0].get("tool_name") != actions[0].get("tool_name"):
            return issues + ["hard_binding_changed_tool"]
        original_arguments = before[0]["arguments"]
        committed = actions[0]["arguments"]
        if provenance.get("original_model_arguments") != original_arguments:
            issues.append("hard_binding_original_arguments_mismatch")
        fields = provenance.get("managed_fields")
        changes = provenance.get("field_changes", provenance.get("changes"))
        if not (isinstance(fields, list) and len(fields) == len(set(fields))
                and isinstance(changes, list) and {c.get("parameter") for c in changes
                    if isinstance(c, dict)} == set(fields) and len(changes) == len(fields)):
            return issues + ["hard_binding_change_records_missing"]
        for change in changes:
            name = change["parameter"]
            changed = (name in original_arguments) != (name in committed) or original_arguments.get(name) != committed.get(name)
            if not (change.get("before_present") == (name in original_arguments)
                    and change.get("after_present") == (name in committed)
                    and change.get("before") == original_arguments.get(name)
                    and change.get("after") == committed.get(name) and change.get("changed") == changed):
                issues.append("hard_binding_change_record_mismatch")
        for name in (set(original_arguments) | set(committed)) - set(fields):
            if ((name in original_arguments) != (name in committed)
                    or original_arguments.get(name) != committed.get(name)):
                issues.append("hard_binding_unmanaged_field_changed")
        expected = deepcopy(original)
        expected["tool_calls"][0]["function"]["arguments"] = canonical_json(committed)
        original_id = original["tool_calls"][0]["id"]
        actual_id = event["message"]["tool_calls"][0]["id"]
        if actual_id != original_id:
            if (provenance.get("original_tool_call_id") != original_id or
                    provenance.get("id_remapping") != {original_id: actual_id}):
                issues.append("hard_binding_call_id_remapping_unverified")
            expected["tool_calls"][0]["id"] = actual_id
        if expected != event.get("message"):
            issues.append("hard_binding_changed_other_message_fields")
        return issues

    def finalize(self, *, scored=None, outer_requests=None, stats=None):
        if outer_requests is None:
            outer_requests = len(self.requests)
        expected = set(range(outer_requests))
        issues = list(self.issues)
        if not expected or not (set(self.requests) == set(self.responses) == set(self.validated) == expected):
            issues.append("incomplete_boundary_action_evidence")
        tool_keys, zero_count = set(), 0
        for ordinal, event in self.validated.items():
            local = []
            message = event.get("message")
            if (message != self.responses.get(ordinal, {}).get("message")
                    or event.get("message_sha256") != digest(message)):
                local.append("validated_returned_message_mismatch")
            try:
                actions, ids = _actions(message, native=self.condition_id in {"N0", "N0Z"})
            except Exception as exc:
                issues.append(f"invalid_business_message:{ordinal}:{getattr(exc, 'code', str(exc))}")
                continue
            declared = event.get("actions") if "actions" in event else [event.get("action")]
            if actions != declared:
                local.append("validated_action_message_mismatch")
            if event.get("tool_call_ids") != ids:
                local.append("validated_tool_call_ids_mismatch")
            if self.condition_id not in {"N0", "N0Z"} and len(actions) != 1:
                local.append("non_native_multiple_business_actions")
            tool_keys.update((ordinal, cid) for cid in ids)
            provenance = event.get("provenance", {})
            source = provenance.get("source")
            rewritten = provenance.get("arguments_rewritten")
            if type(rewritten) is not bool or not isinstance(source, str):
                local.append("execution_provenance_missing")
            original_hash = provenance.get("original_model_message_sha256")
            original = self.model_messages.get((ordinal, original_hash))
            if source in ZERO_SOURCES:
                names = set(provenance.get("zero_argument_schema_hashes", {}))
                if "parameter_schema_sha256" in provenance and len(actions) == 1:
                    names.add(actions[0].get("tool_name"))
                zero_count += sum(1 for action in actions if action.get("kind") == "tool"
                                  and action.get("tool_name") in names)
                local += self._zero(ordinal, event, actions, provenance, original)
            elif source in HARD_SOURCES:
                if rewritten is not True:
                    local.append("hard_binding_rewrite_declaration_missing")
                local += self._hard(event, actions, provenance, original)
            elif rewritten is True:
                local.append("undeclared_argument_rewrite")
            elif source not in MODEL_SOURCES:
                local.append("unknown_execution_source")
            elif _hash(original_hash) and original != message:
                local.append("unmodified_message_does_not_match_original_model_output")
            elif original_hash is not None and not _hash(original_hash):
                local.append("invalid_original_model_message_hash")
            elif (ordinal, digest(message)) not in self.model_messages:
                local.append("unmodified_message_not_traceable_to_local_output")
            if rewritten is True and not (_hash(original_hash) and original is not None):
                local.append("rewritten_original_message_untraceable")
            if not (_hash(event.get("state_sha256")) and _hash(event.get("payload_hash"))):
                local.append("missing_state_or_payload_binding")
            issues += [f"{issue}:{ordinal}" for issue in local]
        event_issues = sorted(set(issues))
        unmatched = sorted(tool_keys - set(self.feedback))
        if unmatched:
            issues.append("unmatched_official_tool_feedback")
        if scored is not True:
            issues.append("official_scoring_incomplete")
        if stats is not None:
            if stats.get("outer_requests", outer_requests) != outer_requests:
                issues.append("outer_request_count_mismatch")
            if "zero_argument_calls_constructed" in stats and stats["zero_argument_calls_constructed"] != zero_count:
                issues.append("zero_argument_count_mismatch")
        return {"event_consistency_passed": not event_issues,
            "event_consistency_issues": event_issues,
            "technical_gate_passed": scored is True and not issues,
            "technical_gate_issues": sorted(set(issues)), "validated_action_count": len(self.validated),
            "tool_actions": len(tool_keys), "official_feedback_complete": not unmatched,
            "official_feedback_bindings": [self.feedback[k] for k in sorted(self.feedback)],
            "unmatched_tool_actions": [{"outer_request_index": i, "tool_call_id": cid} for i, cid in unmatched],
            "technical_gate_scope": "trace-and-official-feedback-consistency-not-task-success"}


def validate_events(events, official_metadata=None, *, condition_id=None):
    checker = ContextEvidence(condition_id)
    for event in events:
        if isinstance(event, (tuple, list)) and len(event) == 2:
            kind, payload = event
        else:
            kind, payload = event["kind"], event["payload"]
        checker.observe(kind, payload)
    if official_metadata is not None:
        checker.official_metadata(official_metadata)
    return checker.finalize()
