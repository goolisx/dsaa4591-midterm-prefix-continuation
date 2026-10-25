"""Prove field-value provenance before accepting a program-built BFCL call.

This is an interface/trace audit, not a semantic judge. The final business
message is explicitly a wrapper. Each value must instead trace to a real local
``submit_parameter_value`` response for the same field, public state and view.
"""
from __future__ import annotations

from copy import deepcopy

from benchmark_probe import bfcl_stepwise as stepwise
from benchmark_probe.context_evidence import _actions
from benchmark_probe.on_demand import digest, public_state
from benchmark_probe.stepwise import _json, build_judge_payload, is_bfcl_empty_parameters, rf_candidates
from fyp_pilot.protocol import canonical_json, validate_schema


CONDITIONS = frozenset({"RJ-OLD", "RJ-CALL", "RJ-OLD-Z", "RJ-CALL-Z", "VF", "VJ"})


def _equal(a, b):
    return canonical_json(a) == canonical_json(b)


class ParameterViewEvidence(stepwise.Evidence):
    def __init__(self, condition_id, *, view_policy=None, visible_binding_hashes=True):
        if condition_id not in CONDITIONS:
            raise ValueError("unknown_parameter_view_evidence_condition")
        self.condition_id = condition_id
        self.view_policy = view_policy or ("full" if condition_id == "VF" else "graded")
        self.visible_binding_hashes = visible_binding_hashes
        zero = condition_id.endswith("-Z") or condition_id in {"VF", "VJ"}
        super().__init__("rf_jev", zero_argument_policy="bfcl-empty-v1" if zero else "model-fill")
        self.sequence = 0
        self.calls, self.completed, self.commit_positions, self.views = {}, {}, {}, {}

    def observe(self, kind, payload):
        self.sequence += 1
        if kind == "bfcl_agent_request" and payload.get("outer_request_index") in self.requests:
            self.issues.append("duplicate_outer_request")
        if kind == "bfcl_agent_response" and payload.get("outer_request_index") in self.responses:
            self.issues.append("duplicate_outer_response")
        super().observe(kind, payload)
        if kind in {"processor_call_started", "processor_call_response"}:
            key = (self.outer, payload.get("call_id"))
            name = "started" if kind.endswith("started") else "response"
            row = self.calls.setdefault(key, {})
            if name in row:
                self.issues.append("duplicate_processor_call_event:" + str(self.outer))
            row[name], row[name + "_position"] = deepcopy(payload), self.sequence
        elif kind == "processor_parameter_completed":
            self.completed.setdefault(self.outer, []).append((self.sequence, deepcopy(payload)))
            if self.outer in self.commit_positions:
                self.issues.append("parameter_completed_after_business_commit:" + str(self.outer))
        elif kind == "processor_parameter_view":
            self.views.setdefault(self.outer, []).append((self.sequence, deepcopy(payload)))
        elif kind == "processor_execution_validated":
            self.commit_positions[self.outer] = self.sequence

    def _view(self, ordinal, state, name, parameter, view_event, view_position):
        from benchmark_probe.parameter_views import build_materials, build_rating_payload, render_parameter_view, judgment_mode
        from benchmark_probe.parameter_view_bridge import BATCH_PROTOCOL, validate_view_choice_request
        store = build_materials(self.requests[ordinal]["messages"])
        fn = state.tools_by_name[name]
        policy = self.view_policy
        payload = build_rating_payload(store, fn, parameter, mode=judgment_mode(policy))
        ratings = None
        if policy != "full":
            answers = {}
            for key, row in self.calls.items():
                if key[0] != ordinal:
                    continue
                started, response = row.get("started", {}), row.get("response", {})
                request = started.get("request", {})
                envelope = request.get("decision_payload", {})
                if envelope.get("protocol") != BATCH_PROTOCOL:
                    continue
                if not _equal(envelope.get("rating_payload"), payload):
                    continue
                validate_view_choice_request(request)
                result = response.get("response", {})
                batch_answers = result.get("answers", {})
                if not (started.get("external") is True and response.get("external") is True
                        and row["started_position"] < row.get("response_position", float("inf")) < view_position
                        and result.get("protocol") == BATCH_PROTOCOL
                        and _equal(result.get("binding"), envelope["binding"])
                        and result.get("payload_hash") == request.get("payload_hash")
                        and set(batch_answers) == set(envelope["questions"])
                        and not set(answers) & set(batch_answers)):
                    raise ValueError("parameter_view_judge_response_unverified")
                answers.update(deepcopy(batch_answers))
            ratings = {"protocol": "parameter-view-ratings-v1", "binding": payload["binding"], "answers": answers}
        expected = render_parameter_view(store, fn, parameter, ratings, policy=policy)
        if (view_event.get("state_id") != state.state_id or view_event.get("tool_name") != name
                or view_event.get("parameter") != parameter
                or view_event.get("source_sha256") != store["source_sha256"]
                or view_event.get("rating_payload_sha256") != digest(payload)
                or view_event.get("view_sha256") != digest(expected)
                or not _equal(view_event.get("view"), expected)):
            raise ValueError("parameter_view_not_exact_source_bound_rendering")
        # For lookup conditions the initial source-bound view is still checked
        # above. A complete request/response replay must validate recovery before
        # a different final fill view can be admitted here.
        if policy in {"read", "read-ui", "read-direct"}:
            return self.replayed_fill_views[(state.state_id, parameter)]
        return expected

    def _source_state(self, ordinal, event):
        request = self.requests[ordinal]
        state_id = event["state_id"]
        suffix = f":r{ordinal:03d}"
        if not isinstance(state_id, str) or not state_id.endswith(suffix):
            raise ValueError("state_id_invalid")
        state = public_state(request, state_id[:-len(suffix)], ordinal)
        payload = build_judge_payload(state, "rf", rf_candidates(state))
        if (event.get("state_sha256") != digest(state.as_dict())
                or event.get("payload_hash") != digest(payload)):
            raise ValueError("public_state_or_route_payload_mismatch")
        selected = event.get("selected_candidate")
        candidates = {x["id"]: x for x in payload["candidates"]}
        if event.get("choice_id") not in candidates or not _equal(selected, candidates[event["choice_id"]]):
            raise ValueError("selected_candidate_not_complete_rf_menu_choice")
        return state, selected

    def _model_message_exists(self, ordinal, message):
        return any(key[0] == ordinal and row.get("response", {}).get("external") is False
                   and _equal(row.get("response", {}).get("response", {}).get("message"), message)
                   for key, row in self.calls.items())

    def _fields(self, ordinal, event, state, selected):
        issues = []
        provenance = event.get("provenance", {})
        if self.condition_id not in {"VF", "VJ"}:
            issues.append("parameter_wrapper_not_allowed_for_condition")
        if not (provenance.get("parameter_values_generated_by") == "4b"
                and provenance.get("wrapper_generated_by_program") is True
                and provenance.get("arguments_rewritten") is False):
            issues.append("parameter_wrapper_provenance_missing")
        action = event.get("action", {})
        name = action.get("tool_name")
        if selected.get("kind") != "tool" or selected.get("tool_name") != name:
            return issues + ["parameter_wrapper_selected_tool_mismatch"]
        tools = [t["function"] for t in self.requests[ordinal]["tools"] if t["function"]["name"] == name]
        if len(tools) != 1:
            return issues + ["parameter_wrapper_tool_schema_missing"]
        original_schema = tools[0]["parameters"]
        schema = state.tools_by_name[name]["parameters"]
        order = list(original_schema.get("properties", {}))
        if not order or provenance.get("parameter_order") != order:
            issues.append("parameter_order_not_source_schema_order")
        records = self.completed.get(ordinal, [])
        views = self.views.get(ordinal, [])
        if (not isinstance(provenance.get("parameter_records"), list)
                or not _equal(provenance["parameter_records"], [r for _, r in records])):
            issues.append("parameter_completion_records_mismatch")
        if len(records) != len(order):
            issues.append("parameter_completion_coverage_incomplete")
        if len(views) != len(order):
            issues.append("parameter_view_coverage_incomplete")
        if any(position >= self.commit_positions[ordinal] for position, _ in records):
            issues.append("business_commit_before_all_parameters_completed")
        raw_fields = {key: row for key, row in self.calls.items() if key[0] == ordinal
                      and row.get("started", {}).get("role") == "parameter_fill"}
        if len(raw_fields) != len(order):
            issues.append("parameter_fill_call_coverage_incomplete")
        used, arguments, previous_completion = set(), {}, -1
        source_hash = digest(self.requests[ordinal]["messages"])
        for index, (position, record) in enumerate(records):
            try:
                if (index >= len(order) or record.get("parameter_index") != index
                        or record.get("parameter") != order[index]
                        or record.get("state_id") != state.state_id or record.get("tool_name") != name
                        or record.get("source_sha256") != source_hash
                        or not stepwise._is_hash(record.get("view_sha256"))
                        or not stepwise._is_hash(record.get("raw_message_sha256"))):
                    raise ValueError("parameter_completion_binding_mismatch")
                candidates = [(key, row) for key, row in raw_fields.items() if key not in used
                    and digest(row.get("response", {}).get("response", {}).get("message"))
                        == record["raw_message_sha256"]
                    and row.get("response_position", float("inf")) < position]
                if not candidates:
                    raise ValueError("parameter_value_not_traceable_to_local_response")
                key, row = min(candidates, key=lambda item: item[1]["response_position"])
                used.add(key)
                started, responded = row["started"], row["response"]
                if (started.get("external") is not False or responded.get("external") is not False
                        or responded.get("role") != "parameter_fill"
                        or not previous_completion < row["started_position"] < row["response_position"] < position
                        or started.get("request_sha256") != digest(started.get("request"))):
                    raise ValueError("parameter_fill_event_order_or_call_binding_invalid")
                request = started["request"]
                target = _json(request["messages"][-1]["content"], "invalid_parameter_fill_target_json")
                parameter = order[index]
                if index >= len(views):
                    raise ValueError("parameter_view_missing")
                view_position, view_event = views[index]
                if (view_event.get("parameter_index") != index or
                        not previous_completion < view_position < row["started_position"]):
                    raise ValueError("parameter_view_order_invalid")
                view = self._view(ordinal, state, name, parameter, view_event, view_position)
                is_required = parameter in original_schema.get("required", [])
                expected = {"state_id": state.state_id, "tool_name": name, "parameter": parameter,
                            "required": is_required}
                if self.visible_binding_hashes:
                    expected.update(source_sha256=source_hash, view_sha256=record["view_sha256"])
                if (not isinstance(target, dict) or set(target) != set(expected) | {"parameter_schema", "tool_description"}
                        or any(not _equal(target.get(k), value) for k, value in expected.items())):
                    raise ValueError("parameter_fill_target_binding_mismatch")
                if not _equal(target.get("parameter_schema"), schema["properties"][parameter]):
                    raise ValueError("parameter_fill_schema_binding_mismatch")
                from benchmark_probe.parameter_view_processor import FIELD_INSTRUCTION, FIELD_TOOL, field_tool
                if (not _equal(request["messages"], [{"role": "system", "content": FIELD_INSTRUCTION},
                        *view["messages"], request["messages"][-1]])
                        or not _equal(request.get("tools"), [field_tool(schema["properties"][parameter], is_required)])
                        or request.get("tool_choice") != {"type": "function", "function": {"name": FIELD_TOOL}}
                        or target.get("tool_description") != state.tools_by_name[name].get("description", "")):
                    raise ValueError("parameter_fill_visible_view_or_schema_changed")
                message = responded["response"]["message"]
                from benchmark_probe.stepwise import StepwiseProcessor
                call = StepwiseProcessor._one_tool_call(message, "submit_parameter_value")
                value = _json(call["function"].get("arguments"), "invalid_parameter_value_json")
                present = value.get("present") if isinstance(value, dict) else None
                if type(present) is not bool or set(value) != ({"present", "value"} if present else {"present"}):
                    raise ValueError("parameter_presence_shape_invalid")
                if record.get("present") is not present or ("value" in record) is not present:
                    raise ValueError("parameter_presence_record_mismatch")
                if present:
                    validate_schema(value["value"], schema["properties"][parameter])
                    if not _equal(record["value"], value["value"]):
                        raise ValueError("parameter_value_changed_after_model_output")
                    arguments[parameter] = deepcopy(value["value"])
                elif is_required:
                    raise ValueError("required_parameter_omitted")
                previous_completion = position
            except Exception as exc:
                issues.append(getattr(exc, "code", str(exc) if isinstance(exc, ValueError) else type(exc).__name__))
        if len(used) != len(raw_fields):
            issues.append("unconsumed_parameter_fill_responses")
        if not _equal(action.get("arguments"), arguments):
            issues.append("business_arguments_not_exact_model_parameter_values")
        try:
            validate_schema(action.get("arguments"), schema)
        except Exception:
            issues.append("business_arguments_schema_invalid")
        return issues

    def finalize(self, *, scored, outer_requests, stats):
        wrappers = {i for i, event in self.validated.items()
                    if event.get("provenance", {}).get("source") == "model_parameter_values"}
        if not wrappers:
            result = super().finalize(scored=scored, outer_requests=outer_requests, stats=stats)
            issues = list(result["technical_gate_issues"])
        else:
            # Re-prove the common obligations for all action kinds. In
            # particular, do not erase the old checker's provenance warning and
            # pretend it proved a novel multi-response wrapper.
            expected = set(range(outer_requests))
            issues = list(self.issues)
            if scored is not True:
                issues.append("official_scoring_incomplete")
            if not expected or not (set(self.requests) == set(self.responses) == set(self.validated) == expected):
                issues.append("incomplete_boundary_action_evidence")
            tool_actions, zeros = set(), 0
            for ordinal, event in self.validated.items():
                provenance = event.get("provenance", {})
                message = event.get("message")
                if (not _equal(message, self.responses.get(ordinal, {}).get("message"))
                        or event.get("message_sha256") != digest(message)):
                    issues.append("validated_returned_message_mismatch:" + str(ordinal))
                try:
                    actions, ids = _actions(message)
                    if len(actions) != 1 or not _equal(actions[0], event.get("action")):
                        raise ValueError("single_action_contract_unverified")
                    if event.get("tool_call_ids") != ids:
                        raise ValueError("validated_tool_call_ids_mismatch")
                    action = actions[0]
                    if action["kind"] == "tool":
                        tool_actions.add(ordinal)
                    if provenance.get("arguments_rewritten") is not False:
                        raise ValueError("execution_argument_preservation_unverified")
                    source = provenance.get("source")
                    if source == "program_zero_args":
                        zeros += 1
                        schema = next(t["function"]["parameters"] for t in self.requests[ordinal]["tools"]
                                      if t["function"]["name"] == action.get("tool_name"))
                        if not (self.zero_argument_policy == "bfcl-empty-v1" and is_bfcl_empty_parameters(schema)
                                and action.get("arguments") == {}
                                and provenance.get("parameter_schema_sha256") == digest(schema)
                                and provenance.get("zero_argument_policy") == self.zero_argument_policy
                                and provenance.get("fill_model_called") is False
                                and provenance.get("wrapper_generated_by_program") is True):
                            raise ValueError("zero_argument_provenance_unverified")
                    elif source not in {"model_parameter_values", "model_fill"}:
                        raise ValueError("wrong_execution_provenance")
                except Exception as exc:
                    issues.append(getattr(exc, "code", str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
                                  + ":" + str(ordinal))
            if not tool_actions:
                issues.append("no_real_tool_action_observed")
            if tool_actions - set(self.feedback):
                issues.append("unmatched_official_tool_feedback")
            if not stats or stats.get("selection_boundaries") != outer_requests:
                issues.append("selection_boundary_coverage_incomplete")
            if (stats or {}).get("zero_argument_calls_constructed") != zeros:
                issues.append("zero_argument_count_mismatch")
            if not (stats or {}).get("jev_calls_attempted", 0):
                issues.append("no_real_jev_call_observed")
            result = {"validated_action_count": len(self.validated), "tool_actions": len(tool_actions),
                "official_feedback_bindings": [self.feedback[k] for k in sorted(self.feedback)],
                "unmatched_tool_action_ordinals": sorted(tool_actions - set(self.feedback))}
        for ordinal, event in self.validated.items():
            try:
                state, selected = self._source_state(ordinal, event)
                source = event.get("provenance", {}).get("source")
                if source == "model_parameter_values":
                    issues += [item + ":" + str(ordinal) for item in self._fields(ordinal, event, state, selected)]
                else:
                    if self.completed.get(ordinal):
                        issues.append("parameter_completions_without_parameter_wrapper:" + str(ordinal))
                    if source == "model_fill" and not self._model_message_exists(ordinal, event.get("message")):
                        issues.append("business_message_not_traceable_to_local_response:" + str(ordinal))
                    action = event.get("action", {})
                    if ((action.get("kind") == "tool" and
                         (selected.get("kind") != "tool" or selected.get("tool_name") != action.get("tool_name")))
                            or (action.get("kind") == "message" and selected.get("kind") != "message")):
                        issues.append("selected_action_kind_or_tool_mismatch:" + str(ordinal))
            except Exception as exc:
                issues.append(getattr(exc, "code", str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
                              + ":" + str(ordinal))
        issues = sorted(set(issues))
        result.update(technical_gate_passed=not issues, technical_gate_issues=issues,
            parameter_wrapper_actions=len(wrappers),
            parameter_values_audited=sum(len(self.completed.get(i, [])) for i in wrappers),
            final_business_wrapper_generated_by_program=bool(wrappers),
            technical_gate_scope="per-parameter-local-output-provenance-and-official-feedback-not-task-success")
        return result
