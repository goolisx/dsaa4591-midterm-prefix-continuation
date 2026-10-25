"""Every-step RF/Jev with explicit public-source parameter interventions.

PC/P1/P2/P2S/P3 are separate conditions. All proposal, judgment, interpretation,
and final-fill requests pass through the inherited bounded call/accounting path.
The module receives public requests only and never reads benchmark references.
"""
from __future__ import annotations

from copy import deepcopy

from fyp_pilot.protocol import Candidate, canonical_json, validate_execution
from .on_demand import digest, require
from .stepwise import (StepwiseProcessor, FILL_INSTRUCTION, build_judge_payload,
                       rf_candidates, is_bfcl_empty_parameters, _json)
from .context_protocol import (make_snapshot, source_proposal_state, validate_pool,
    SOURCE_PROPOSAL_INSTRUCTION, SOURCE_PROPOSAL_TOOL, INTERPRETATION_INSTRUCTION,
    INTERPRETATION_TOOL, build_interpretation_pool, validate_judgment)
from .source_store import build_source_pool
from .context_bridge import build_choice_batches, build_interpretation_batch
from .parameter_decisions import choose_atoms, choose_plan
from .parameter_render import render_card, commit_parameters


CONDITIONS = ("PC", "P1", "P2", "P2S", "P3")
DESIGN = "context-parameter-v1"


class ContextParameterProcessor(StepwiseProcessor):
    def __init__(self, local_generate, *, condition_id="P2", context_decide=None,
                 jev_decide=None, case_id, semantic_judge="jev", frozen_pool=None,
                 frozen_interpretations=None, frozen_judgments=None, artifact_reuse=None, **kwargs):
        condition_id = "PC" if condition_id == "P-CONTROL" else condition_id
        require(condition_id in CONDITIONS, "unsupported_parameter_condition")
        require(semantic_judge in {"jev", "self"}, "unsupported_parameter_semantic_judge")
        require(condition_id == "PC" or semantic_judge == "self" or callable(context_decide), "context_judge_callback_required")
        require(callable(jev_decide), "route_judge_callback_required")
        require(kwargs.pop("mode", "rf_jev") == "rf_jev", "parameter_route_must_be_rf_jev")
        require(kwargs.pop("zero_argument_policy", "bfcl-empty-v1") == "bfcl-empty-v1",
                "parameter_common_zero_policy_required")
        self.condition_id = condition_id
        self.context_decide = context_decide
        self.semantic_judge = semantic_judge
        self.frozen_pool, self.frozen_interpretations = deepcopy(frozen_pool), deepcopy(frozen_interpretations)
        self.artifact_reuse = deepcopy(artifact_reuse)
        self.frozen_judgments = deepcopy(frozen_judgments)
        def dispatch(request):
            protocol = request.get("decision_payload", {}).get("protocol")
            callback = jev_decide if protocol == "stepwise-decision-v1" else context_decide
            require(callable(callback), "context_judge_callback_required")
            return callback(request)
        super().__init__(local_generate, mode="rf_jev", case_id=case_id,
            jev_decide=dispatch, zero_argument_policy="bfcl-empty-v1", **kwargs)
        self.design = DESIGN
        self.stats.update(source_proposals=0, source_pools_validated=0, source_relations=0,
            managed_fields_total=0, parameter_judgment_batches=0, interpretation_proposals=0,
            program_parameter_bindings=0, soft_parameter_fills=0, coverage_zero_boundaries=0,
            parameter_skipped_respond=0, parameter_skipped_zero=0)

    def summary(self):
        result = super().summary()
        result.update(condition_id=self.condition_id, parameter_protocol="parameter-context-v1",
            source_proposal_retries=0, semantic_retries=0, candidate_rebuilds=0,
            context_judge_readout=("jev-decisions-multiple-questions" if self.semantic_judge == "jev"
                                   else "generated-multiple-choice-json"),
            hard_parameter_binding=self.condition_id in {"P1", "P2", "P3"},
            soft_parameter_annotations=self.condition_id == "P2S",
            cross_condition_model_output_cache=False)
        return result

    def _proposal(self, instruction, tool, content, role):
        request = {"messages": [{"role": "system", "content": instruction},
            {"role": "user", "content": canonical_json(content)}], "tools": [deepcopy(tool)],
            "tool_choice": {"type": "function", "function": {"name": tool["function"]["name"]}},
            "max_output_tokens": self.cap, "seed": self.seed}
        response = self._call(role, request)
        call = self._one_tool_call(response["message"], tool["function"]["name"])
        value = _json(call["function"].get("arguments"), "context_invalid_proposal_json")
        self._emit("processor_parameter_proposal", {"role": role,
            "call_id": self.stats["total_calls_attempted"], "proposal_tool_call_id": call["id"],
            "proposal_message_sha256": digest(response["message"]), "proposal": value})
        return value

    def _context_judge(self, request):
        request = deepcopy(request)
        request.update(max_output_tokens=self.cap, seed=self.seed,
                       call_index=self.stats["total_calls_attempted"] + 1)
        if self.frozen_judgments is not None:
            matches = [j for j in self.frozen_judgments if j.get("payload_hash") == request["payload_hash"]]
            require(len(matches) == 1, "JUDGE_INVALID")
            result = validate_judgment(matches[0], request)
            self._emit("processor_parameter_artifact_reused", {"artifact_kind": "judgment",
                "artifact_sha256": digest(result), "artifact_reused": True, "actual_model_calls": 0,
                "reuse_source": self.artifact_reuse})
            self._emit("processor_parameter_judgment_validated", result)
            return result
        self.stats["parameter_judgment_batches"] += 1
        self._emit("processor_parameter_judgment_requested", {
            "payload_hash": request["payload_hash"], "decision_payload": request["decision_payload"]})
        if self.semantic_judge == "jev":
            result = self._call("judge", request, external=True)
        else:
            # Same immutable envelope, with an explicit generated JSON answer
            # interface. Actual local token usage is retained, never relabeled as Jev.
            local_request = {k: deepcopy(v) for k, v in request.items()
                             if k not in {"decision_payload", "payload_hash", "call_index"}}
            local_request["messages"][0]["content"] += (
                ' For this local output interface return only JSON: {"answers":'
                '{"question_id":{"type":"choice","choice":"listed label"}}}. '
                "Include every question ID exactly once. Do not call tools.")
            response = self._call("judge", local_request, external=False)
            require(not response["message"].get("tool_calls"), "context_self_judge_tool_call")
            value = _json(response["message"].get("content"), "context_self_judge_invalid_json")
            require(isinstance(value, dict) and set(value) == {"answers"}, "context_self_judge_invalid_json")
            result = {"protocol": "context-judgment-v1", "binding": request["decision_payload"]["binding"],
                "payload_hash": request["payload_hash"], "answers": value["answers"],
                "usage": deepcopy(response["usage"]), "judge_readout": "generated-multiple-choice-json"}
        result = validate_judgment(result, request)
        self._emit("processor_parameter_judgment_validated", result)
        return result

    def _fill(self, state, payload, selected, *, pool=None, plan=None, card=None, snapshot=None,
              skipped_reason=None):
        tools = [] if selected["kind"] == "message" else [t for t in state.as_dict()["tools"]
            if t["function"]["name"] == selected["tool_name"]]
        content = {"state": state.as_dict(), "selection": selected,
                   "decision_payload_sha256": digest(payload)}
        if card is not None:
            content["derived_parameter_metadata"] = card
        request = {"messages": [{"role": "system", "content": FILL_INSTRUCTION},
            {"role": "user", "content": canonical_json(content)}], "tools": tools,
            "max_output_tokens": self.cap, "seed": self.seed}
        if tools:
            request["tool_choice"] = {"type": "function", "function": {"name": selected["tool_name"]}}
        self.stats["fills_attempted"] += 1
        response = self._call("fill", request)
        original = deepcopy(response["message"])
        provenance = {"source": "small_llm_completion", "wrapper_generated_by_program": False,
            "arguments_rewritten": False, "original_model_message_sha256": digest(original),
            "condition_id": self.condition_id, "skipped_reason": skipped_reason}
        if tools:
            call = self._one_tool_call(response["message"], selected["tool_name"])
            arguments = _json(call["function"].get("arguments"), "context_invalid_model_arguments")
            require(isinstance(arguments, dict), "context_invalid_model_arguments")
            if plan is not None:
                soft = self.condition_id == "P2S"
                committed = commit_parameters(pool, plan, arguments, soft=soft, snapshot=snapshot)
                provenance.update(committed["provenance"])
                provenance["source"] = "small_llm_completion" if soft else "parameter_program_binding"
                if soft:
                    self.stats["soft_parameter_fills"] += 1
                else:
                    self.stats["program_parameter_bindings"] += 1
                    original_id = call["id"]
                    new_id = "context_bound_" + digest({"state_id": state.state_id,
                        "pool_sha256": digest(pool), "plan_sha256": digest(plan),
                        "original_message_sha256": digest(original)})[:32]
                    call["id"] = new_id
                    call["function"]["arguments"] = canonical_json(committed["arguments"])
                    provenance.update(wrapper_generated_by_program=True,
                        original_tool_call_id=original_id, id_remapping={original_id: new_id})
                arguments = committed["arguments"]
            action = {"kind": "tool", "tool_name": selected["tool_name"], "arguments": arguments}
        else:
            require(not response["message"].get("tool_calls"), "stepwise_tool_changed")
            action = {"kind": "message", "content": response["message"].get("content")}
        locked = Candidate(selected["id"], selected["kind"], selected["intent"], selected.get("tool_name"))
        action = validate_execution(locked, action, state)
        if pool is not None:
            provenance.update(snapshot_sha256=digest(snapshot), pool_sha256=digest(pool),
                source_pool_managed_fields=[s["parameter"] for s in pool["slots"]],
                managed_relation_count=sum(len(s["candidate_atom_ids"]) for s in pool["slots"]))
        response["provider_metadata"] = dict(response.get("provider_metadata", {}),
            original_model_message_sha256=digest(original), parameter_condition=self.condition_id,
            submitted_business_message_generated_by_wrapper=provenance["wrapper_generated_by_program"],
            parameter_arguments_rewritten=provenance["arguments_rewritten"])
        self.stats["executions_validated"] += 1
        self._emit("processor_execution_validated", {"state_id": state.state_id,
            "state_sha256": digest(state.as_dict()), "payload_hash": digest(payload),
            "choice_id": selected["id"], "selected_candidate": selected, "action": action,
            "message": response["message"], "tool_call_ids": [c["id"] for c in
                response["message"].get("tool_calls") or []], "message_sha256": digest(response["message"]),
            "original_model_message": original,
            "provenance": dict(provenance, candidate_pool_sha256=digest(payload["candidates"]))})
        return response

    def _zero(self, state, payload, selected, schema):
        self._deadline()
        action = {"kind": "tool", "tool_name": selected["tool_name"], "arguments": {}}
        action = validate_execution(Candidate(selected["id"], "tool", selected["intent"], selected["tool_name"]),
                                    action, state)
        call_id = "stepwise_zero_" + digest({"state_id": state.state_id,
            "payload_hash": digest(payload), "choice_id": selected["id"]})[:32]
        response = {"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": selected["tool_name"], "arguments": "{}"}}]},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "provider_metadata": {
                "submitted_business_message_generated_by_wrapper": True, "independent_executor_generation": False,
                "zero_argument_policy": self.zero_argument_policy}}
        self.stats["zero_argument_calls_constructed"] += 1
        self.stats["parameter_skipped_zero"] += 1
        self._emit("processor_parameter_skipped", {"state_id": state.state_id, "skipped_reason": "explicit_empty_signature"})
        self._record_execution(state, payload, selected, response, action, {"source": "program_zero_args",
            "wrapper_generated_by_program": True, "zero_argument_policy": self.zero_argument_policy,
            "parameter_schema_sha256": digest(schema), "fill_model_called": False})
        return response

    def _rf(self, state):
        payload = build_judge_payload(state, "rf", rf_candidates(state))
        choice = self._select(payload)
        selected = next(c for c in payload["candidates"] if c["id"] == choice)
        if selected["kind"] == "message":
            self.stats["parameter_skipped_respond"] += 1
            self._emit("processor_parameter_skipped", {"state_id": state.state_id, "skipped_reason": "respond"})
            return self._fill(state, payload, selected, skipped_reason="respond")
        schema = state.tools_by_name[selected["tool_name"]]["parameters"]
        if is_bfcl_empty_parameters(schema):
            return self._zero(state, payload, selected, schema)
        public = state.as_dict()["observation"]["content"]
        snapshot = make_snapshot(state.state_id, public["source_messages"], state.as_dict()["tools"],
            selected["tool_name"], tool_schema_annotations=public["tool_schema_annotations"])
        if self.frozen_pool is None:
            self.stats["source_proposals"] += 1
            proposal = self._proposal(SOURCE_PROPOSAL_INSTRUCTION, SOURCE_PROPOSAL_TOOL,
                                      source_proposal_state(snapshot), "source_proposer")
            pool = build_source_pool(snapshot, proposal)
        else:
            pool = validate_pool(self.frozen_pool, snapshot)
            self._emit("processor_parameter_artifact_reused", {"artifact_kind": "source_pool",
                "artifact_sha256": digest(pool), "artifact_reused": True, "actual_model_calls": 0,
                "reuse_source": self.artifact_reuse})
        self.stats["source_pools_validated"] += 1
        relations = sum(len(s["candidate_atom_ids"]) for s in pool["slots"])
        self.stats["source_relations"] += relations
        self.stats["managed_fields_total"] += len(pool["slots"])
        self._emit("processor_parameter_pool_validated", {"state_id": state.state_id,
            "snapshot_sha256": digest(snapshot), "pool_sha256": digest(pool), "pool": pool,
            "managed_fields": [s["parameter"] for s in pool["slots"]], "relation_count": relations,
            "coverage_zero": not relations})
        if not relations:
            self.stats["coverage_zero_boundaries"] += 1
            return self._fill(state, payload, selected, pool=pool, snapshot=snapshot,
                card=render_card(pool), skipped_reason="no_manageable_source_relations")
        if self.condition_id == "PC":
            return self._fill(state, payload, selected, pool=pool, snapshot=snapshot, card=render_card(pool))
        if self.condition_id == "P3":
            if self.frozen_interpretations is None:
                self.stats["interpretation_proposals"] += 1
                proposal = self._proposal(INTERPRETATION_INSTRUCTION, INTERPRETATION_TOOL,
                    {"snapshot": snapshot, "pool": pool}, "interpretation_proposer")
                interpretations = build_interpretation_pool(snapshot, pool, proposal)
            else:
                interpretations = build_interpretation_pool(snapshot, pool,
                    {"candidates": self.frozen_interpretations["candidates"]})
                require(interpretations == self.frozen_interpretations, "CANDIDATE_INVALID")
                self._emit("processor_parameter_artifact_reused", {"artifact_kind": "interpretations",
                    "artifact_sha256": digest(interpretations), "artifact_reused": True, "actual_model_calls": 0,
                    "reuse_source": self.artifact_reuse})
            self._emit("processor_interpretations_validated", {"interpretations": interpretations,
                "interpretation_sha256": digest(interpretations)})
            judgment = self._context_judge(build_interpretation_batch(snapshot, pool, interpretations, seed=self.seed))
            plan = choose_plan(pool, interpretations, judgment, snapshot=snapshot)
        else:
            mode = "score" if self.condition_id == "P1" else "select"
            judgments = [self._context_judge(request) for request in
                         build_choice_batches(snapshot, pool, mode, seed=self.seed)]
            plan = choose_atoms(pool, judgments, mode, soft=self.condition_id == "P2S", snapshot=snapshot)
        self._emit("processor_parameter_plan_validated", {"plan": plan, "plan_sha256": digest(plan)})
        require(plan["status"] in ({"READY", "SOFT_UNRESOLVED"} if self.condition_id == "P2S" else {"READY"}),
                plan["status"])
        return self._fill(state, payload, selected, pool=pool, plan=plan, snapshot=snapshot,
            card=render_card(pool, plan, soft=self.condition_id == "P2S"))
