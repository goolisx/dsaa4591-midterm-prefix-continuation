"""One immediate structured 4B plan followed by an independent 4B fill."""
from __future__ import annotations

from copy import deepcopy

from benchmark_probe.on_demand import digest, require
from benchmark_probe.stepwise import (FILL_INSTRUCTION, StepwiseProcessor, _json,
    _object, _text, build_judge_payload, is_bfcl_empty_parameters, rf_candidates)
from fyp_pilot.protocol import Candidate, canonical_json, validate_execution, validate_schema


DESIGN = "public-request-immediate-plan-v1"
PLAN_TOOL = "submit_immediate_plan"
PLAN_INSTRUCTION = (
    "Using only the exact public conversation and original instruction priority, "
    "submit ONE plan for the immediate next action. Choose one available tool or "
    "RESPOND. Cite public source IDs, state relevant parameter constraints and the "
    "expected observation. Do not supply alternatives, execute a business action, "
    "invent facts or produce a future multi-step plan. Use submit_immediate_plan once."
)


def plan_schema(state):
    return {"type": "object", "properties": {
        "goal": {"type": "string", "minLength": 1},
        "tool_name_or_RESPOND": {"type": "string", "enum": list(state.tools_by_name) + ["RESPOND"]},
        "source_ids": {"type": "array", "items": {"type": "string", "enum": sorted(state.evidence_ids)}},
        "parameter_constraints": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "expected_observation": {"type": "string", "minLength": 1}},
        "required": ["goal", "tool_name_or_RESPOND", "source_ids", "parameter_constraints", "expected_observation"],
        "additionalProperties": False}


class PlanningProcessor(StepwiseProcessor):
    def __init__(self, local_generate, *, case_id, max_plan_output_tokens=512, **kwargs):
        require(type(max_plan_output_tokens) is int and 0 < max_plan_output_tokens <= 512,
                "planning_invalid_output_limit")
        kwargs.pop("mode", None)
        kwargs.setdefault("zero_argument_policy", "bfcl-empty-v1")
        super().__init__(local_generate, mode="rf_self", case_id=case_id, **kwargs)
        self.design = DESIGN
        self.plan_cap = max_plan_output_tokens
        self.stats.update(plans_attempted=0, plans_validated=0)

    def summary(self):
        result = super().summary()
        result.update(design=DESIGN, mode="PLANZ", max_plan_output_tokens=self.plan_cap,
                      plan_constraints_enforced="soft_only", candidate_pool=False)
        return result

    def _rf(self, state):
        schema = plan_schema(state)
        tool = {"type": "function", "function": {"name": PLAN_TOOL,
            "description": "Submit one immediate action plan, without executing it.", "parameters": schema}}
        self.stats["plans_attempted"] += 1
        proposal = self._call("planner", {"messages": [{"role": "system", "content": PLAN_INSTRUCTION},
            {"role": "user", "content": canonical_json({"state": state.as_dict(),
                "source_ids": sorted(state.evidence_ids)})}], "tools": [tool],
            "tool_choice": {"type": "function", "function": {"name": PLAN_TOOL}},
            "max_output_tokens": self.plan_cap, "seed": self.seed})
        require(proposal["usage"]["completion_tokens"] <= self.plan_cap, "planning_output_limit")
        call = self._one_tool_call(proposal["message"], PLAN_TOOL)
        plan = _json(call["function"].get("arguments"), "planning_invalid_json")
        validate_schema(plan, schema)
        require(len(plan["source_ids"]) == len(set(plan["source_ids"]))
                and all(s in state.evidence_ids for s in plan["source_ids"]), "planning_invalid_source")
        for text in [plan["goal"], plan["expected_observation"], *plan["parameter_constraints"]]:
            _text(text, "planning_empty_text")
        self.stats["plans_validated"] += 1
        self._emit("processor_plan_validated", {"state_id": state.state_id, "plan": plan,
            "plan_sha256": digest(plan), "proposer_message_sha256": digest(proposal["message"]),
            "parameter_constraints_are_soft": True})
        candidates = rf_candidates(state)
        selected = next(c for c in candidates if
            (c["id"] == "RESPOND" and plan["tool_name_or_RESPOND"] == "RESPOND") or
            c.get("tool_name") == plan["tool_name_or_RESPOND"])
        payload = build_judge_payload(state, "rf", candidates)
        tools = [] if selected["kind"] == "message" else [t for t in state.as_dict()["tools"]
            if t["function"]["name"] == selected["tool_name"]]
        if tools and self.zero_argument_policy == "bfcl-empty-v1" and is_bfcl_empty_parameters(
                tools[0]["function"]["parameters"]):
            response = {"message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": "plan_zero_" + digest({"state_id": state.state_id, "plan": plan})[:32],
                "type": "function", "function": {"name": selected["tool_name"], "arguments": "{}"}}]},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
            action = {"kind": "tool", "tool_name": selected["tool_name"], "arguments": {}}
            self.stats["zero_argument_calls_constructed"] += 1
            source = "program_zero_args"
        else:
            req = {"messages": [{"role": "system", "content": FILL_INSTRUCTION +
                " The supplied immediate plan is a soft aid, not verified evidence. Its source IDs "
                "refer to the original public state; obey the original conversation."},
                {"role": "user", "content": canonical_json({"state": state.as_dict(),
                    "selection": selected, "immediate_plan": plan})}],
                "tools": tools, "max_output_tokens": self.cap, "seed": self.seed}
            if tools:
                req["tool_choice"] = {"type": "function", "function": {"name": selected["tool_name"]}}
            self.stats["fills_attempted"] += 1
            response = self._call("fill", req)
            if tools:
                call = self._one_tool_call(response["message"], selected["tool_name"])
                action = {"kind": "tool", "tool_name": selected["tool_name"],
                    "arguments": _json(call["function"].get("arguments"), "planning_invalid_arguments")}
            else:
                require(not response["message"].get("tool_calls"), "planning_tool_changed")
                action = {"kind": "message", "content": response["message"].get("content")}
            source = "model_fill"
        action = validate_execution(Candidate(selected["id"], selected["kind"], selected["intent"],
            selected.get("tool_name")), action, state)
        self._record_execution(state, payload, selected, response, action, {
            "source": source, "wrapper_generated_by_program": source == "program_zero_args",
            "plan_sha256": digest(plan), "plan_constraints_enforced": "soft_only",
            "original_model_message_sha256": digest(proposal["message"] if source == "program_zero_args"
                                                     else response["message"]),
            **({"zero_argument_policy": self.zero_argument_policy,
                "parameter_schema_sha256": digest(tools[0]["function"]["parameters"]),
                "fill_model_called": False} if source == "program_zero_args" else {})})
        return response
