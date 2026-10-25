"""Passive recovery of source-bound low-importance material, never tool replay."""
from copy import deepcopy
from benchmark_probe.on_demand import require, digest
from benchmark_probe.parameter_view_processor import ParameterViewProcessor
from benchmark_probe.parameter_views import render_parameter_view
from benchmark_probe.context_bridge import make_choice_request
from benchmark_probe.stepwise import _json
from fyp_pilot.protocol import canonical_json

LOOKUP_TOOL = "choose_parameter_context"
MAX_PARAMETER_READS = 2
MAX_EPISODE_READS = 4
MAX_PARAMETER_RESTORED_TOKENS = 4096
MAX_EPISODE_RESTORED_TOKENS = 16384


def lookup_request(fill_request, view, excluded):
    ids = [m for m in view["recoverable_ids"] if m not in excluded]
    # The same interface is offered even with an empty index; CONTINUE is then
    # the only valid choice. No hidden material IDs or deleted items are exposed.
    tool = {"type": "function", "function": {"name": LOOKUP_TOOL,
        "description": "Before filling this parameter, optionally request original historical material. "
            "Choose CONTINUE when no further material is needed. This executes no business action.",
        "parameters": {"type": "object", "properties": {"choice": {"type": "string",
            "enum": ["CONTINUE", *ids]}}, "required": ["choice"], "additionalProperties": False}}}
    req = deepcopy(fill_request)
    req["messages"][0] = {"role": "system", "content":
        "Respect original instructions. You are preparing to fill ONE parameter. "
        "Inspect the displayed evidence and target. Select CONTINUE to fill now, or select "
        "one listed material ID to request its original full text. Do not propose parameter "
        "interpretations or execute a business function. A request may be denied."}
    req["tools"] = [tool]
    req["tool_choice"] = {"type": "function", "function": {"name": LOOKUP_TOOL}}
    return req


def approval_request(store, fn, parameter, view, mid, seed):
    require(mid in view["recoverable_ids"], "lookup_id_not_recoverable")
    state = {"source_messages": deepcopy(store["source_messages"]),
        "materials": deepcopy(store["materials"]), "selected_tool": deepcopy(fn),
        "parameter": parameter, "view_sha256": digest(view), "requested_material_id": mid}
    binding = {"snapshot_id": "lookup_" + digest(state)[:24], "snapshot_sha256": digest(state)}
    return make_choice_request("lookup-approval-v1", binding, state,
        {"RESTORE": {"type": "choice", "instructions":
            "The model requests the original text of the specified low-importance material "
            "while filling the selected parameter. Decide whether restoring it helps accurate "
            "parameter generation. Select only a listed decision.", "criteria": {
                "ALLOW": "Restoring this material is justified for this parameter.",
                "DENY": "Restoring it is unnecessary or misleading for this parameter.",
                "UNKNOWN": "Cannot determine whether restoration is justified."}}}, seed=seed)


class LookupParameterProcessor(ParameterViewProcessor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        require(self.view_policy in {"read", "read-ui", "read-direct"}, "lookup_policy_invalid")
        self.stats.update(lookup_requests=0, lookup_allowed=0, lookup_denied=0,
            lookup_unknown=0, lookup_restored_tokens=0, lookup_local_decisions=0)

    def summary(self):
        result = super().summary()
        result.update(lookup_enabled=True, lookup_request_limit_per_parameter=MAX_PARAMETER_READS,
            lookup_request_limit_per_episode=MAX_EPISODE_READS,
            lookup_restored_token_limit_per_parameter=MAX_PARAMETER_RESTORED_TOKENS,
            lookup_restored_token_limit_per_episode=MAX_EPISODE_RESTORED_TOKENS)
        return result

    def _fill_parameter(self, req, view, store, fn, parameter, ratings):
        restored, attempted = [], []
        used_tokens = 0
        for _ in range(MAX_PARAMETER_READS):
            if self.stats["lookup_requests"] >= MAX_EPISODE_READS:
                break
            choose_req = lookup_request(req, view, attempted)
            self.stats["lookup_local_decisions"] += 1
            response = self._call("context_request", choose_req)
            call = self._one_tool_call(response["message"], LOOKUP_TOOL)
            choice = _json(call["function"]["arguments"], "lookup_choice_invalid")
            require(isinstance(choice, dict) and set(choice) == {"choice"}
                and choice["choice"] in choose_req["tools"][0]["function"]["parameters"]["properties"]["choice"]["enum"],
                "lookup_choice_invalid")
            mid = choice["choice"]
            if mid == "CONTINUE":
                break
            attempted.append(mid)
            self.stats["lookup_requests"] += 1
            allowed, decision = True, "DIRECT"
            if self.view_policy != "read-direct":
                judge_req = approval_request(store, fn, parameter, view, mid, self.seed)
                judge_req["call_index"] = self.stats["total_calls_attempted"] + 1
                result = self._call("judge", judge_req, external=True)
                require(result.get("protocol") == "context-judgment-v1"
                    and result.get("binding") == judge_req["decision_payload"]["binding"]
                    and result.get("payload_hash") == judge_req["payload_hash"]
                    and set(result.get("answers", {})) == {"RESTORE"}, "lookup_approval_invalid")
                answer = result["answers"]["RESTORE"]
                require(answer.get("type") == "choice" and answer.get("choice") in {"ALLOW", "DENY", "UNKNOWN"},
                    "lookup_approval_invalid")
                decision = answer["choice"]
                allowed = decision == "ALLOW"
                self.stats["lookup_unknown"] += int(decision == "UNKNOWN")
            if allowed and self.view_policy != "read-ui":
                new_view = render_parameter_view(store, fn, parameter, ratings,
                    policy=self.view_policy, restored=[*restored, mid])
                new_req = deepcopy(req)
                new_req["messages"] = [req["messages"][0], *deepcopy(new_view["messages"]), req["messages"][-1]]
                # Charge actual tokenizer expansion, never bytes-as-tokens.
                require(callable(self.count_tokens), "lookup_tokenizer_required")
                delta = max(0, self.count_tokens(new_req) - self.count_tokens(req))
                if (used_tokens + delta > MAX_PARAMETER_RESTORED_TOKENS or
                    self.stats["lookup_restored_tokens"] + delta > MAX_EPISODE_RESTORED_TOKENS):
                    allowed, decision = False, "RESTORATION_TOKEN_LIMIT"
                else:
                    restored.append(mid)
                    used_tokens += delta
                    self.stats["lookup_restored_tokens"] += delta
                    req, view = new_req, new_view
                    if self.visible_binding_hashes:
                        req["messages"][-1] = {"role": "user", "content": canonical_json({
                            **_json(req["messages"][-1]["content"], "lookup_target_invalid"), "view_sha256": digest(view)})}
            self.stats["lookup_allowed" if allowed else "lookup_denied"] += 1
            self._emit("processor_lookup_result", {"parameter": parameter, "material_id": mid,
                "decision": decision, "restored": mid in restored, "view_sha256": digest(view),
                "restored_ids": list(restored), "restored_tokens": used_tokens})
        self._emit("processor_parameter_fill_view", {"state_id": _json(req["messages"][-1]["content"],
            "lookup_target_invalid")["state_id"], "parameter": parameter,
            "view": deepcopy(view), "request_sha256": digest(req)})
        return req, view, self._call("parameter_fill", req)
