"""Extend field provenance checks with exact, unpaid lookup trajectory replay."""
from copy import deepcopy
from benchmark_probe.on_demand import digest
from benchmark_probe.parameter_view_evidence import ParameterViewEvidence
from fyp_pilot.protocol import canonical_json


class RoundEvidence(ParameterViewEvidence):
    def __init__(self, policy, *, visible_binding_hashes=True):
        super().__init__("VF" if policy == "full" else "VJ", view_policy=policy,
            visible_binding_hashes=visible_binding_hashes)
        self.tape = []
        self.replayed_fill_views = {}
        self.count_tokens = None

    def observe(self, kind, payload):
        self.tape.append((kind, deepcopy(payload)))
        super().observe(kind, payload)

    def _replay(self):
        from benchmark_probe.parameter_lookup import LookupParameterProcessor
        started = [p for k, p in self.tape if k == "processor_call_started"]
        responses = {p["call_id"]: p for k, p in self.tape if k == "processor_call_response"}
        if len(responses) != len(started): raise ValueError("lookup_replay_incomplete_call_tape")
        position = 0
        def callback(request, external):
            nonlocal position
            if position >= len(started): raise ValueError("lookup_replay_extra_call")
            item = started[position]; position += 1
            if item["external"] is not external or canonical_json(item["request"]) != canonical_json(request):
                raise ValueError("lookup_replay_request_changed")
            response = responses[item["call_id"]]
            if response["external"] is not external: raise ValueError("lookup_replay_response_origin_changed")
            return deepcopy(response["response"])
        events = []
        first = next(iter(self.validated.values()))["state_id"]
        case_id = first.rsplit(":r", 1)[0]
        processor = LookupParameterProcessor(lambda r: callback(r, False), view_policy=self.view_policy,
            visible_binding_hashes=self.visible_binding_hashes,
            jev_decide=lambda r: callback(r, True), context_decide=lambda r: callback(r, True),
            count_tokens=self.count_tokens, case_id=case_id, record=lambda k, p: events.append((k, deepcopy(p))),
            max_outer_requests=32, max_local_calls=128, max_judge_calls=64, max_total_calls=128,
            max_output_tokens=4096, seed=self.requests[0].get("seed", 0), max_input_tokens=126976,
            max_model_len=131072, deadline_seconds=600, clock=lambda: 0.)
        for ordinal in sorted(self.requests):
            actual = processor.generate(deepcopy(self.requests[ordinal]))
            if canonical_json(actual["message"]) != canonical_json(self.responses[ordinal]["message"]):
                raise ValueError("lookup_replay_business_output_changed")
        if position != len(started): raise ValueError("lookup_replay_unused_call")
        for kind, p in events:
            if kind == "processor_parameter_fill_view":
                self.replayed_fill_views[p["state_id"], p["parameter"]] = p["view"]
        for name in ["processor_lookup_result", "processor_parameter_fill_view"]:
            if canonical_json([p for k,p in self.tape if k==name]) != canonical_json([p for k,p in events if k==name]):
                raise ValueError("lookup_replay_recovery_evidence_changed")

    def finalize(self, **kwargs):
        if self.view_policy in {"read", "read-ui", "read-direct"} and kwargs.get("scored"):
            try:
                self._replay()
            except Exception as exc:
                self.issues.append("lookup_replay_failed:" + str(exc))
        return super().finalize(**kwargs)
