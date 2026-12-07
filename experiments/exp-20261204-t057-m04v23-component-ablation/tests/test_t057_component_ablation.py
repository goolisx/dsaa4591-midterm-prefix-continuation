from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m04_v2_3_component_ablation_controller as ctrl
import t057_frozen_guard as guard


def tool(name, properties):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": properties}}}


def response(name):
    if name in ("ASK", "COMPLETE"):
        return {"message": {"content": name}}
    return {"message": {"tool_calls": [{"type": "function", "function": {
        "name": name, "arguments": '{"path":"example"}' if name == "read" else "{}",
    }}]}}


class Judge:
    def __init__(self, family, slug, action_probs):
        self.model_family = family
        self.model_slug = slug
        self.requests = []
        self.action_probs = action_probs

    def decide(self, req, *, capture_wire, context_meta):
        self.requests.append(req)
        if "exam1" in req.metadata["stage"]:
            probs = self.action_probs
        else:
            probs = {key: 1 / len(req.criteria) for key in req.criteria}
        return ctrl.DecisionResponse("ok", self.model_slug, self.model_family, max(probs, key=probs.get), probs, 1)


class ComponentTests(unittest.TestCase):
    def test_frozen_assets_and_manifests(self):
        verified = guard.verify_frozen_assets()
        self.assertEqual(len(verified), 15)
        self.assertEqual(verified["t037_tgate_manifest"], guard.TGATE_MANIFEST_SHA256)
        for load, sha in (
            (guard.load_verified_t043_jev_profile, guard.T043_JEV_CALIBRATION_SHA256),
            (guard.load_verified_t045_clef_profile, guard.T045_CLEF_CALIBRATION_SHA256),
            (guard.load_verified_4b_self_profile, guard.T050_SELF_CALIBRATION_SHA256),
        ):
            profile, actual = load()
            self.assertEqual(actual, sha)
            self.assertIn("mt_judge", profile["temperatures"])
        _, slots = guard.load_tgate_bfcl_manifest()
        gate = {slot["slot_id"] for slot in slots}
        dev = set(guard.load_verified_tdev_bfcl_66())
        self.assertEqual((len(gate), len(dev)), (600, 66))
        self.assertTrue(gate.isdisjoint(dev))
        self.assertTrue(set(map(guard.parse_bfcl_task_key, gate)).isdisjoint(map(guard.parse_bfcl_task_key, dev)))

    def step(self, variant, probs, samples, *, prefix="Jev", prior=False, parallel=True):
        arm = f"{prefix}-{variant}"
        if prefix == "4B":
            judge = Judge("vllm_method1a", "qwen3.5-4b", probs)
            controller = ctrl.Bo4SandboxController(
                mt_judge_client=judge, mt_calibration_profile=guard.load_verified_4b_self_profile()[0],
                capture_wire=True, slot_id="test", parallel_sampling=parallel,
            )
        else:
            if prefix == "Jev":
                judge = Judge("typesafe_jev", "jev-1.14.0", probs)
                profile, _ = guard.load_verified_t043_jev_profile()
            else:
                judge = Judge("clef", "cloudflare-clef-27b", probs)
                profile, _ = guard.load_verified_t045_clef_profile()
            controller = ctrl.M04V23ComponentAblationController(
                arm=arm, variant=variant, decision_client=judge, calibration_profile=profile,
                capture_wire=True, slot_id="test",
            )
        self.calls = {}
        self.messages = [{"role": "system", "content": "Use the tools."}, {"role": "user", "content": "Read a file."}]
        self.probes = []

        def executor(messages, tag, *, gen_idx, tool_choice_override):
            self.calls[gen_idx] = (tag, deepcopy(messages), tool_choice_override)
            return {**response(samples[gen_idx]), "_request_wire": {"messages": messages}}

        def probe(action):
            if variant in ("Clean-NoMT", "Clean-MT-NoSandbox"):
                raise AssertionError("sandbox invoked")
            sig = ctrl.canonical_action_signature(action, env="bfcl")
            self.probes.append(sig)
            return ctrl.SandboxProbeOutcome(False, "observed " + sig, False, sig)

        result = controller.run_step(
            env="bfcl", step_idx=1, tools=[tool("read", {"path": {"type": "string"}}), tool("pwd", {})],
            system_instructions="Use the tools.", messages=self.messages, allowed_actions=["read", "pwd"],
            action_descriptions={}, admissible_commands=None, executor_generate_fn=executor,
            sandbox_probe_fn=probe, turn_has_prior_tool_success=prior,
        )
        self.requests = judge.requests
        return result["trace"]

    def test_exam1_402_precedes_draft_failure(self):
        failure = ctrl.DecisionResponse("judge_error", "jev-1.14.0", "typesafe_jev", None, {}, 1, error="HTTP_402")
        with (patch.object(Judge, "decide", return_value=failure),
              patch(__name__ + ".response", side_effect=RuntimeError("draft failed")) as draft,
              self.assertRaises(ctrl.JudgeFatalAbort) as caught):
            self.step("Clean-NoMT", {}, ["pwd"])
        draft.assert_called_once_with("pwd")
        self.assertEqual(caught.exception.status, "judge_error")
        self.assertIn("HTTP_402", str(caught.exception))
        self.assertEqual([jc["level"] for jc in caught.exception.trace["judge_calls"]], ["action"])

    def test_guided_failure_keeps_exam1_trace(self):
        failure = RuntimeError("HTTP 400 context-length overflow")
        with (patch(__name__ + ".response", side_effect=[response("pwd"), failure]),
              self.assertRaises(RuntimeError) as caught):
            self.step("Clean-NoMT", {"read": 1}, ["pwd", "read"])
        self.assertIs(caught.exception, failure)
        calls = failure._partial_step_trace["judge_calls"]
        self.assertEqual([(c["level"], c["status"]) for c in calls], [("action", "ok")])

    def test_nomt(self):
        cases = [
            ({"read": 1}, ["pwd", "read"], "2-3_force__nomt_direct_commit"),
            ({"read": .5, "pwd": .5}, ["pwd"], "action_21_flat_pass_a0"),
            ({"ASK": .51, "pwd": .48, "read": .01}, ["COMPLETE"], "action_terminal_agree_pass_a0"),
            ({"read": 1}, ["read"], "action_agree_pass_a0"),
            ({"missing": 1}, ["pwd"], "action_non_allowed_elites_filtered_pass_a0"),
        ]
        for prefix in ("Jev", "Clef"):
            for probs, samples, route in cases:
                with self.subTest(prefix=prefix, route=route):
                    tr = self.step("Clean-NoMT", probs, samples, prefix=prefix)
                    self.assertEqual(tr["route_path"], route)
                    self.assertEqual(tr["sandbox_probes"], [])
                    self.assertEqual([c["level"] for c in tr["judge_calls"]], ["action"])
                    self.assertEqual(len(self.calls), len(samples))
                    if samples == ["COMPLETE"]:
                        self.assertEqual(tr["action_routing"]["active_elites"], ["ASK", "pwd"])
                    if len(samples) > 1:
                        self.assertEqual(tr["chosen_tool"], "read")
                        self.assertEqual(self.calls[1], ("nomt_top1", self.messages, {"type": "function", "function": {"name": "read"}}))

    def test_nosandbox(self):
        for prefix in ("Jev", "Clef"):
            tr = self.step("Clean-MT-NoSandbox", {"read": 1}, ["pwd", "read"], prefix=prefix)
            mt = self.requests[1]
            self.assertIn("### Candidate Actions for Current Step", mt.state_text)
            wire = mt.state_text + json.dumps(mt.criteria) + mt.instructions
            for token in ("Sandbox Status:", "Sandbox Public Observation:", "sandbox_status=", *ctrl.FORBIDDEN_MT_IDENTITY_TOKENS):
                self.assertNotIn(token.lower(), wire.lower())
            self.assertEqual(tr["sandbox_probes"], [])
            self.assertEqual(tr["chosen_tool"], "pwd")
            self.assertEqual(tr["mt_arbitrator"]["reason"], "mt_judge_tie_fallback_a0")

    def test_exposed(self):
        tr = self.step("v2.3-DraftExposed", {"read": 1}, ["pwd", "read"])
        self.assertIn("### Current 4B Draft (a_0)\nAction Type: TOOL_CALL\nTool Name: pwd", self.requests[0].state_text)
        self.assertNotIn("### Current 4B Draft", self.requests[1].state_text)
        self.assertEqual(len(tr["sandbox_probes"]), 2)

    def test_auto_channels(self):
        for target in ("read", "pwd", "ASK", "COMPLETE"):
            draft = "read" if target == "pwd" else "pwd"
            tr = self.step("v2.3-AutoToolChoice", {target: 1}, [draft, target])
            self.assertEqual(len(tr["regen_calls"]), 1)
            self.assertEqual(self.calls[0][1], self.messages)
            _, messages, tc = self.calls[1]
            self.assertIsNone(tc)
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("[Runtime Guidance]\nDirective: For this step, you MUST ", messages[0]["content"])
            self.assertEqual(messages[1:], self.messages[1:])
            self.assertEqual(tr["regen_calls"][0]["mode"], "auto_system_directive")
            self.assertIs(tr["regen_calls"][0]["synthesized_empty_direct"], False)
        tr = self.step("v2.3-AutoToolChoice", {"ASK": .51, "pwd": .48, "read": .01}, ["COMPLETE"], prior=True)
        self.assertEqual(tr["filtered_post_gt_zero_arg_elites"], ["pwd"])
        self.assertEqual(tr["regen_calls"], [])

    def test_probe_stop_outer_query_limit(self):
        class ProbeStop(RuntimeError):
            pass

        self.assertTrue(guard.is_terminal_model_contract_error(ProbeStop("outer_query_limit")))

    def test_argmax(self):
        for probs in [
            {"read": .5, "pwd": .5},
            {"read": .34, "pwd": .33, "ASK": .32, "COMPLETE": .01},
        ]:
            tr = self.step("v2.3-ArgmaxNoCliff", probs, ["pwd", "read"])
            self.assertEqual(tr["action_routing"]["mode"], "argmax_nocliff")
            self.assertNotIn("m_star", tr["action_routing"])
            self.assertNotIn("regime", tr["action_routing"])
            self.assertEqual([rc["target"] for rc in tr["regen_calls"]], ["read"])
            self.assertEqual(len(self.probes), 2)
            self.assertEqual(len(self.requests[1].criteria), 2)

    def test_bo4(self):
        for parallel in (False, True):
            for samples in (["pwd"] * 4, ["pwd", "read", "pwd", "ASK"]):
                tr = self.step("Bo4-Sandbox", {}, samples, prefix="4B", parallel=parallel)
                self.assertEqual(sorted(self.calls), list(range(4)))
                for idx, (tag, messages, tc) in self.calls.items():
                    self.assertEqual(tag, "draft_a0" if idx == 0 else f"bok_sample_{idx}")
                    self.assertEqual(messages, self.messages)
                    self.assertIsNone(tc)
                self.assertEqual(len(tr["regen_calls"]), 3)
                if len(set(samples)) == 1:
                    self.assertEqual(tr["route_path"], "bo4_all_converged_pass_a0")
                    self.assertEqual(self.probes, [])
                    self.assertEqual(self.requests, [])
                else:
                    self.assertEqual(len(self.probes), 3)
                    self.assertEqual(len(tr["judge_calls"]), 1)
                    call = tr["judge_calls"][0]
                    self.assertEqual((call["level"], call["model_family"], call["temperature"]), ("mt_judge", "vllm_method1a", 2.0351))
                    for sig in self.probes:
                        self.assertIn("Sandbox Public Observation:\nobserved " + sig, self.requests[0].state_text)
                    self.assertEqual(tr["chosen_tool"], "pwd")
                    self.assertEqual(tr["mt_arbitrator"]["type"], "Self-Method1A-Bo4-MT-Judge")
