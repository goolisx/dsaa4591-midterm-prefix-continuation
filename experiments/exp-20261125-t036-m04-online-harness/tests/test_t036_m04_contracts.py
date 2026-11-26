"""Deterministic unit tests for T-036 M04 Online Harness contracts (S1.5/S2.5 invariants).

Runnable anywhere in pure Python stdlib with `python3 -B -O -m unittest discover`.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from typing import Any

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from calibrate_m04_thresholds import compute_m_star, route_action_state, scale_probs_temp
from decision_client import (
    BaseDecisionClient,
    DecisionRequest,
    DecisionResponse,
    ReservedTypeSafeJevAdapter,
    build_native_model_payload,
    validate_non_bare_criteria,
)
from m04_core import (
    M04HarnessController,
    SandboxProbeOutcome,
    append_ephemeral_system_guidance,
    build_action_advisory_guidance,
    build_action_directive_guidance,
    build_param_advisory_guidance,
    build_param_directive_guidance,
    canonical_action_signature,
    score_and_select_mt_obj,
    try_empty_param_direct_response,
)


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search files by query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keyword"},
                    "limit": {"type": "integer", "description": "Max hits"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pwd",
            "description": "Print working directory.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_file",
            "description": "Open a file by path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

SAMPLE_PROFILE = {
    "temperatures": {"action": 1.0, "l1": 1.0, "param": 1.0, "mt_judge": 1.0},
    "action_routing": {
        "tau_abs_top1": 0.85,
        "tau_abs_gap": 0.50,
        "tau_mass": 0.55,
        "tau_cliff": 0.12,
        "m_max_default": 3,
    },
    "l1_and_param_routing": {
        "tau_l1_cliff": 0.10,
        "tau_abs_top1_l1": 0.70,
        "tau_abs_gap_l1": 0.40,
        "tau_param_cliff": 0.15,
        "tau_abs_top1_param": 0.75,
        "tau_abs_gap_param": 0.50,
    },
}


class ScriptedDecisionClient(BaseDecisionClient):
    model_slug = "cloudflare-clef-27b"
    model_family = "clef"

    def __init__(self, responses: list[dict[str, float] | None]) -> None:
        self._responses = list(responses)
        self.requests: list[DecisionRequest] = []

    def decide(self, req: DecisionRequest, *, capture_wire: bool = False) -> DecisionResponse:
        req.validate()
        self.requests.append(req)
        probs = self._responses.pop(0)
        if probs is None:
            return DecisionResponse(
                status="error",
                model_slug=self.model_slug,
                model_family=self.model_family,
                choice=None,
                probabilities={},
                latency_ms=1.0,
                error="simulated_error",
            )
        choice = max(req.criteria.keys(), key=lambda k: probs[k])
        return DecisionResponse(
            status="ok",
            model_slug=self.model_slug,
            model_family=self.model_family,
            choice=choice,
            probabilities=probs,
            latency_ms=1.0,
        )


def _tool_resp(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"tc_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            ],
        }
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": text}}


class TestT036M04Contracts(unittest.TestCase):
    def test_01_per_model_native_payload_and_bare_id_guard(self) -> None:
        with self.assertRaises(ValueError):
            validate_non_bare_criteria({"option_1": "desc1", "option_2": "desc2"})
        with self.assertRaises(ValueError):
            validate_non_bare_criteria({"A": "desc1", "B": "desc2"})

        req = DecisionRequest(
            state_text="### System Instructions\nDemo",
            instructions="Choose next action.",
            criteria={"branch_a0": "Keep draft", "branch_dir_1": "Force tool"},
        )
        p_clef = build_native_model_payload("clef", req)
        p_pplx = build_native_model_payload("pplx", req)
        p_tc = build_native_model_payload("torchcast", req)
        p_jev = build_native_model_payload("typesafe_jev", req)
        self.assertEqual(p_clef["native_format_version"], "cloudflare_clef_joint_schema_v1")
        self.assertEqual(p_pplx["native_format_version"], "pplx_decider_separate_v1.3")
        self.assertEqual(p_tc["native_format_version"], "torchcast_gemma4_v1")
        self.assertEqual(p_jev["native_format_version"], "typesafe_systemone_jev_1.14.0")
        with self.assertRaises(RuntimeError):
            ReservedTypeSafeJevAdapter().decide(req)

    def test_02_m04_three_state_mutually_exclusive_routing(self) -> None:
        # 2-3 sharp peak
        r23 = route_action_state(
            {"a": 0.91, "b": 0.05, "c": 0.02, "d": 0.02},
            tau_abs_top1=0.85, tau_abs_gap=0.50, tau_mass=0.55, tau_cliff=0.12, m_max=3,
        )
        self.assertEqual(r23["regime"], "2-3_force")

        # 2-1 flat tail (m*=0)
        r21 = route_action_state(
            {"a": 0.22, "b": 0.20, "c": 0.19, "d": 0.18, "e": 0.11, "f": 0.10},
            tau_abs_top1=0.85, tau_abs_gap=0.50, tau_mass=0.55, tau_cliff=0.12, m_max=3,
        )
        self.assertEqual(r21["regime"], "2-1_pass")
        self.assertEqual(r21["m_star"], 0)

        # 2-2 m*=1 (single peak but uncertain -> hard+soft)
        r22_m1 = route_action_state(
            {"a": 0.56, "b": 0.12, "c": 0.11, "d": 0.11, "e": 0.10},
            tau_abs_top1=0.85, tau_abs_gap=0.50, tau_mass=0.55, tau_cliff=0.12, m_max=3,
        )
        self.assertEqual(r22_m1["regime"], "2-2_mt_m1_hard_soft")
        self.assertEqual(r22_m1["m_star"], 1)

        # 2-2 m*>1 (2-elite plateau -> all-elite forced)
        r22_m2 = route_action_state(
            {"a": 0.46, "b": 0.44, "c": 0.05, "d": 0.03, "e": 0.02},
            tau_abs_top1=0.85, tau_abs_gap=0.50, tau_mass=0.55, tau_cliff=0.12, m_max=3,
        )
        self.assertEqual(r22_m2["regime"], "2-2_mt_multi_elite")
        self.assertEqual(r22_m2["m_star"], 2)
        self.assertEqual(r22_m2["elites"], ["a", "b"])

        # Staircase 0.60, 0.31, 0.04, 0.03, 0.02 -> last valid cliff is m*=2 (NOT 1!)
        r_stair = route_action_state(
            {"a": 0.60, "b": 0.31, "c": 0.04, "d": 0.03, "e": 0.02},
            tau_abs_top1=0.85, tau_abs_gap=0.50, tau_mass=0.55, tau_cliff=0.12, m_max=3,
        )
        self.assertEqual(r_stair["regime"], "2-2_mt_multi_elite")
        self.assertEqual(r_stair["m_star"], 2)
        self.assertEqual(r_stair["elites"], ["a", "b"])

    def test_03_p2_param_error_never_enters_microtree(self) -> None:
        # Draft has missing required `query` and extraneous `bogus` param!
        msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Find readme"}]
        orig_msgs = deepcopy(msgs)
        client = ScriptedDecisionClient(
            [
                # L1 -> PARAM_ERROR (confident 2-3)
                {"PASS": 0.05, "PARAM_ERROR": 0.90, "ACTION_ERROR": 0.05},
                # L2A slot 1: query (<MISSING>) -> MISSING (confident)
                {"OK": 0.02, "VALUE_WRONG": 0.03, "MISSING": 0.93, "EXTRANEOUS": 0.02},
                # L2A slot 2: limit (<MISSING>, optional) -> OK
                {"OK": 0.90, "VALUE_WRONG": 0.04, "MISSING": 0.04, "EXTRANEOUS": 0.02},
                # L2A slot 3: bogus (<NOT_IN_SCHEMA>) -> EXTRANEOUS (confident)
                {"OK": 0.02, "VALUE_WRONG": 0.03, "MISSING": 0.02, "EXTRANEOUS": 0.93},
            ]
        )
        probe_called = False

        def _exec_gen(req_msgs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
            if tag == "draft_a0":
                return _tool_resp("search_files", {"bogus": 123})
            self.assertEqual(tag, "p2_param_directive")
            # Ephemeral guidance appended strictly at end of system message, not as fake user message!
            self.assertEqual(len(req_msgs), 2)
            self.assertIn("[Runtime Guidance]", req_msgs[0]["content"])
            self.assertIn("`query`: MISSING", req_msgs[0]["content"])
            self.assertIn("`bogus`: EXTRANEOUS", req_msgs[0]["content"])
            return _tool_resp("search_files", {"query": "readme"})

        def _probe(_act: dict[str, Any]) -> SandboxProbeOutcome:
            nonlocal probe_called
            probe_called = True
            raise AssertionError("P2 PARAM_ERROR must NEVER invoke 2-2 sandbox microtree!")

        ctrl = M04HarnessController(arm="A1+MT-Judge", decision_client=client, calibration_profile=SAMPLE_PROFILE)
        out = ctrl.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=_exec_gen,
            sandbox_probe_fn=_probe,
        )
        self.assertFalse(probe_called)
        self.assertEqual(msgs, orig_msgs)  # Persistent messages NEVER mutated!
        self.assertEqual(out["trace"]["route_path"], "a1_l2a_p2_23_directive")
        self.assertEqual(out["chosen_action"]["arguments"], {"query": "readme"})
        # Verify ordered union slot inspection: query, limit, bogus
        self.assertEqual(len(client.requests), 4)
        self.assertIn("<NOT_IN_SCHEMA>", client.requests[3].instructions)

    def test_04_action_22_m1_hard_soft_and_mt_judge_vs_mt_obj_and_nomt_orthogonality(self) -> None:
        msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Read /tmp/a"}]

        def _run_arm(arm: str) -> dict[str, Any]:
            responses: list[dict[str, float] | None] = []
            if arm != "A2+MT-Judge":
                responses.append({"PASS": 0.10, "PARAM_ERROR": 0.10, "ACTION_ERROR": 0.80})
            # Action menu: open_file is single uncertain elite (m*=1 -> hard+soft!)
            responses.append({"search_files": 0.10, "pwd": 0.10, "open_file": 0.56, "COMPLETE": 0.12, "ASK": 0.12})
            if arm in ("A1+MT-Judge", "A2+MT-Judge"):
                responses.append({"branch_a0": 0.10, "branch_adv_1": 0.85, "branch_dir_1": 0.05})
            client = ScriptedDecisionClient(responses)
            regen_tags: list[str] = []

            def _exec(req_msgs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
                regen_tags.append(tag)
                if tag == "draft_a0":
                    return _tool_resp("search_files", {"query": "a"})
                if tag == "mt_adv_1":
                    return _tool_resp("open_file", {"path": "/tmp/a"})
                return _tool_resp("open_file", {"path": "/tmp/b"})

            def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
                sig = canonical_action_signature(act, env="bfcl")
                if act.get("tool_name") == "search_files":
                    return SandboxProbeOutcome(had_error=True, obs_text="Error: bad query", won=False, action_sig=sig)
                if act.get("arguments", {}).get("path") == "/tmp/a":
                    return SandboxProbeOutcome(had_error=False, obs_text="Contents of /tmp/a: hello", won=False, action_sig=sig)
                return SandboxProbeOutcome(had_error=True, obs_text="FileNotFoundError: /tmp/b", won=False, action_sig=sig)

            ctrl = M04HarnessController(arm=arm, decision_client=client, calibration_profile=SAMPLE_PROFILE)
            res = ctrl.run_step(
                env="bfcl",
                system_instructions="Sys.",
                tools=SAMPLE_TOOLS,
                messages=msgs,
                allowed_actions=["search_files", "pwd", "open_file"],
                action_descriptions={},
                admissible_commands=None,
                executor_generate_fn=_exec,
                sandbox_probe_fn=_probe,
            )
            res["_regen_tags"] = regen_tags
            return res

        r_j = _run_arm("A1+MT-Judge")
        r_o = _run_arm("A1+MT-Obj")
        r_a2 = _run_arm("A2+MT-Judge")
        r_nm = _run_arm("A1-NoMT")

        self.assertEqual(r_j["_regen_tags"], ["draft_a0", "mt_adv_1", "mt_dir_1"])
        self.assertEqual(r_j["chosen_action"]["arguments"]["path"], "/tmp/a")
        self.assertEqual(r_o["chosen_action"]["arguments"]["path"], "/tmp/a")
        self.assertEqual(r_a2["chosen_action"]["arguments"]["path"], "/tmp/a")
        # A2 skips L1 so 2 judge calls (Action + MT-Judge) vs A1's 3 (L1 + Action + MT-Judge)
        self.assertEqual(len(r_j["trace"]["judge_calls"]), 3)
        self.assertEqual(len(r_a2["trace"]["judge_calls"]), 2)
        # A1-NoMT skips microtree cleanly and keeps a_0
        self.assertEqual(r_nm["_regen_tags"], ["draft_a0"])
        self.assertEqual(r_nm["chosen_action"]["tool_name"], "search_files")
        self.assertEqual(len(r_nm["trace"]["sandbox_probes"]), 0)

    def test_05_action_22_multi_elite_all_force_and_empty_param_direct(self) -> None:
        msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Check dir or open"}]
        client = ScriptedDecisionClient(
            [
                {"PASS": 0.05, "PARAM_ERROR": 0.05, "ACTION_ERROR": 0.90},
                # 2-elite plateau: pwd (0-param!) and open_file
                {"search_files": 0.04, "pwd": 0.46, "open_file": 0.44, "COMPLETE": 0.03, "ASK": 0.03},
                {"branch_a0": 0.10, "branch_dir_1": 0.70, "branch_dir_2": 0.20},
            ]
        )
        llm_tags: list[str] = []

        def _exec(_msgs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
            llm_tags.append(tag)
            if tag == "draft_a0":
                return _tool_resp("search_files", {"query": "x"})
            return _tool_resp("open_file", {"path": "/a"})

        def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
            return SandboxProbeOutcome(
                had_error=False,
                obs_text=f"ran {act.get('tool_name')}",
                won=False,
                action_sig=canonical_action_signature(act, env="bfcl"),
            )

        ctrl = M04HarnessController(arm="A1+MT-Judge", decision_client=client, calibration_profile=SAMPLE_PROFILE)
        out = ctrl.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=_exec,
            sandbox_probe_fn=_probe,
        )
        # pwd has 0 params -> emitted via selected-empty-direct-v1 without an LLM call!
        self.assertEqual(llm_tags, ["draft_a0", "mt_dir_2"])
        self.assertEqual(out["chosen_action"]["tool_name"], "pwd")
        empty_resp = try_empty_param_direct_response("pwd", SAMPLE_TOOLS)
        self.assertIsNotNone(empty_resp)
        assert empty_resp is not None
        self.assertIn("usage", empty_resp)
        self.assertEqual(empty_resp["usage"]["prompt_tokens"], 0)
        self.assertIsNone(try_empty_param_direct_response("open_file", SAMPLE_TOOLS))

    def test_06_mt_obj_won_priority_and_tie_fallback_a0(self) -> None:
        # Case 1: ALFWorld public won=True wins immediately over a_0
        brs_win = [
            {
                "branch_id": "branch_a0",
                "consensus_count": 1,
                "probe": SandboxProbeOutcome(False, "Nothing happens.", False, "sig0"),
            },
            {
                "branch_id": "branch_dir_1",
                "consensus_count": 1,
                "probe": SandboxProbeOutcome(False, "You put the mug on desk 1. Task status: WON", True, "sig1"),
            },
        ]
        res_win = score_and_select_mt_obj(brs_win, n_raw_branches=2, history_obs_texts=[], history_action_obs_map={})
        self.assertEqual(res_win["chosen_branch_id"], "branch_dir_1")
        self.assertEqual(res_win["reason"], "mt_obj_public_won")

        # Case 2: 3 divergent error-free branches with identical novelty -> cautious fallback to a_0!
        brs_div = [
            {"branch_id": "branch_a0", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "obs alpha", False, "s0")},
            {"branch_id": "branch_adv_1", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "obs beta", False, "s1")},
            {"branch_id": "branch_dir_1", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "obs gamma", False, "s2")},
        ]
        res_div = score_and_select_mt_obj(brs_div, n_raw_branches=3, history_obs_texts=[], history_action_obs_map={})
        self.assertEqual(res_div["chosen_branch_id"], "branch_a0")
        self.assertEqual(res_div["reason"], "mt_obj_tie_or_divergent_fallback_a0")

    def test_07_ephemeral_system_guidance_never_mutates_and_matches_s15_text(self) -> None:
        orig = [{"role": "system", "content": "Base sys"}, {"role": "user", "content": "Hi"}]
        g_adv = build_action_advisory_guidance("COMPLETE", env="bfcl")
        g_dir = build_action_directive_guidance("ASK", env="toolsandbox")
        g_p_adv = build_param_advisory_guidance("search_files", [{"param_name": "query", "reason": "VALUE_WRONG"}])
        g_p_dir = build_param_directive_guidance("search_files", [{"param_name": "query", "reason": "MISSING"}])
        self.assertIn("answering the user directly to report task completion", g_adv)
        self.assertIn("ask the user directly for the missing required information", g_dir)
        self.assertIn("`query`: VALUE_WRONG", g_p_adv)
        self.assertIn("`query`: MISSING", g_p_dir)
        out = append_ephemeral_system_guidance(orig, g_adv)
        self.assertEqual(orig[0]["content"], "Base sys")
        self.assertTrue(out[0]["content"].endswith(g_adv))

    def test_08_calibrated_profiles_zero_tgate_and_inequalities(self) -> None:
        cal_path = EXP_DIR / "calibrated_routing_profiles.json"
        if not cal_path.is_file():
            self.skipTest("calibrated_routing_profiles.json not yet generated")
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        self.assertEqual(cal["source_t_gate_overlap_count"], 0)
        self.assertTrue(cal["temperature_scaling_enabled"])
        for slug in ("cloudflare-clef-27b", "pplx-decider-flash-v1.3", "torchcast-decision-31b"):
            ar = cal["models"][slug]["action_routing"]
            self.assertGreaterEqual(ar["tau_abs_top1"], ar["tau_mass"])
            self.assertGreaterEqual(ar["tau_abs_gap"], ar["tau_cliff"])
            # Temperature scaling must preserve simplex sum = 1
            scaled = scale_probs_temp({"a": 0.7, "b": 0.2, "c": 0.1}, cal["models"][slug]["temperatures"]["action"])
            self.assertAlmostEqual(sum(scaled.values()), 1.0, places=6)

    def test_09_direct_message_symmetric_routing_and_judge_tie_or_error_fallbacks(self) -> None:
        # 1) Direct message draft -> A1 L1 simplifies to 2-way {PASS, ACTION_ERROR}, and ASK/COMPLETE routes symmetrically!
        msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Delete file X?"}]
        client = ScriptedDecisionClient(
            [
                {"PASS": 0.05, "ACTION_ERROR": 0.95},
                {"search_files": 0.02, "pwd": 0.02, "open_file": 0.02, "COMPLETE": 0.02, "ASK": 0.92},
            ]
        )
        ctrl = M04HarnessController(arm="A1+MT-Judge", decision_client=client, calibration_profile=SAMPLE_PROFILE)
        out = ctrl.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=lambda _m, tag: _text_resp("Done!" if tag == "draft_a0" else "Please confirm deletion of X?"),
            sandbox_probe_fn=lambda _a: SandboxProbeOutcome(False, "", False, "s"),
        )
        self.assertEqual(set(client.requests[0].criteria.keys()), {"PASS", "ACTION_ERROR"})
        self.assertEqual(out["trace"]["route_path"], "action_23_direct_force")
        self.assertIn("Please confirm", out["chosen_action"]["content"])

        # 2) MT-Judge tie (<1e-6) falls back strictly to a_0!
        client_tie = ScriptedDecisionClient(
            [
                {"PASS": 0.10, "PARAM_ERROR": 0.10, "ACTION_ERROR": 0.80},
                {"search_files": 0.10, "pwd": 0.10, "open_file": 0.56, "COMPLETE": 0.12, "ASK": 0.12},
                {"branch_a0": 0.20, "branch_adv_1": 0.40, "branch_dir_1": 0.40},
            ]
        )
        ctrl_tie = M04HarnessController(arm="A1+MT-Judge", decision_client=client_tie, calibration_profile=SAMPLE_PROFILE)
        out_tie = ctrl_tie.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=lambda _m, tag: (
                _tool_resp("search_files", {"query": "x"})
                if tag == "draft_a0"
                else (_tool_resp("open_file", {"path": "/a"}) if tag == "mt_adv_1" else _tool_resp("open_file", {"path": "/b"}))
            ),
            sandbox_probe_fn=lambda act: SandboxProbeOutcome(False, "ok", False, canonical_action_signature(act, env="bfcl")),
        )
        self.assertEqual(out_tie["trace"]["mt_arbitrator"]["reason"], "mt_judge_tie_fallback_a0")
        self.assertEqual(out_tie["chosen_action"]["tool_name"], "search_files")

        # 3) Judge error falls back strictly to a_0!
        client_err = ScriptedDecisionClient([None])
        ctrl_err = M04HarnessController(arm="A1+MT-Judge", decision_client=client_err, calibration_profile=SAMPLE_PROFILE)
        out_err = ctrl_err.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=lambda _m, _t: _tool_resp("search_files", {"query": "x"}),
            sandbox_probe_fn=lambda _a: SandboxProbeOutcome(False, "", False, "s"),
        )
        self.assertEqual(out_err["trace"]["route_path"], "a1_l1_error_fallback_a0")
        self.assertEqual(out_err["chosen_action"]["tool_name"], "search_files")

    def test_10_tdev_manifest_zero_tgate_overlap(self) -> None:
        from run_m04_tdev import SPLIT_MANIFEST_PATH, build_tdev_task_list

        if not SPLIT_MANIFEST_PATH.is_file():
            self.skipTest("m05_split_manifest.json not available")
        m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        full = build_tdev_task_list("full_tdev", ["bfcl", "alfworld", "toolsandbox"])
        bf = [t["unit_id"] for t in full if t["env"] == "bfcl"]
        alf = [t["unit_id"] for t in full if t["env"] == "alfworld"]
        ts = [t["unit_id"] for t in full if t["env"] == "toolsandbox"]
        self.assertEqual((len(bf), len(alf), len(ts)), (66, 24, 12))
        # Verify zero overlap with sealed T_gate sets
        gate_alf_hashes = set(m["environments"]["alfworld"]["gate_gamefile_sha256_by_trial"].values())
        dev_alf_hashes = {m["environments"]["alfworld"]["dev_gamefile_sha256_by_trial"][t] for t in alf}
        self.assertEqual(len(gate_alf_hashes & dev_alf_hashes), 0)
        gate_ts_fams = set(m["environments"]["toolsandbox_mtc"]["t_gate_families_15"])
        for p in ts:
            for fam in gate_ts_fams:
                self.assertNotIn(fam, p)

    def test_11_analyzer_mcnemar_and_paired_rescue_harm(self) -> None:
        from analyze_t036_results import analyze_arm_slots, exact_mcnemar_two_sided_p

        # Exact binomial two-sided McNemar: b=10, c=0 -> 2 * (0.5**10) = 1/512
        self.assertAlmostEqual(exact_mcnemar_two_sided_p(10, 0), 2.0 / 1024.0, places=8)
        self.assertEqual(exact_mcnemar_two_sided_p(0, 0), 1.0)

        n0 = {
            ("bfcl", "s1"): {"env": "bfcl", "slot_id": "s1", "status": "ok", "scored": True, "task_success": False},
            ("alfworld", "a1"): {"env": "alfworld", "slot_id": "a1", "status": "ok", "scored": True, "task_success": True},
        }
        arm_rows = [
            {"env": "bfcl", "slot_id": "s1", "status": "ok", "scored": True, "task_success": True, "steps": 5, "interventions": 1, "judge_calls_total": 4, "sandbox_probes_total": 2, "timing": {"wall_sec": 10.0}, "step_traces": []},
            {"env": "alfworld", "slot_id": "a1", "status": "ok", "scored": True, "task_success": True, "steps": 4, "interventions": 0, "judge_calls_total": 4, "sandbox_probes_total": 0, "timing": {"wall_sec": 8.0}, "step_traces": []},
        ]
        st = analyze_arm_slots(arm_rows, n0)
        self.assertEqual(st["paired_vs_n0"]["rescued"], 1)
        self.assertEqual(st["paired_vs_n0"]["harmed"], 0)
        self.assertAlmostEqual(st["macro_3env_success_rate"], 1.0)

    def test_12_s3_r1_fixes_l2a_error_alf_multicall_mtobj_spread_and_provenance(self) -> None:
        from m04_core import extract_draft_action_from_response, extract_history_obs_and_action_map
        from run_m04_tdev import summarize_results

        # FIX #2: Single failed L2A slot falls back immediately to a_0 (even if another slot was VALUE_WRONG)
        msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Find readme"}]
        client = ScriptedDecisionClient(
            [
                {"PASS": 0.05, "PARAM_ERROR": 0.90, "ACTION_ERROR": 0.05},
                {"OK": 0.02, "VALUE_WRONG": 0.93, "MISSING": 0.03, "EXTRANEOUS": 0.02},
                None,  # Second slot fails!
            ]
        )
        ctrl = M04HarnessController(arm="A1+MT-Judge", decision_client=client, calibration_profile=SAMPLE_PROFILE)
        out = ctrl.run_step(
            env="bfcl",
            system_instructions="Sys.",
            tools=SAMPLE_TOOLS,
            messages=msgs,
            allowed_actions=["search_files", "pwd", "open_file"],
            action_descriptions={},
            admissible_commands=None,
            executor_generate_fn=lambda _m, _t: _tool_resp("search_files", {"query": "bad"}),
            sandbox_probe_fn=lambda _a: SandboxProbeOutcome(False, "", False, "s"),
        )
        self.assertEqual(out["trace"]["route_path"], "a1_l2a_slot_error_fallback_a0")
        self.assertEqual(len(out["trace"]["regen_calls"]), 0)

        # FIX #4a: MT-Obj divergence spread evaluated across full eligible set [0.50, 0.64, 0.00]
        # Construct history ["alpha beta"] so novelties are: direct=0.50, alt1(partial overlap)~0.67, alt2(exact match)=0.00
        brs = [
            {"branch_id": "branch_a0", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "reply", False, "s0", is_direct_reply=True)},
            {"branch_id": "branch_adv_1", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "alpha gamma delta", False, "s1", is_direct_reply=False)},
            {"branch_id": "branch_dir_1", "consensus_count": 1, "probe": SandboxProbeOutcome(False, "alpha beta", False, "s2", is_direct_reply=False)},
        ]
        res_obj = score_and_select_mt_obj(brs, n_raw_branches=3, history_obs_texts=["alpha beta"], history_action_obs_map={})
        self.assertEqual(res_obj["chosen_branch_id"], "branch_adv_1")
        self.assertEqual(res_obj["reason"], "mt_obj_cautious_switch")

        # FIX #4b: tool_call_id pairs multi-call returns accurately and keeps latest return
        multi_msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "pwd", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "open_file", "arguments": '{"path":"/x"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "file_x_v1"},
            {"role": "tool", "tool_call_id": "c1", "content": "/home"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "open_file", "arguments": '{"path":"/x"}'}}],
            },
            {"role": "tool", "tool_call_id": "c3", "content": "file_x_v2"},
        ]
        _, hmap = extract_history_obs_and_action_map(multi_msgs, env="bfcl")
        sig_pwd = canonical_action_signature({"kind": "tool_call", "tool_name": "pwd", "arguments": {}}, env="bfcl")
        sig_open = canonical_action_signature({"kind": "tool_call", "tool_name": "open_file", "arguments": {"path": "/x"}}, env="bfcl")
        self.assertEqual(hmap[sig_pwd], "/home")
        self.assertEqual(hmap[sig_open], "file_x_v2")

        # FIX #5: ALFWorld multi-call branches with same 1st command & different 2nd command do NOT collide!
        r1 = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "go_to", "arguments": '{"r":"desk 1"}'}},
                    {"id": "b", "type": "function", "function": {"name": "take", "arguments": '{"o":"mug 1"}'}},
                ],
            }
        }
        r2 = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "go_to", "arguments": '{"r":"desk 1"}'}},
                    {"id": "b", "type": "function", "function": {"name": "take", "arguments": '{"o":"pen 1"}'}},
                ],
            }
        }
        renderer = lambda n, a: f"{n} {list(a.values())[0]}"
        a1 = extract_draft_action_from_response(r1, env="alfworld", alfworld_cmd_renderer=renderer)
        a2 = extract_draft_action_from_response(r2, env="alfworld", alfworld_cmd_renderer=renderer)
        self.assertNotEqual(canonical_action_signature(a1, env="alfworld"), canonical_action_signature(a2, env="alfworld"))

        # FIX #9: summarize_results exposes scored_coverage, itt_success_rate, and incomplete flag
        summ = summarize_results(
            [
                {"env": "bfcl", "arm": "N0", "slot_id": "s1", "status": "ok", "scored": True, "task_success": True, "timing": {"wall_sec": 5.0}},
                {"env": "alfworld", "arm": "N0", "slot_id": "a1", "status": "error", "scored": False, "task_success": False, "timing": {"wall_sec": 5.0}},
            ],
            wall_sec=5.0,
            concurrency=2,
        )
        self.assertFalse(summ["complete"])
        self.assertAlmostEqual(summ["scored_coverage"], 0.5)
        self.assertIsNone(summ["by_arm"]["N0"]["macro_env_success_rate"])
        self.assertAlmostEqual(summ["by_arm"]["N0"]["itt_success_rate"], 0.5)

    def test_13_r2_regression_guards(self) -> None:
        # 1) BFCL error detector recognizes single-quoted Python dict reprs from exec_rest
        from m04_core import extract_history_obs_and_action_map
        from run_bfcl_episode import has_tool_error_str
        self.assertTrue(has_tool_error_str("{'error': 'bad input'}"))
        self.assertTrue(has_tool_error_str('{"error": "bad input"}'))
        self.assertFalse(has_tool_error_str("{'status': 'ok', 'files': ['a.txt']}"))

        # 2) ALFWorld multi-command assistant turn records full turn_sig in history map for repeat penalty
        renderer = lambda n, a: f"{n} {list(a.values())[0]}"
        alf_msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "go_to", "arguments": '{"r":"desk 1"}'}},
                    {"id": "t2", "type": "function", "function": {"name": "take", "arguments": '{"o":"mug 1"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": '{"feedback": "On desk 1 you see a mug 1.", "won": false}'},
            {"role": "tool", "tool_call_id": "t2", "content": '{"feedback": "You pick up mug 1.", "won": false}'},
        ]
        _, alf_hmap = extract_history_obs_and_action_map(alf_msgs, env="alfworld", alfworld_cmd_renderer=renderer)
        turn_sig = canonical_action_signature(
            {"kind": "tool_call", "tool_name": "go_to", "command_sequence": ["go_to desk 1", "take mug 1"]},
            env="alfworld",
        )
        self.assertIn(turn_sig, alf_hmap)
        self.assertEqual(alf_hmap[turn_sig], "On desk 1 you see a mug 1.\n\nYou pick up mug 1.")

        # 3) Calibration profile uses pure OOF fitting or strict abstention (1.01) when unqualified
        cal = json.loads((EXP_DIR / "calibrated_routing_profiles.json").read_text(encoding="utf-8"))
        pplx_l1 = cal["models"]["pplx-decider-flash-v1.3"]["l1_and_param_routing"]
        pplx_diag = cal["models"]["pplx-decider-flash-v1.3"]["diagnostics"]["l1_and_param"]["l1_23_fitted"]
        if not pplx_diag["qualified"]:
            self.assertGreater(pplx_l1["tau_abs_top1_l1"], 1.0)
            self.assertGreater(pplx_l1["tau_abs_gap_l1"], 1.0)


if __name__ == "__main__":
    unittest.main()
