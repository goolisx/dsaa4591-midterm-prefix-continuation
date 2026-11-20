"""Offline unit tests for TurnAffordanceProjector interface and zero benchmark hardcoding."""

from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest import mock

from benchmark_probe import affordance_projector as ap
from benchmark_probe import alfworld_direct as alf
from benchmark_probe.on_demand import digest, public_state
from benchmark_probe.recent_result_view import prepare_recent_view
from benchmark_probe.stepwise import JUDGE_INSTRUCTION, build_judge_payload, rf_candidates
from benchmark_probe.typesafe_direct import DirectError, sha as ts_sha
from fyp_pilot.protocol import canonical_json


class TestTurnAffordanceProjector(unittest.TestCase):
    def _sample_enumerated_request(self, *, admissible_commands: list[str], won: bool = False) -> dict:
        return {
            "messages": [
                {"role": "system", "content": "Complete the task."},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "feedback": "You see a mug 1 and a countertop 1.",
                            "admissible_commands": admissible_commands,
                            "won": won,
                        }
                    ),
                },
            ],
            "tools": list(alf.TOOLS),
            "seed": 0,
        }

    def test_1_zero_benchmark_branches_in_core_module(self):
        from benchmark_probe import hd_spectree_v21_core as core

        forbidden_tokens = ("alfworld", "bfcl", "toolsandbox", "tau_bench", "taubench", "scienceworld", "appworld", "webarena", "game.tw-pddl")
        for mod in (ap, core):
            src_path = Path(mod.__file__)
            source_text = src_path.read_text(encoding="utf-8")
            tree = ast.parse(source_text)
            lower_text = source_text.lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok, lower_text, f"Forbidden benchmark-specific token {tok!r} in {src_path.name}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn("benchmark", node.id.lower())
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn("benchmark", node.attr.lower())

    def test_2_enumerated_projector_choice_space_termination_and_feasibility(self):
        proj = ap.EnumeratedAffordanceProjector(
            command_builder=alf.command_for,
            action_templates=alf.ACTIONS,
        )
        req = self._sample_enumerated_request(
            admissible_commands=[
                "go to countertop 1",
                "take mug 1 from countertop 1",
                "look",
            ],
            won=False,
        )
        state = public_state(req, "case_enum", 1, source_format_policy="preserve-v1")

        # H-A2: only active tool families retained (go_to, take, look), not all 16
        cands = proj.project_choice_space(state)
        names = [c["tool_name"] for c in cands]
        self.assertEqual(names, ["go_to", "take", "look"])
        self.assertIn("mug 1", cands[1]["intent"])

        # H-A1: won=False with active commands -> termination not admissible
        stop_aff = proj.termination_affordance(state)
        self.assertFalse(stop_aff.admissible)

        # H-A3: in-menu call is feasible; out-of-menu call or premature STOP is infeasible
        ok_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "take", "arguments": '{"object":"mug 1","receptacle":"countertop 1"}'},
                }
            ],
        }
        bad_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "heat", "arguments": '{"object":"mug 1","receptacle":"microwave 1"}'},
                }
            ],
        }
        stop_msg = {"role": "assistant", "content": "All done."}

        self.assertTrue(proj.verify_public_feasibility(ok_msg, state).feasible)
        self.assertFalse(proj.verify_public_feasibility(bad_msg, state).feasible)
        self.assertFalse(proj.verify_public_feasibility(stop_msg, state).feasible)

        # put_in vs put_into template disambiguation
        req_put = self._sample_enumerated_request(
            admissible_commands=["put mug 1 in/on desk 1", "put cup 2 into cabinet 1"],
            won=False,
        )
        st_put = public_state(req_put, "case_put", 2, source_format_policy="preserve-v1")
        # Direct exact templates
        req_put2 = self._sample_enumerated_request(
            admissible_commands=["put mug 1 in desk 1", "put cup 2 into cabinet 1"],
            won=False,
        )
        st_put2 = public_state(req_put2, "case_put2", 3, source_format_policy="preserve-v1")
        put_names = [c["tool_name"] for c in proj.project_choice_space(st_put2)]
        self.assertEqual(put_names, ["put_into", "put_in"])

    def test_3_schema_grounding_projector_preserves_stop_and_blocks_placeholders(self):
        proj = ap.SchemaGroundingProjector(enforce_grounding=True)
        req = {
            "messages": [
                {"role": "system", "content": "Help the user."},
                {"role": "user", "content": "Search folder /docs for report.txt"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "description": "List directory",
                        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "find",
                        "description": "Find files",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}, "name": {"type": "string"}},
                            "required": ["path", "name"],
                            "additionalProperties": False,
                        },
                    },
                },
            ],
        }
        state = public_state(req, "case_schema", 0, source_format_policy="preserve-v1")
        cands = proj.project_choice_space(state)
        self.assertIn("empty_args", cands[0]["intent"])
        self.assertIn("required=['path', 'name']", cands[1]["intent"])
        self.assertTrue(proj.termination_affordance(state).admissible)

        good_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "find", "arguments": '{"path":"/docs","name":"report.txt"}'}}
            ],
        }
        placeholder_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "2", "type": "function", "function": {"name": "find", "arguments": '{"path":"placeholder_path","name":"report.txt"}'}}
            ],
        }
        self.assertTrue(proj.verify_public_feasibility(good_msg, state).feasible)
        self.assertFalse(proj.verify_public_feasibility(placeholder_msg, state).feasible)

    def test_4_orthogonal_affordance_config_and_step0_schedule(self):
        cfg_a4 = ap.AffordanceConfig(disable_step0_q3_trigger=True)
        self.assertFalse(cfg_a4.uses_projected_envelope())
        self.assertFalse(
            ap.should_check_boundary(
                config=cfg_a4,
                is_stop=False,
                ordinal=0,
                step_in_turn=0,
                last_step_had_tool_error=False,
                stop_checked_in_turn=False,
                q3_intervened_in_turn=False,
            )
        )
        self.assertTrue(
            ap.should_check_boundary(
                config=cfg_a4,
                is_stop=False,
                ordinal=1,
                step_in_turn=1,
                last_step_had_tool_error=True,
                stop_checked_in_turn=False,
                q3_intervened_in_turn=False,
            )
        )

    def test_5_singleton_tool_short_circuits_without_http_and_projected_view_builds(self):
        proj = ap.EnumeratedAffordanceProjector(command_builder=alf.command_for, action_templates=alf.ACTIONS)
        schema_proj = ap.SchemaGroundingProjector(enforce_grounding=True)
        with mock.patch("pathlib.Path.mkdir", return_value=None):
            # 1 admissible command + won=False -> 1 candidate ('go_to' only) -> singleton short-circuit!
            ts = ap.ProjectedStateTypeSafe(
                Path("/tmp/nonexistent-in-memory-ts"),
                projector=proj,
                config=ap.AffordanceConfig(enable_termination_affordance=True, enable_choice_space_projection=True),
                transport=lambda *_: (_ for _ in ()).throw(AssertionError("HTTP should not be called on singleton")),
            )
            req = self._sample_enumerated_request(admissible_commands=["go to table 1"], won=False)
            dec = ts.decide_state(req, "case_sing", 0)
            self.assertEqual(dec["jev_action"], "go_to")
            self.assertEqual(ts.singleton_routes, 1)
            self.assertEqual(ts.unique_http_calls, 0)

            # 2 admissible commands + won=False -> builds stepwise-affordance-projected-v1 view cleanly
            req2 = self._sample_enumerated_request(admissible_commands=["go to table 1", "look"], won=False)
            state2 = public_state(req2, "case_multi", 0, source_format_policy="preserve-v1")
            cands2, _ = ts.build_candidates_for_state(state2)
            payload2 = ap.build_projected_judge_payload(state2, cands2)
            view2, rec2 = ap.prepare_projected_jev_view(payload2)
            self.assertTrue(rec2["admitted"])
            self.assertEqual(set(view2["questions"]["decision"]["criteria"].keys()), {"TOOL_000", "TOOL_001"})

            # True frozen-wire parity: config=all False AND equal-candidate fallback both emit byte-identical stepwise-decision-v1
            req3 = {
                "messages": [
                    {"role": "system", "content": "Help user."},
                    {"role": "user", "content": "Ping /a"},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "ping",
                            "description": "Ping endpoint",
                            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                        },
                    }
                ],
                "seed": 0,
            }
            st3 = public_state(req3, "case_parity", 0, source_format_policy="preserve-v1")
            ref_cands = rf_candidates(st3)
            ref_payload = build_judge_payload(st3, "rf", ref_cands)
            ref_judge_req = {
                "messages": [
                    {"role": "system", "content": JUDGE_INSTRUCTION},
                    {"role": "user", "content": canonical_json(ref_payload)},
                ],
                "tools": [],
                "seed": 0,
                "max_output_tokens": 4096,
                "decision_payload": ref_payload,
                "payload_hash": digest(ref_payload),
                "decision_metadata_policy": "goal-confidence-v1",
            }
            ref_view, _ = prepare_recent_view(ref_judge_req)
            ref_wire = deepcopy(ref_view)
            ref_wire["model"] = "jev-1.14.0"
            ref_identity = f"state-{ts_sha(ref_wire)[:24]}"

            ts_d1 = ap.ProjectedStateTypeSafe(
                Path("/tmp/nonexistent-in-memory-ts"),
                projector=schema_proj,
                config=ap.AffordanceConfig(),
            )
            d1_cands, _ = ts_d1.build_candidates_for_state(st3)
            d1_wire, d1_identity, _ = ts_d1.build_wire_for_candidates(st3, d1_cands, seed=0)
            self.assertEqual(canonical_json(d1_wire), canonical_json(ref_wire))
            self.assertEqual(d1_identity, ref_identity)

            # Equal-candidate fallback when uses_projected_envelope()=True but candidates == rf_candidates(state)
            ts_eq = ap.ProjectedStateTypeSafe(
                Path("/tmp/nonexistent-in-memory-ts"),
                projector=schema_proj,
                config=ap.AffordanceConfig(enable_termination_affordance=True, enable_choice_space_projection=True),
            )
            eq_wire, eq_identity, _ = ts_eq.build_wire_for_candidates(st3, ref_cands, seed=0)
            self.assertEqual(canonical_json(eq_wire), canonical_json(ref_wire))
            self.assertEqual(eq_identity, ref_identity)

            # Non-reused HTTP transport opener check
            with mock.patch.object(ap, "EpisodeHTTP") as mock_http, mock.patch.object(
                ap, "post", return_value=(200, "{}", {})
            ) as mock_post:
                mock_http.return_value.__enter__.return_value.open = "fake_opener"
                st, body, hdrs = ap.fresh_typesafe_post({"ok": True}, 5.0)
                self.assertEqual(st, 200)
                mock_post.assert_called_once_with({"ok": True}, 5.0, opener="fake_opener")

    def test_6_core_h_a3_feasibility_monotonic_veto_blocks_infeasible_q3_overwrite(self):
        from benchmark_probe.hd_spectree_v21_core import HDSpecTreeV21Core
        from benchmark_probe.on_demand import digest

        proj = ap.EnumeratedAffordanceProjector(command_builder=alf.command_for, action_templates=alf.ACTIONS)
        req = self._sample_enumerated_request(
            admissible_commands=["go to countertop 1", "look"],
            won=False,
        )
        # Baseline resp_0 is publicly feasible ('go to countertop 1'), Jev asks for 'heat',
        # and local J-ADV emits infeasible 'heat mug 1 with microwave 1' (not in menu) -> H-A3 MUST veto and keep resp_0!
        resp_0 = {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": "go_to", "arguments": '{"receptacle":"countertop 1"}'}}
                ],
            },
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        tape = {
            "steps": [
                {
                    "ordinal": 0,
                    "request_sha256": digest(req),
                    "pre_state_digest": "d0",
                    "response": resp_0,
                    "is_stop": False,
                }
            ]
        }

        class FakeJev:
            effective_calls = 1
            unique_http_calls = 1
            cache_hits = 0
            singleton_routes = 0
            failed_or_unknown_http_calls = 0
            skipped_over_30k = 0
            effective_cost_usd = "0.001"
            unique_cost_usd = "0.001"

            def decide_state(self, request, case_id, ordinal_tag):
                return {"jev_action": "heat", "phi_jev": -0.2}

        def fake_adv_local(rq):
            return {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c_adv", "type": "function", "function": {"name": "heat", "arguments": '{"object":"mug 1","receptacle":"microwave 1"}'}}
                    ],
                },
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            }

        core = HDSpecTreeV21Core(
            arm="H-A3",
            task_id="t_veto",
            seed=0,
            local_generate=fake_adv_local,
            jev_helper=FakeJev(),
            record=lambda *_: None,
            config=ap.AffordanceConfig(enable_feasibility_monotonic_veto=True),
            projector=proj,
            n0_tape=tape,
            is_n0=False,
        )
        out = core.generate(req, current_state_digest="d0")
        st = core.summary_stats()
        self.assertEqual(out["message"]["tool_calls"][0]["function"]["name"], "go_to")
        self.assertEqual(st["feasibility_vetoes"], 1)
        self.assertFalse(st["diverged_from_n0"])
        self.assertEqual(st["replayed_prefix_steps"], 1)

    def test_7_schema_validation_fails_closed_on_unsupported_keywords_and_allows_format(self):
        proj = ap.SchemaGroundingProjector(enforce_grounding=False)
        req = {
            "messages": [{"role": "user", "content": "Run tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "strict_unsupported",
                        "description": "Has minProperties",
                        "parameters": {
                            "type": "object",
                            "properties": {"n": {"type": "integer"}},
                            "required": ["n"],
                            "minProperties": 1,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "bad_ref",
                        "description": "Has broken $ref",
                        "parameters": {"$ref": "#/definitions/Missing"},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "draft4_excl",
                        "description": "Has Draft-04 $schema + boolean exclusiveMinimum",
                        "parameters": {
                            "$schema": "http://json-schema.org/draft-04/schema#",
                            "type": "object",
                            "properties": {"n": {"type": "integer", "minimum": 10, "exclusiveMinimum": True}},
                            "required": ["n"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "with_format",
                        "description": "Has format annotation and parameter named format",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "d": {"type": "string", "format": "date"},
                                "format": {"type": "string"},
                            },
                            "required": ["d"],
                        },
                    },
                },
            ],
        }
        state = public_state(req, "case_fail_closed", 0, source_format_policy="preserve-v1")

        empty_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "strict_unsupported", "arguments": "{}"}}],
        }
        v_unsup = proj.verify_public_feasibility(empty_msg, state)
        self.assertFalse(v_unsup.feasible)
        self.assertTrue(v_unsup.reasons[0].startswith("unsupported_schema:"))

        ref_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bad_ref", "arguments": "{}"}}],
        }
        v_ref = proj.verify_public_feasibility(ref_msg, state)
        self.assertFalse(v_ref.feasible)
        self.assertTrue(v_ref.reasons[0].startswith("invalid_schema:"))

        draft4_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2b", "type": "function", "function": {"name": "draft4_excl", "arguments": '{"n":10}'}}],
        }
        v_d4 = proj.verify_public_feasibility(draft4_msg, state)
        self.assertFalse(v_d4.feasible)
        self.assertTrue(v_d4.reasons[0].startswith("unsupported_schema:"))

        fmt_ok = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "with_format", "arguments": '{"d":"2026-11-18","format":"json"}'}}
            ],
        }
        fmt_missing = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c4", "type": "function", "function": {"name": "with_format", "arguments": "{}"}}
            ],
        }
        self.assertTrue(proj.verify_public_feasibility(fmt_ok, state).feasible)
        self.assertFalse(proj.verify_public_feasibility(fmt_missing, state).feasible)

    def test_8_failed_or_unknown_http_calls_counter_in_memory(self):
        schema_proj = ap.SchemaGroundingProjector(enforce_grounding=False)
        req = {
            "messages": [{"role": "user", "content": "Help"}],
            "tools": [
                {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}, "required": []}}}
            ],
        }
        with mock.patch("pathlib.Path.mkdir", return_value=None):
            ts = ap.ProjectedStateTypeSafe(Path("/tmp/nonexistent-in-memory-ts"), projector=schema_proj, config=ap.AffordanceConfig())
            with mock.patch.object(ts.client, "invoke_with_recovery", side_effect=DirectError("typesafe_http_or_usage_error")):
                with self.assertRaises(DirectError):
                    ts.decide_state(req, "c_http", 0)
            self.assertEqual(ts.failed_or_unknown_http_calls, 1)

            with mock.patch.object(ts.client, "invoke_with_recovery", side_effect=DirectError("typesafe_post_outcome_unknown")):
                with self.assertRaises(DirectError):
                    ts.decide_state(req, "c_unk", 0)
            self.assertEqual(ts.failed_or_unknown_http_calls, 2)

            with mock.patch.object(ts.client, "invoke_with_recovery", side_effect=DirectError("typesafe_prior_request_not_replayed")):
                with self.assertRaises(DirectError):
                    ts.decide_state(req, "c_norep", 0)
            self.assertEqual(ts.failed_or_unknown_http_calls, 2)


if __name__ == "__main__":
    unittest.main()
