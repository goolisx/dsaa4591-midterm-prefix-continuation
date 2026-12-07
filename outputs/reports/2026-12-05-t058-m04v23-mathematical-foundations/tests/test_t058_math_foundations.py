"""T-058 arithmetic, frozen-record, and CLI contract tests."""
import ast
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze_t058_math_foundations as analysis


class FoundationsTests(unittest.TestCase):
    def test_require_under_optimization(self):
        analysis._require(True, "accepted")
        with self.assertRaisesRegex(ValueError, "^rejected$"):
            analysis._require(False, "rejected")

    def test_no_bare_assertions(self):
        for path in (Path(analysis.__file__), Path(__file__)):
            self.assertFalse(any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(path.read_text()))))

    @unittest.skipUnless(analysis.SPEC.is_file() and analysis.SUMMARY.is_file(), "Internal archive spec/summary omitted in public code release")
    def test_wb01_frozen_inputs(self):
        self.assertEqual(len(analysis.frozen_inputs()), 18)

    def test_draft_key_and_terminal_mass(self):
        self.assertEqual(analysis.map_draft_to_menu_key("DIRECT_MESSAGE"), "DIRECT_MESSAGE")
        self.assertEqual(analysis.map_draft_to_menu_key("register_credit_card"), "register_credit_card")
        probs = {"ASK": .25, "COMPLETE": .5}
        self.assertEqual(analysis.draft_mass(probs, "DIRECT_MESSAGE"), .75)
        self.assertEqual(analysis.draft_mass(probs, "off-menu"), 0.)
        self.assertAlmostEqual(analysis.logit(0.), -analysis.logit(1.))

    def test_correlation_degeneracy_and_ties(self):
        self.assertIsNone(analysis.correlation([1, 1], [0, 1]))
        self.assertEqual(analysis.ranks([4, 1, 1]), [3, 1.5, 1.5])
        self.assertAlmostEqual(analysis.correlation([0, 1], [1, 0]), -1)

    def test_conditional_entropy_weights_calls_by_tool(self):
        st = lambda sig: {"chosen_kind": "tool_call", "chosen_sig": json.dumps(sig)}
        x = {"tool": "x", "args": {"v": 1}}
        y = {"tool": "y", "args": {"v": 1}}
        batch = {"tool_calls": [x, {"tool": "x", "args": {"v": 2}}]}
        steps = [st(batch), st(y), st(y), st({"tool": "x", "args": {}}), st({"tool": "x", "args": []})]
        signatures = analysis.parameter_signatures({"scored": True, "step_traces": steps})
        result = analysis.conditional_entropy(signatures)
        all_calls = result.pop("all_tool_calls")
        self.assertEqual(result, {
            "n_parameterized_calls": 4, "unique_signature_count": 3, "conditional_entropy_bits": .5,
        })
        self.assertEqual(all_calls["n_tool_calls"], 5)
        self.assertEqual(all_calls["unique_signature_count"], 4)
        self.assertAlmostEqual(all_calls["conditional_entropy_bits"], 3 / 5 * math.log2(3))

    def test_quantized_zero_bin_loss(self):
        self.assertEqual(round(-math.log(1e-12), 6), 27.631021)
        self.assertEqual(round(-math.log(.01 / 2), 6), 5.298317)

    def test_sign_flip_excludes_zero_clusters(self):
        self.assertEqual(analysis.cluster_sign_flip({"a": 0}), 1.)
        self.assertEqual(analysis.cluster_sign_flip({"a": 1, "b": 1, "c": 0}), .5)

    def test_exact_svd(self):
        self.assertEqual(analysis.svd_stats((0, 0, 0, 0))["rank1_var_frac"], 1.)
        self.assertEqual(analysis.svd_stats((1, 0, 0, 1))["rank1_var_frac"], .5)
        self.assertEqual(analysis.svd_stats((1, 2, 2, 4))["sigma2_squared"], 0.)

    def test_itt_pass_requires_all_three_fields(self):
        for scored in (False, True):
            for status in ("ok", "error"):
                for valid in (False, True):
                    row = {"scored": scored, "status": status, "official_valid": valid}
                    self.assertEqual(analysis.itt(row), int(scored and status == "ok" and valid))

    def test_router_wedge_equality(self):
        p = {"a0": .75, "a1": .25, "a2": 0., "a3": 0., "a4": 0.}
        counts = analysis.audit_grid((5, [p]))
        self.assertEqual(counts["equality_boundary_hits"], 3)
        self.assertEqual(counts["equivalence_counterexamples"], 0)
        self.assertEqual(counts["emptiness_counterexamples"], 0)

    def test_conformal_quantile_and_caps(self):
        ranked = list(zip("abcde", (.35, .25, .2, .1, .1)))
        self.assertEqual(analysis.quantile([.1, .2, .3], .05), .3)
        self.assertEqual(analysis.conformal_scores(ranked, {"z"}), (1., 1.))
        self.assertEqual(analysis.prediction_set(ranked, "APS", .95), (["a", "b", "c"], 5))
        self.assertEqual(analysis.prediction_set(ranked, "LAC", .05), (["a"], 1))

    def test_mann_whitney_direction_and_empty_classes(self):
        self.assertEqual(analysis.auroc([.5], [.5, .25], True), .75)
        self.assertEqual(analysis.auroc([.5], [.5, .25], False), .25)
        self.assertIsNone(analysis.auroc([], [1], True))
        self.assertIsNone(analysis.auroc([1], [], False))

    def test_conformal_draft_action_and_parameter_validity(self):
        probs = {"a": .4, "b": .3, "c": .2, "d": .08, "ASK": .02}
        items = [dict(acceptable_answers=["ASK"], draft_action_label="DIRECT_MESSAGE", draft_is_error=True),
                 dict(acceptable_answers=["d"], draft_action_label="d", draft_is_error=True)]
        result, _ = analysis.conformal(items * 5, [probs] * 10, [(probs, ["a"])])
        for method in ("LAC", "APS"):
            for split in ("oof", "disagreement"):
                row = result[method][.1][split]
                self.assertEqual(row["coverage"], 0)
                self.assertEqual(row["union_coverage"], 1)
                self.assertEqual(row["valid_draft_union_coverage"], 0)
                self.assertEqual(row["mean_width"], 3)

    def test_post_goal_step_and_slot_counts(self):
        def slot(baseline, arm, forced, all_intervened):
            return {analysis.N0: {"replay": {"leaf": baseline}},
                    analysis.JEV: {"replay": {"leaf": arm}, "features": {},
                                   "stop_count": dict(forced_tool_call=forced, all_intervened=all_intervened)}}

        records = {"help": slot(analysis.N2A, "PASS", 2, 3),
                   "hurt": slot("PASS", analysis.N3C, 0, 2),
                   "other_hurt": slot("PASS", analysis.N3A, 1, 1)}
        stops = analysis.separability(records, analysis.JEV)["post_goal"]
        self.assertEqual(stops["all_intervened"],
                         dict(steps=6, unique_slots=3, steps_helped=3, steps_hurt=3, steps_hurt_n3c=2,
                              slots_helped=1, slots_hurt=2, slots_hurt_n3c=1,
                              step_helped_per_hurt_n3c=1.5, slot_helped_per_hurt_n3c=1.))
        self.assertEqual(stops["forced_tool_call"],
                         dict(steps=3, unique_slots=2, steps_helped=2, steps_hurt=1, steps_hurt_n3c=0,
                              slots_helped=1, slots_hurt=1, slots_hurt_n3c=0,
                              step_helped_per_hurt_n3c=None, slot_helped_per_hurt_n3c=None))

    def test_dirty_write_attribution_on_triggering_turn(self):
        tool = dict(draft_a0_kind="direct_message", intervened=True, chosen_kind="tool_call",
                    turn_has_prior_tool_success=True)
        steps = [dict(tool, step_idx=i, user_turn_count=turn,
                      chosen_sig=json.dumps({"tool": name, "args": {}}))
                 for i, (turn, name) in enumerate(((1, "read"), (2, "read"), (2, "write"), (2, "read")))]
        steps.append(dict(tool, step_idx=4, user_turn_count=3, chosen_kind="direct_message"))
        rec = dict(task_id="task", category="multi_turn_miss_param", leaf=analysis.N3A,
                   subtag="dirty_empty_turn_1", t_fail=2)
        entry = dict(initial_config={}, involved_classes=[])
        state = SimpleNamespace(value=0)

        def execute(calls, *args):
            if "write()" in calls:
                state.value += 1
            return ["public result"] * len(calls), {"Backend": state}

        env = dict(data_by_id={"task": entry}, gt_by_id={"task": [[], [], []]},
                   mt_utils=SimpleNamespace(execute_multi_turn_func_call=execute))
        with patch.object(analysis, "public_features", side_effect=lambda st, *args: st["step_idx"]):
            groups, stop = analysis.extract_features(steps, rec, {"leaf": "PASS"}, env, "test_slot")
        self.assertEqual(groups["neg_n3a_dirty"], [2])
        self.assertCountEqual(groups["neg_n3a_trigger_turn_forced"], [1, 2])
        self.assertEqual(groups["neg_missparam_empty_gt"], [0, 1, 2, 3])
        self.assertEqual(stop, {"forced_tool_call": 4, "all_intervened": 5})

    def test_checker_unlock_survival_at_force_termination(self):
        env = {"data_by_id": {"task": {"missed_function": {"2": ["tool"]}}}}
        cases = [
            ("N4a_MISSING_QUERY_TOOL", 1, 3, True),
            (analysis.N3D, 1, 3, True),
            ("E0_UNSCORED", None, 2, False),
            ("E0_UNSCORED", None, 3, False),
            ("N1_FORCE_TERMINATED", 1, 2, False),
            ("N1_FORCE_TERMINATED", 1, 3, False),
            ("N1_FORCE_TERMINATED", 2, 2, False),
            ("N1_FORCE_TERMINATED", 2, 3, True),
            ("N1_FORCE_TERMINATED", 3, 4, True),
        ]
        with patch.object(analysis.t55, "_WORKER_ENV", env):
            for leaf, t_fail, n_turns, expected in cases:
                with self.subTest(leaf=leaf, t_fail=t_fail, n_turns=n_turns), \
                        patch.object(analysis.t55, "_extract_turns_decoded", return_value=[[]] * n_turns):
                    row = analysis.survival({}, dict(task_id="task", leaf=leaf, t_fail=t_fail))
                    self.assertEqual(row["reached"], expected)
                    self.assertEqual(row["raw_turn_entry"], leaf != "E0_UNSCORED" and n_turns >= 3)
                    self.assertEqual(row["empty_at_unlock"], expected)

    def test_witnesses_at_all_four_menu_sizes(self):
        for k in (3, 5, 10, 20):
            with self.subTest(k=k):
                self.assertEqual(analysis.nonempty_witness_checks(k), dict(
                    rational_witness_failures=0, runtime_interior_witness_failures=0,
                    runtime_equality_float_misses=0 if k == 3 else 3,
                ))

    def test_lac_at_exact_observed_score(self):
        ranked = [("a", .7), ("b", .3)]
        self.assertEqual(analysis.prediction_set(ranked, "LAC", 1. - .3), (["a", "b"], 2))

    def test_required_value_tokens(self):
        value = {"items": ["Blue_42", "x", True, None, {"serial": 123}], "flag": False}
        self.assertEqual(analysis.value_tokens(value), ["blue", "42", "123"])

    def test_ppi_control_variates(self):
        row = {"category": "multi_turn_miss_param", "leaf": analysis.N3D}
        self.assertEqual(analysis.controls(row, "U_AMBIG"), [0., 1.])
        self.assertEqual(analysis.controls(row, "S_EXEC"), [0., 1.])

    @unittest.skipUnless(analysis.SPEC.is_file() and analysis.SUMMARY.is_file(), "Internal archive spec/summary omitted in public code release")
    def test_verify_saved_summary(self):
        with patch.object(sys, "argv", [analysis.__file__, "--verify-only"]):
            analysis.main()

    @unittest.skipUnless(analysis.SPEC.is_file() and analysis.SUMMARY.is_file(), "Internal archive spec/summary omitted in public code release")
    def test_verification_rejects_altered_pass_count(self):
        s = analysis.read(analysis.SUMMARY)
        s["A4"]["scales"]["4B"]["pass_counts"]["N0"] += 1
        with self.assertRaisesRegex(ValueError, "T052 4B"):
            analysis.verify(s, analysis.frozen_inputs())


if __name__ == "__main__":
    unittest.main()
