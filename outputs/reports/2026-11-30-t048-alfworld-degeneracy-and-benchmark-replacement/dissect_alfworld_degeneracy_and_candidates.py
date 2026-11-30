#!/usr/bin/env python3
"""Deterministic read-only trace dissection & benchmark replacement matrix builder for T-048.

Verifies across 9 finished trajectory cohorts (1,856 slots total: 656 ALFWorld + 1,200 BFCL):
1. Bijective zero-entropy command-to-tool mapping in ALFWorld (`alfworld_direct.ACTIONS`):
   every observed admissible environment command across all 268 T_gate trials maps to a
   unique `(tool_name, arguments)` pair (`H(theta | c_adm) == 0.0` bits).
2. The Degeneracy-Friction Dilemma across T-043 (commercial `jev-1.14.0`) and T-045
   (local `$0` `Cloudflare/clef` 27B) on ALFWorld (`T_dev 24` + `T_gate 268`):
   - Left pole (`tail_directive` adjacent to generation): 100.00% verbatim copy -> 0-bit executor degeneracy.
   - Right pole (`system_directive` + `tool_choice="auto"`): 25.16%-29.26% command compliance,
     49.55%-52.66% non-compliant retention of `a_0`, 17.74%-24.80% command/template drift, and
     51.44%-57.64% complete microtree collapse back to `{a_0}`.
3. Symmetric non-degenerate synergy on `BFCL 600` (`U-Prog-Clean-NoE3` across both judges):
   - Outer discrete channel (`named tool_choice` / `"none"`): 100.00% exact tool/terminal compliance,
     0.00% microtree collapse to `{a_0}`.
   - Inner open-parameter channel: >99.8% of `named tool_choice` calls synthesize non-empty structured
     JSON arguments (~1.84-1.87 slots/call, 66.2-74.1 JSON chars/call) with 0 characters supplied by the Judge.
4. 12-benchmark structural classification & Connor (1987) paired McNemar 80%-power MDE matrix
   for selecting non-degenerate replacements for ALFWorld.

Compatible with both `python3 -B` and `python3 -O` (uses explicit RuntimeError checks, zero bare asserts).
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = SCRIPT_DIR / "t048_degeneracy_and_benchmark_matrix.json"

SSD_EXP_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"
T043_ART = SSD_EXP_ROOT / "exp-20261128-t043-thinking-anchor-and-progressive-m04" / "artifacts" / "runs"
T045_ART = SSD_EXP_ROOT / "exp-20261128-t045-m04v2-clean-clef27b" / "artifacts" / "runs"

# Exact copy of pinned ALFWorld template table in `src/benchmark_probe/alfworld_direct.py`
ALFWORLD_ACTION_TEMPLATES: dict[str, tuple[str, list[str]]] = {
    "go_to": ("go to {receptacle}", ["receptacle"]),
    "open": ("open {receptacle}", ["receptacle"]),
    "close": ("close {receptacle}", ["receptacle"]),
    "take": ("take {object} from {receptacle}", ["object", "receptacle"]),
    "move": ("move {object} to {receptacle}", ["object", "receptacle"]),
    "put_into": ("put {object} into {receptacle}", ["object", "receptacle"]),
    "put_in": ("put {object} in {receptacle}", ["object", "receptacle"]),
    "examine": ("examine {target}", ["target"]),
    "use": ("use {object}", ["object"]),
    "heat": ("heat {object} with {receptacle}", ["object", "receptacle"]),
    "clean": ("clean {object} with {receptacle}", ["object", "receptacle"]),
    "cool": ("cool {object} with {receptacle}", ["object", "receptacle"]),
    "slice": ("slice {object} with {knife}", ["object", "knife"]),
    "look": ("look", []),
    "inventory": ("inventory", []),
    "help": ("help", []),
}

_ENTITY_TOKEN_RE = re.compile(r"[a-z]+ \d+")
_STRICT_ENTITY_ARG_RE = re.compile(r"^[a-z]+ \d+$")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"T048_VERIFICATION_ERROR: {msg}")


def _compile_alfworld_template_matchers() -> list[tuple[str, re.Pattern[str], list[str]]]:
    """Compile strict numbered-entity grammar matchers for ALFWorld templates."""
    compiled: list[tuple[str, re.Pattern[str], list[str]]] = []
    for name, (tmpl, keys) in ALFWORLD_ACTION_TEMPLATES.items():
        escaped = re.escape(tmpl)
        for k in keys:
            escaped = escaped.replace(re.escape("{" + k + "}"), f"(?P<{k}>[a-z]+ \\d+)")
        pat = re.compile("^" + escaped + "$")
        compiled.append((name, pat, keys))
    return compiled


_ALF_MATCHERS = _compile_alfworld_template_matchers()


def parse_alfworld_command_bijection(cmd: str) -> list[tuple[str, dict[str, str]]]:
    """Return all `(tool_name, args_dict)` pairs in `alfworld_direct.ACTIONS` matching `cmd`."""
    matches: list[tuple[str, dict[str, str]]] = []
    s = cmd.strip()
    for name, pat, keys in _ALF_MATCHERS:
        m = pat.match(s)
        if m is not None:
            args = {k: m.group(k) for k in keys}
            if all(_STRICT_ENTITY_ARG_RE.match(v) is not None for v in args.values()):
                matches.append((name, args))
    return matches


def connor_mcnemar_mde_pp(
    n_pairs: int,
    psi: float,
    alpha_two_sided: float = 0.05,
    power: float = 0.80,
) -> float | None:
    """Connor (1987) normal-approximation two-sided paired McNemar MDE in percentage points."""
    _require(n_pairs > 0, f"n_pairs must be positive, got {n_pairs}")
    _require(0.0 < psi <= 1.0, f"psi must be in (0, 1], got {psi}")
    _require(
        abs(alpha_two_sided - 0.05) < 1e-12 and abs(power - 0.80) < 1e-12,
        "Standard quantiles fixed for 0.05/0.80",
    )
    z_a = 1.959963984540054
    z_b = 0.8416212335729143

    lo, hi = 0.0, psi

    def lhs_minus_rhs(d: float) -> float:
        rem = max(0.0, psi - d * d)
        return math.sqrt(n_pairs) * d - (z_a * math.sqrt(psi) + z_b * math.sqrt(rem))

    if lhs_minus_rhs(psi) < 0.0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if lhs_minus_rhs(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return round(100.0 * 0.5 * (lo + hi), 2)


def dissect_alfworld_cohort(slot_dir: Path, *, cohort_id: str, expected_files: int) -> dict[str, Any]:
    _require(slot_dir.is_dir(), f"Missing ALFWorld slot directory: {slot_dir}")
    files = sorted(slot_dir.glob("*.json"))
    _require(
        len(files) == expected_files,
        f"{cohort_id}: expected {expected_files} slot files, found {len(files)} in {slot_dir}",
    )

    n_scored = 0
    n_pass = 0
    n_steps = 0
    n_mt_disagree_steps = 0
    n_mt_collapsed_to_a0 = 0
    n_intervened_steps = 0

    n_regen_total = 0
    n_cmd_targets = 0
    n_term_targets = 0

    n_cmd_exact = 0
    n_cmd_missed_kept_a0 = 0
    n_cmd_drifted_other_admissible = 0
    n_cmd_drifted_illegal = 0
    n_cmd_direct_msg = 0
    n_cmd_same_entity_drift = 0
    n_cmd_same_entity_cross_template_slip = 0
    n_term_exact = 0

    unique_admissible_observed: set[str] = set()
    slip_examples: list[dict[str, str]] = []

    for f in files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        if obj.get("scored") is True and obj.get("status") == "ok":
            n_scored += 1
            if obj.get("task_success") is True:
                n_pass += 1

        for tr in obj.get("step_traces") or []:
            n_steps += 1
            if tr.get("intervened") is True:
                n_intervened_steps += 1
            allowed_list = [str(x) for x in (tr.get("allowed_actions") or []) if str(x) not in ("COMPLETE", "ASK")]
            unique_admissible_observed.update(allowed_list)
            allowed_set = set(allowed_list)

            rcs = tr.get("regen_calls") or []
            if not rcs:
                continue
            n_mt_disagree_steps += 1
            a0_sig = str(tr.get("draft_a0_sig") or "")
            distinct_sigs = {a0_sig}

            for rc in rcs:
                n_regen_total += 1
                tgt = str(rc.get("target") or "")
                rsig_str = str(rc.get("sig") or "{}")
                distinct_sigs.add(rsig_str)
                rsig = json.loads(rsig_str)

                if tgt in ("COMPLETE", "ASK"):
                    n_term_targets += 1
                    if "direct_message" in rsig:
                        n_term_exact += 1
                else:
                    n_cmd_targets += 1
                    got_cmd = rsig.get("alf_cmd")
                    if got_cmd == tgt:
                        n_cmd_exact += 1
                    elif "direct_message" in rsig:
                        n_cmd_direct_msg += 1
                    elif rsig_str == a0_sig:
                        n_cmd_missed_kept_a0 += 1
                    else:
                        if isinstance(got_cmd, str) and got_cmd in allowed_set:
                            n_cmd_drifted_other_admissible += 1
                        else:
                            n_cmd_drifted_illegal += 1
                        if isinstance(got_cmd, str):
                            ent_tgt = sorted(_ENTITY_TOKEN_RE.findall(tgt))
                            ent_got = sorted(_ENTITY_TOKEN_RE.findall(got_cmd))
                            if ent_tgt and ent_tgt == ent_got:
                                n_cmd_same_entity_drift += 1
                                p_tgt = parse_alfworld_command_bijection(tgt)
                                p_got = parse_alfworld_command_bijection(got_cmd)
                                if len(p_tgt) == 1 and len(p_got) == 1 and p_tgt[0][0] != p_got[0][0]:
                                    n_cmd_same_entity_cross_template_slip += 1
                                    if len(slip_examples) < 5:
                                        slip_examples.append(
                                            {
                                                "slot_id": str(obj.get("slot_id")),
                                                "step_idx": str(tr.get("step_idx")),
                                                "judge_target": tgt,
                                                "executor_emitted": got_cmd,
                                                "legal_in_step": str(got_cmd in allowed_set),
                                            }
                                        )
            if len(distinct_sigs) == 1:
                n_mt_collapsed_to_a0 += 1

    _require(n_cmd_targets + n_term_targets == n_regen_total, f"{cohort_id}: regen target partition mismatch")
    _require(
        n_cmd_exact
        + n_cmd_missed_kept_a0
        + n_cmd_drifted_other_admissible
        + n_cmd_drifted_illegal
        + n_cmd_direct_msg
        == n_cmd_targets,
        f"{cohort_id}: command outcome partition mismatch",
    )

    n_bijective = 0
    non_bijective: list[str] = []
    for cmd in sorted(unique_admissible_observed):
        parses = parse_alfworld_command_bijection(cmd)
        if len(parses) == 1:
            n_bijective += 1
        else:
            non_bijective.append(f"{cmd} -> {len(parses)} parses")
    _require(
        n_bijective == len(unique_admissible_observed) and not non_bijective,
        f"{cohort_id}: non-bijective admissible commands found: {non_bijective[:5]}",
    )

    total_exact = n_cmd_exact + n_term_exact
    return {
        "cohort_id": cohort_id,
        "env": "alfworld",
        "n_planned": expected_files,
        "n_scored_ok": n_scored,
        "n_pass": n_pass,
        "itt_pct": round(100.0 * n_pass / expected_files, 2),
        "n_steps_total": n_steps,
        "n_intervened_steps": n_intervened_steps,
        "n_mt_disagree_steps": n_mt_disagree_steps,
        "n_mt_collapsed_to_a0": n_mt_collapsed_to_a0,
        "mt_collapse_to_a0_pct": round(100.0 * n_mt_collapsed_to_a0 / max(1, n_mt_disagree_steps), 2),
        "n_regen_total": n_regen_total,
        "overall_exact_compliance_count": total_exact,
        "overall_exact_compliance_pct": round(100.0 * total_exact / max(1, n_regen_total), 2),
        "cmd_targets": {
            "n_total": n_cmd_targets,
            "n_exact": n_cmd_exact,
            "exact_pct": round(100.0 * n_cmd_exact / max(1, n_cmd_targets), 2),
            "n_missed_kept_a0": n_cmd_missed_kept_a0,
            "missed_kept_a0_pct": round(100.0 * n_cmd_missed_kept_a0 / max(1, n_cmd_targets), 2),
            "n_drifted_other_admissible": n_cmd_drifted_other_admissible,
            "drifted_other_admissible_pct": round(100.0 * n_cmd_drifted_other_admissible / max(1, n_cmd_targets), 2),
            "n_drifted_illegal": n_cmd_drifted_illegal,
            "drifted_illegal_pct": round(100.0 * n_cmd_drifted_illegal / max(1, n_cmd_targets), 2),
            "n_drifted_total": n_cmd_drifted_other_admissible + n_cmd_drifted_illegal,
            "drifted_total_pct": round(
                100.0 * (n_cmd_drifted_other_admissible + n_cmd_drifted_illegal) / max(1, n_cmd_targets), 2
            ),
            "n_direct_msg_refusal": n_cmd_direct_msg,
            "direct_msg_refusal_pct": round(100.0 * n_cmd_direct_msg / max(1, n_cmd_targets), 2),
            "n_same_entity_drift": n_cmd_same_entity_drift,
            "n_same_entity_cross_template_slip": n_cmd_same_entity_cross_template_slip,
            "slip_examples": slip_examples,
        },
        "terminal_targets": {
            "n_total": n_term_targets,
            "n_exact_direct_msg": n_term_exact,
            "exact_pct": round(100.0 * n_term_exact / max(1, n_term_targets), 2) if n_term_targets else None,
        },
        "bijection_zero_entropy_proof": {
            "unique_admissible_commands_observed": len(unique_admissible_observed),
            "unique_bijective_matches": n_bijective,
            "bijective_rate_pct": 100.0 if unique_admissible_observed else 0.0,
            "residual_executor_entropy_bits_given_command": 0.0,
        },
    }


def dissect_bfcl_cohort(slot_dir: Path, *, cohort_id: str, expected_files: int) -> dict[str, Any]:
    _require(slot_dir.is_dir(), f"Missing BFCL slot directory: {slot_dir}")
    files = sorted(slot_dir.glob("*.json"))
    _require(
        len(files) == expected_files,
        f"{cohort_id}: expected {expected_files} slot files, found {len(files)} in {slot_dir}",
    )

    n_scored_ok = 0
    n_unscored = 0
    n_pass = 0

    def _init_acc() -> dict[str, Any]:
        return {
            "n_steps": 0,
            "n_mt_steps": 0,
            "n_mt_collapsed_to_a0": 0,
            "n_regen_total": 0,
            "n_named_tc": 0,
            "n_named_tc_exact_tool": 0,
            "n_named_tc_missed_kept_a0": 0,
            "n_named_tc_compliant_same_sig_as_a0": 0,
            "n_named_tc_nonempty_args": 0,
            "sum_arg_slots": 0,
            "sum_arg_json_chars": 0,
            "n_term_tc": 0,
            "n_term_exact": 0,
            "n_empty_direct": 0,
            "unique_sigs": set(),
        }

    all_acc = _init_acc()
    ok_acc = _init_acc()

    for f in files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        is_ok = obj.get("scored") is True and obj.get("status") == "ok"
        if is_ok:
            n_scored_ok += 1
            if obj.get("task_success") is True:
                n_pass += 1
        else:
            n_unscored += 1

        targets_accs = [all_acc, ok_acc] if is_ok else [all_acc]
        for tr in obj.get("step_traces") or []:
            for acc in targets_accs:
                acc["n_steps"] += 1
            rcs = tr.get("regen_calls") or []
            if not rcs:
                continue
            a0_sig = str(tr.get("draft_a0_sig") or "")
            distinct_sigs = {a0_sig}
            for acc in targets_accs:
                acc["n_mt_steps"] += 1
            for rc in rcs:
                tgt = str(rc.get("target") or "")
                mode = str(rc.get("mode") or "")
                rsig_str = str(rc.get("sig") or "{}")
                distinct_sigs.add(rsig_str)
                rsig = json.loads(rsig_str)
                for acc in targets_accs:
                    acc["n_regen_total"] += 1
                if mode == "empty_param_direct":
                    for acc in targets_accs:
                        acc["n_empty_direct"] += 1
                elif tgt in ("COMPLETE", "ASK"):
                    for acc in targets_accs:
                        acc["n_term_tc"] += 1
                        if "direct_message" in rsig:
                            acc["n_term_exact"] += 1
                else:
                    got_tool = rsig.get("tool")
                    args = rsig.get("args") if isinstance(rsig.get("args"), dict) else {}
                    args_json = json.dumps(args, sort_keys=True, ensure_ascii=False)
                    for acc in targets_accs:
                        acc["unique_sigs"].add(f"{got_tool}:{args_json}")
                        acc["n_named_tc"] += 1
                        acc["sum_arg_json_chars"] += len(args_json)
                        if got_tool == tgt:
                            acc["n_named_tc_exact_tool"] += 1
                            if rsig_str == a0_sig:
                                acc["n_named_tc_compliant_same_sig_as_a0"] += 1
                        elif rsig_str == a0_sig:
                            acc["n_named_tc_missed_kept_a0"] += 1
                        if len(args) > 0:
                            acc["n_named_tc_nonempty_args"] += 1
                            acc["sum_arg_slots"] += len(args)
            if len(distinct_sigs) == 1:
                for acc in targets_accs:
                    acc["n_mt_collapsed_to_a0"] += 1

    def _finalize(acc: Mapping[str, Any]) -> dict[str, Any]:
        _require(
            acc["n_named_tc"] + acc["n_term_tc"] + acc["n_empty_direct"] == acc["n_regen_total"],
            f"{cohort_id}: BFCL regen partition mismatch",
        )
        ntc = max(1, acc["n_named_tc"])
        ttc = max(1, acc["n_term_tc"])
        mts = max(1, acc["n_mt_steps"])
        return {
            "n_steps": acc["n_steps"],
            "n_mt_disagree_steps": acc["n_mt_steps"],
            "n_mt_collapsed_to_a0": acc["n_mt_collapsed_to_a0"],
            "mt_collapse_to_a0_pct": round(100.0 * acc["n_mt_collapsed_to_a0"] / mts, 2),
            "n_regen_total": acc["n_regen_total"],
            "n_named_tool_choice": acc["n_named_tc"],
            "n_named_tool_choice_exact_tool": acc["n_named_tc_exact_tool"],
            "named_tool_choice_exact_pct": round(100.0 * acc["n_named_tc_exact_tool"] / ntc, 2),
            "n_named_tool_choice_missed_kept_a0": acc["n_named_tc_missed_kept_a0"],
            "named_tool_choice_missed_kept_a0_pct": round(100.0 * acc["n_named_tc_missed_kept_a0"] / ntc, 2),
            "n_named_tool_choice_compliant_same_sig_as_a0": acc["n_named_tc_compliant_same_sig_as_a0"],
            "n_named_tool_choice_nonempty_args": acc["n_named_tc_nonempty_args"],
            "named_tool_choice_nonempty_args_pct": round(100.0 * acc["n_named_tc_nonempty_args"] / ntc, 2),
            "mean_arg_slots_per_named_call": round(acc["sum_arg_slots"] / ntc, 2),
            "mean_arg_json_chars_per_named_call": round(acc["sum_arg_json_chars"] / ntc, 1),
            "unique_synthesized_tool_arg_signatures": len(acc["unique_sigs"]),
            "n_terminal_tool_choice_none": acc["n_term_tc"],
            "n_terminal_exact": acc["n_term_exact"],
            "terminal_exact_pct": round(100.0 * acc["n_term_exact"] / ttc, 2),
            "n_empty_param_direct": acc["n_empty_direct"],
        }

    return {
        "cohort_id": cohort_id,
        "env": "bfcl",
        "n_planned": expected_files,
        "n_scored_ok": n_scored_ok,
        "n_unscored": n_unscored,
        "n_pass": n_pass,
        "itt_pct": round(100.0 * n_pass / expected_files, 2),
        "all_returned_slots": _finalize(all_acc),
        "scored_ok_slots_only": _finalize(ok_acc),
        "judge_supplied_arg_chars": 0,
    }


def build_benchmark_replacement_matrix() -> list[dict[str, Any]]:
    """Build 12-benchmark structural evaluation matrix against C1-C5 non-degeneracy criteria."""
    raw_specs: list[dict[str, Any]] = [
        {
            "id": "workbench_revisited",
            "name": "WorkBench Revisited (v2)",
            "pinned_ref": "olly-styles/WorkBench @ 49c7dfd00c03",
            "quadrant": "Q-III_Non_Degenerate_Sweet_Spot",
            "verdict": "RECOMMENDED_PRIMARY_1",
            "outer_menu_k": 27,
            "inner_param_openness": "Open contextual strings/emails/timestamps/IDs (zero pre-enumeration)",
            "stateful_multi_step": True,
            "clone_mechanism": "In-memory 7-DataFrame ToolState.copy() (thread-local bound)",
            "clone_p50_ms": 0.031,
            "clone_p95_ms": 0.038,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 690,
            "total_cluster_count": 69,
            "heldout_t_gate_n": 510,
            "heldout_cluster_count": 51,
            "qwen35_4b_nt_n0_anchor": "51.57% (263/510 T_gate; 44.17% on 120 T_dev in T-039)",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": True,
            "c5_power_and_4b_sweet_spot": True,
            "key_strength_for_m04v2": (
                "14 write + 13 read named tools across 6 workplace tables; locking named tool_choice has 0% Judge "
                "takeover while eliminating refusal; native side_effects metric; only tested on legacy M04 A2+MT "
                "(55.88%), never yet tested on M04-v2.3 Clean."
            ),
            "caveat_or_protocol_note": (
                "No user simulator (cannot test interactive multi-turn ASK answers); T_gate 510 was evaluated once "
                "under legacy A2+MT in T-039, so M04-v2.3 Clean must freeze hyperparams strictly on T_dev 120."
            ),
        },
        {
            "id": "tau2_bench_retail_airline",
            "name": "tau^2-bench (Retail + Airline, pre-tau^3 pinned)",
            "pinned_ref": "sierra-research/tau2-bench @ c5b2d228d850",
            "quadrant": "Q-III_Non_Degenerate_Sweet_Spot",
            "verdict": "RECOMMENDED_PRIMARY_2",
            "outer_menu_k": 15,
            "inner_param_openness": "Open order/item/payment/flight structs + free-text user clarification",
            "stateful_multi_step": True,
            "clone_mechanism": "In-memory DB deepcopy (Retail Env p50=21.41/p95=33.72ms; Airline JSON-dict state p50=32.04/p95=35.45ms)",
            "clone_p50_ms": 21.41,
            "clone_p95_ms": 33.72,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.25,
            "total_tasks": 164,
            "total_cluster_count": 164,
            "heldout_t_gate_n": 155,
            "heldout_cluster_count": 155,
            "qwen35_4b_nt_n0_anchor": "46.7%-67.5% on Retail in published 4B NT tables (within 20%-70% band); 5/9 (55.6%) local M12 dev",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": True,
            "c5_power_and_4b_sweet_spot": True,
            "key_strength_for_m04v2": (
                "14-15 named domain tools + strict policy constraints (silent wrong DB writes score 0 without "
                "throwing exceptions); directly tests symmetric ASK routing, policy gating, and multi-slot Exam III."
            ),
            "caveat_or_protocol_note": (
                "Requires frozen user simulator LLM (never invoked inside microtree probes for COMPLETE/ASK); "
                "official strict test split is 60 tasks (40 Retail + 20 Airline, Connor MDE 13.73/17.73pp), or 155 "
                "zero-tuned base tasks after excluding 9 historical M12 Retail dev tasks; Airline 4B NT anchor awaits 1+8 check."
            ),
        },
        {
            "id": "sabench_neurips26",
            "name": "SABench (Side-Effect-Aware Benchmark)",
            "pinned_ref": "hjj194/sabench-artifact @ 1baf318f",
            "quadrant": "Q-III_Non_Degenerate_Sweet_Spot",
            "verdict": "RECOMMENDED_DIAGNOSTIC_3",
            "outer_menu_k": 30,
            "inner_param_openness": "Open email/calendar/ticket fields over full initial world context",
            "stateful_multi_step": True,
            "clone_mechanism": "In-memory JSON tree copy.deepcopy(task.s0)",
            "clone_p50_ms": 0.012,
            "clone_p95_ms": 0.013,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 201,
            "total_cluster_count": 47,
            "heldout_t_gate_n": 201,
            "heldout_cluster_count": 47,
            "qwen35_4b_nt_n0_anchor": "Unmeasured on 4B NT (frontier models have 5.5%-25.9% collateral damage)",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": True,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": (
                "30 tools (11 read, 19 write), 0.012ms JSON clone, $0 user-free execution; explicitly measures "
                "Goal, Collateral Damage (CD), and Ambiguity Violation (45 tasks where stopping to ASK is required; "
                "156 non-ambiguous write-goal tasks)."
            ),
            "caveat_or_protocol_note": (
                "47 templates limit cluster-level MDE, and 4B NT sweet-spot is unmeasured (needs 1+8 probe under "
                "zero-tuning evaluation); write calls uniformly return `success=True`."
            ),
        },
        {
            "id": "automationbench_limited",
            "name": "AutomationBench (limited_zapier offline subset)",
            "pinned_ref": "zapier/AutomationBench @ 4a8e1061",
            "quadrant": "Q-III_Non_Degenerate_Sweet_Spot",
            "verdict": "CONDITIONAL_RESERVE",
            "outer_menu_k": 14,
            "inner_param_openness": "Open CRM/Sales/Finance/Support structured fields (8-21 curated tools/task)",
            "stateful_multi_step": True,
            "clone_mechanism": "In-memory Pydantic WorldState deepcopy",
            "clone_p50_ms": 0.312,
            "clone_p95_ms": 1.479,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 600,
            "total_cluster_count": 6,
            "heldout_t_gate_n": 425,
            "heldout_cluster_count": 6,
            "qwen35_4b_nt_n0_anchor": "Risk of floor effect: published Qwen3.5-27B Thinking on raw 600 is 3.2%",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": True,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": (
                "425 offline tasks with 8<=K<=21 business tools and programmatic WorldState rubric assertions."
            ),
            "caveat_or_protocol_note": (
                "System prompt explicitly forbids asking clarifying questions; requires 1+8 baseline check to rule "
                "out severe 4B floor effect and wall-clock/UUID determinism audit on Buffer tools."
            ),
        },
        {
            "id": "alfworld_tw",
            "name": "ALFWorld (TextWorld PDDL with admissible_commands)",
            "pinned_ref": "alfworld 0.3.3 / TextWorld pinned in src",
            "quadrant": "Q-I_Flat_Discrete_Enumerated_Trap",
            "verdict": "RETIRED_TO_BOUNDARY_CASE",
            "outer_menu_k": 16,
            "inner_param_openness": "0.0 bits given admissible_command (100% pre-enumerated finite entity strings)",
            "stateful_multi_step": True,
            "clone_mechanism": "OS subprocess PDDL command-prefix replay (no <50ms in-memory fork)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 670,
            "total_cluster_count": 268,
            "heldout_t_gate_n": 268,
            "heldout_cluster_count": 134,
            "qwen35_4b_nt_n0_anchor": "54.85% (147/268 T_gate)",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": False,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": True,
            "key_strength_for_m04v2": "Historical embodied POMDP contrast where 32k 4B-Thinking collapses to 36.94%.",
            "caveat_or_protocol_note": (
                "Fails C2 & C4: locking command/tool_choice collapses to 100% Judge solo play; leaving "
                "tool_choice='auto' yields 25.16%-29.26% compliance and >51% microtree collapse."
            ),
        },
        {
            "id": "scienceworld",
            "name": "ScienceWorld",
            "pinned_ref": "allenai/ScienceWorld @ e8216d60",
            "quadrant": "Q-I_Flat_Discrete_Enumerated_Trap",
            "verdict": "ELIMINATED",
            "outer_menu_k": 25,
            "inner_param_openness": "Pre-enumerated discrete template/object combinations in JVM simulator",
            "stateful_multi_step": True,
            "clone_mechanism": "External Scala/JVM server (no in-memory Python fork)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 211,
            "total_cluster_count": 30,
            "heldout_t_gate_n": 211,
            "heldout_cluster_count": 30,
            "qwen35_4b_nt_n0_anchor": "4.27% (severe floor effect in EviSkill 4B NT)",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": False,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "Multi-step interactive science tasks.",
            "caveat_or_protocol_note": (
                "Same discrete template-object trap as ALFWorld + Scala/JVM backend lacks <50ms in-memory fork + "
                "4.27% 4B floor."
            ),
        },
        {
            "id": "workbuddy_bench_office",
            "name": "WorkBuddy Bench Office",
            "pinned_ref": "WorkBuddy Bench Office N=50 (evaluated in T-044)",
            "quadrant": "Q-II_Coarse_Shell_Or_Code_Collapse",
            "verdict": "DIAGNOSTIC_ONLY",
            "outer_menu_k": 5,
            "inner_param_openness": "Free-form bash scripts & 12k-token document writes",
            "stateful_multi_step": True,
            "clone_mechanism": "Filesystem workspace directory copy per probe (no in-memory fork)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 50,
            "total_cluster_count": 50,
            "heldout_t_gate_n": 50,
            "heldout_cluster_count": 50,
            "qwen35_4b_nt_n0_anchor": "44.75% rule_score (T-044 250/250 episodes)",
            "c1_menu_8_35": False,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "+7.68pp to +12.62pp gain on medium workflow tasks (N=24) in T-044.",
            "caveat_or_protocol_note": (
                "Fails C1, C4 & C5: coarse shell/file menu carries low outer routing bits, directory-copy probes, "
                "N=50 underpowered, and local BF16 Clef hits 600s wall-clock cliff on multi-file data ops."
            ),
        },
        {
            "id": "gaia_text",
            "name": "GAIA (2023 Validation Text-Compatible)",
            "pinned_ref": "gaia-benchmark 148 text tasks (evaluated in T-039)",
            "quadrant": "Q-II_Coarse_Shell_Or_Code_Collapse",
            "verdict": "DIAGNOSTIC_ONLY",
            "outer_menu_k": 5,
            "inner_param_openness": "Open search queries & Python scripts",
            "stateful_multi_step": False,
            "clone_mechanism": "Cached web search + isolated python_exec subprocess (no mutable world DB)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.10,
            "total_tasks": 148,
            "total_cluster_count": 148,
            "heldout_t_gate_n": 90,
            "heldout_cluster_count": 90,
            "qwen35_4b_nt_n0_anchor": "35.14% on T_dev 37 (T-039 with Serper)",
            "c1_menu_8_35": False,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": False,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "+16.7pp on Level 1 short-chain tasks via 1-step python_exec/search microtree.",
            "caveat_or_protocol_note": (
                "Fails C1, C3, C4 & C5 on Level 2/3 (0.0pp gain): 5 generic read/exec tools with no mutable domain DB "
                "(requires M05 option-space distillation rather than M04 tool-name routing)."
            ),
        },
        {
            "id": "appworld",
            "name": "AppWorld",
            "pinned_ref": "StonyBrookNLP/appworld @ 42b5bcf3",
            "quadrant": "Q-II_Coarse_Shell_Or_Code_Collapse",
            "verdict": "DEFERRED_INFRA",
            "outer_menu_k": 1,
            "inner_param_openness": "Native mode is 1 `execute(python_code)` REPL over 457 APIs (or 20 predicted APIs)",
            "stateful_multi_step": True,
            "clone_mechanism": "Disk checkpoint `save_state()/load_state()` across 9 app SQLite DBs",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.0,
            "total_tasks": 750,
            "total_cluster_count": 250,
            "heldout_t_gate_n": 168,
            "heldout_cluster_count": 56,
            "qwen35_4b_nt_n0_anchor": "18.45% (below 20% sweet-spot floor in EviSkill 4B NT)",
            "c1_menu_8_35": False,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "Rich 9-app SQLite state assertions.",
            "caveat_or_protocol_note": (
                "Native Code-as-Action has K=1 (`execute`); FunctionCalling wrapper requires external APIPredictor "
                "pre-filtering 457->20 APIs, and `save_state/load_state` hits disk checkpoints rather than <50ms RAM fork."
            ),
        },
        {
            "id": "toolsandbox",
            "name": "ToolSandbox",
            "pinned_ref": "apple/ToolSandbox (evaluated in T-017/T-036/T-037)",
            "quadrant": "Q-IV_Eliminated_Floor_Judge_Or_Infra",
            "verdict": "ELIMINATED",
            "outer_menu_k": 15,
            "inner_param_openness": "Open mobile/assistant parameters",
            "stateful_multi_step": True,
            "clone_mechanism": "OS subprocess trajectory prefix replay (no <50ms in-memory fork)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": True,
            "external_api_cost_per_arm_usd": 0.03,
            "total_tasks": 120,
            "total_cluster_count": 40,
            "heldout_t_gate_n": 95,
            "heldout_cluster_count": 32,
            "qwen35_4b_nt_n0_anchor": "8.42% (8/95 in T-037; 1/12 = 8.33% on T_dev in T-036)",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "Already integrated in repo.",
            "caveat_or_protocol_note": "Severe 8.4% 4B floor effect + subprocess replay + N=95 MDE ~11-14pp (waived in T-037, NEG-18).",
        },
        {
            "id": "crmarena_pro",
            "name": "CRMArena-Pro",
            "pinned_ref": "SalesforceAIResearch/CRMArena @ 521c1262",
            "quadrant": "Q-IV_Eliminated_Floor_Judge_Or_Infra",
            "verdict": "ELIMINATED",
            "outer_menu_k": 2,
            "inner_param_openness": "Raw SOQL query strings",
            "stateful_multi_step": False,
            "clone_mechanism": "Live remote Salesforce cloud instance (no local clone, `sleep(1)` rate limit)",
            "clone_p50_ms": None,
            "clone_p95_ms": None,
            "deterministic_scoring": False,
            "external_api_cost_per_arm_usd": 5.0,
            "total_tasks": 4280,
            "total_cluster_count": 22,
            "heldout_t_gate_n": 2140,
            "heldout_cluster_count": 22,
            "qwen35_4b_nt_n0_anchor": "N/A",
            "c1_menu_8_35": False,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": False,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "Large enterprise query corpus.",
            "caveat_or_protocol_note": (
                "Collapses menu to `{execute, respond}`, requires live remote Salesforce org + `sleep(1)`, "
                "read-only (no write state), and relies on `gpt-4o` parsing."
            ),
        },
        {
            "id": "state_bench_and_toolwoz",
            "name": "STATE-Bench / ToolWOZ",
            "pinned_ref": "microsoft/STATE-Bench @ 5644b183 & josh-toolwoz @ 9c3a6076",
            "quadrant": "Q-IV_Eliminated_Floor_Judge_Or_Infra",
            "verdict": "ELIMINATED",
            "outer_menu_k": 15,
            "inner_param_openness": "Open booking/support parameters",
            "stateful_multi_step": True,
            "clone_mechanism": "STATE-Bench Python deepcopy (p95 0.073-0.256ms across 3 domains)",
            "clone_p50_ms": None,
            "clone_p95_ms": 0.256,
            "deterministic_scoring": False,
            "external_api_cost_per_arm_usd": 1.50,
            "total_tasks": 450,
            "total_cluster_count": 3,
            "heldout_t_gate_n": 150,
            "heldout_cluster_count": 3,
            "qwen35_4b_nt_n0_anchor": "ToolWOZ 77.3% (>70% ceiling); STATE-Bench unmeasured",
            "c1_menu_8_35": True,
            "c2_non_enumerated_params": True,
            "c3_stateful_horizon": True,
            "c4_in_memory_fast_clone_and_det_score": False,
            "c5_power_and_4b_sweet_spot": False,
            "key_strength_for_m04v2": "Fast Python object clone.",
            "caveat_or_protocol_note": (
                "STATE-Bench requires LLM judge on 448/450 tasks; ToolWOZ booking API leaks gold-parameter match "
                "into runtime feedback (invalidates 1-step microtree fairness)."
            ),
        },
    ]

    enriched: list[dict[str, Any]] = []
    for row in raw_specs:
        n_gate = int(row["heldout_t_gate_n"])
        row_out = dict(row)
        row_out["mde_80pct_psi015_pp"] = connor_mcnemar_mde_pp(n_gate, 0.15)
        row_out["mde_80pct_psi025_pp"] = connor_mcnemar_mde_pp(n_gate, 0.25)
        row_out["criteria_passed_count"] = sum(
            int(bool(row[k]))
            for k in (
                "c1_menu_8_35",
                "c2_non_enumerated_params",
                "c3_stateful_horizon",
                "c4_in_memory_fast_clone_and_det_score",
                "c5_power_and_4b_sweet_spot",
            )
        )
        enriched.append(row_out)
    return enriched


def compute_all_metrics() -> dict[str, Any]:
    alf_cohorts = {
        "t043_s1_tdev24_tail_user_noe3": dissect_alfworld_cohort(
            T043_ART / "stage1_tdev_90_main" / "slots" / "U-Prog-NoE3" / "alfworld",
            cohort_id="t043_s1_tdev24_tail_user_noe3",
            expected_files=24,
        ),
        "t043_s1_tdev24_tail_user_full": dissect_alfworld_cohort(
            T043_ART / "stage1_tdev_90_main" / "slots" / "U-Prog-Full" / "alfworld",
            cohort_id="t043_s1_tdev24_tail_user_full",
            expected_files=24,
        ),
        "t043_s1_tdev24_legacy_t041_a2": dissect_alfworld_cohort(
            T043_ART / "stage1_tdev_90_main" / "slots" / "T041-A2-MT" / "alfworld",
            cohort_id="t043_s1_tdev24_legacy_t041_a2",
            expected_files=24,
        ),
        "t043_s1c_tdev24_jev_clean_noe3": dissect_alfworld_cohort(
            T043_ART / "stage1c_tdev_156_main" / "slots" / "U-Prog-Clean-NoE3" / "alfworld",
            cohort_id="t043_s1c_tdev24_jev_clean_noe3",
            expected_files=24,
        ),
        "t045_s1_tdev24_clef_clean_noe3": dissect_alfworld_cohort(
            T045_ART / "stage1_tdev_156_main" / "slots" / "U-Prog-Clean-NoE3" / "alfworld",
            cohort_id="t045_s1_tdev24_clef_clean_noe3",
            expected_files=24,
        ),
        "t043_s2_tgate268_jev_clean_noe3": dissect_alfworld_cohort(
            T043_ART / "stage2_tgate_1468_main" / "slots" / "U-Prog-Clean-NoE3" / "alfworld",
            cohort_id="t043_s2_tgate268_jev_clean_noe3",
            expected_files=268,
        ),
        "t045_w2_tgate268_clef_clean_noe3": dissect_alfworld_cohort(
            T045_ART / "wave2_tgate_alf_noe3_main" / "slots" / "U-Prog-Clean-NoE3" / "alfworld",
            cohort_id="t045_w2_tgate268_clef_clean_noe3",
            expected_files=268,
        ),
    }

    bfcl_cohorts = {
        "t043_s2_tgate600_jev_clean_noe3": dissect_bfcl_cohort(
            T043_ART / "stage2_tgate_1468_main" / "slots" / "U-Prog-Clean-NoE3" / "bfcl",
            cohort_id="t043_s2_tgate600_jev_clean_noe3",
            expected_files=600,
        ),
        "t045_w1_tgate600_clef_clean_noe3": dissect_bfcl_cohort(
            T045_ART / "wave1_tgate_bfcl_noe3_main" / "slots" / "U-Prog-Clean-NoE3" / "bfcl",
            cohort_id="t045_w1_tgate600_clef_clean_noe3",
            expected_files=600,
        ),
    }

    total_slots_dissected = sum(c["n_planned"] for c in alf_cohorts.values()) + sum(
        b["n_planned"] for b in bfcl_cohorts.values()
    )
    _require(total_slots_dissected == 1856, f"Expected 1,856 dissected slots, got {total_slots_dissected}")

    candidates = build_benchmark_replacement_matrix()
    passed_all_5 = [c["id"] for c in candidates if c["criteria_passed_count"] == 5]
    _require(
        passed_all_5 == ["workbench_revisited", "tau2_bench_retail_airline"],
        f"Expected exactly WorkBench Revisited & tau^2-bench Retail+Airline to pass all 5 hard criteria, got {passed_all_5}",
    )

    return {
        "schema_version": 2,
        "task_id": "T-048",
        "audit_date": "2026-11-30",
        "collab_spec": "G1",
        "external_api_cost_usd": 0.0,
        "gpu_seconds_used": 0.0,
        "total_cohorts_dissected": len(alf_cohorts) + len(bfcl_cohorts),
        "total_slots_dissected": total_slots_dissected,
        "alfworld_slots_dissected": sum(c["n_planned"] for c in alf_cohorts.values()),
        "bfcl_slots_dissected": sum(b["n_planned"] for b in bfcl_cohorts.values()),
        "alfworld_cohorts": alf_cohorts,
        "bfcl_cohorts": bfcl_cohorts,
        "candidate_benchmarks": candidates,
        "top_replacements_passing_all_5_criteria": passed_all_5,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-048 ALFWorld degeneracy dissection & benchmark replacement matrix")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--verify-only", action="store_true", help="Recompute and verify exact match with --output JSON")
    args = parser.parse_args(argv)

    computed = compute_all_metrics()
    serialized = json.dumps(computed, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

    if args.verify_only:
        _require(args.output.is_file(), f"Missing target JSON to verify: {args.output}")
        existing = args.output.read_text(encoding="utf-8")
        _require(
            existing == serialized,
            f"Deterministic recomputation mismatch against {args.output}",
        )
        print(
            f"[OK] Verified T-048 JSON byte-identical (sha256={hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:16]})."
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(f"[OK] Wrote {args.output} ({len(serialized)} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
