#!/usr/bin/env python3
"""Statistical & Mechanism Analyzer for T-045 (`M04-v2.3 Clean` on local `$0` `Cloudflare/clef` 27B).

Implements Independent Reviewer CP1 fixes (P1-3 fail-closed wave completion gate, P1-4 Clef vs Jev Exam III
funnel comparison + `multi_turn_miss_func_2` HTTP 400 audit, P1-5 honest request/queue latency
semantics and local-only `$0.00` scoping).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
for _p in (str(EXP_DIR), str(T043_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_t043_results as a43  # type: ignore  # noqa: E402
from t045_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    SSD_ROOT,
    load_tgate_manifest,
    load_verified_tdev_90_units,
)

T036_RUNS = SSD_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness" / "artifacts" / "runs"
T037_RUNS = SSD_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm" / "artifacts" / "runs"
T041_RUNS = SSD_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm" / "artifacts" / "runs"
T043_RUNS = SSD_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04" / "artifacts" / "runs"

BFCL_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)


def _load_t036_arm(run_dir: Path, arm: str) -> dict[str, dict[str, Any]]:
    arm_dir = arm.replace("+", "_")
    out: dict[str, dict[str, Any]] = {}
    base = run_dir / "slots" / arm_dir
    if not base.is_dir():
        return out
    for fp in sorted(base.rglob("*.json")):
        if fp.name.endswith(".dispatched.json"):
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        env = d.get("env")
        sid = d.get("slot_id")
        if env in ("bfcl", "alfworld") and sid:
            out[f"{env}::{sid}"] = d
    return out


def _assert_wave_complete(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    wave_name: str,
    allow_partial: bool = False,
) -> dict[str, int]:
    present = sum(1 for k in planned_keys if k in slots)
    missing = len(planned_keys) - present
    if missing > 0 and not allow_partial:
        raise RuntimeError(
            f"INCOMPLETE_WAVE_COHORT ({wave_name}): {present}/{len(planned_keys)} present "
            f"({missing} missing). Pass --allow-partial only for interim diagnostics."
        )
    return {"planned": len(planned_keys), "present": present, "missing": missing}


def _summarize_cohort(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    label: str = "",
    is_local_zero_api: bool = False,
) -> dict[str, Any]:
    n_plan = len(planned_keys)
    n_present = 0
    n_ok = 0
    n_pass = 0
    n_mce = 0
    n_err = 0
    scored_wall: list[float] = []
    scored_vllm_req: list[float] = []
    scored_judge_req: list[float] = []
    scored_steps: list[int] = []
    scored_intv: list[int] = []
    scored_jhttp: list[int] = []
    tot_vllm_req = 0.0
    tot_judge_req_sec = 0.0
    tot_wall_sec = 0.0
    tot_prompt_tok = 0
    tot_comp_tok = 0
    v23_elites = 0
    v23_exam3 = 0
    status_counts: Counter[str] = Counter()

    for k in planned_keys:
        rec = slots.get(k)
        if rec is None:
            status_counts["absent"] += 1
            continue
        n_present += 1
        st = str(rec.get("status") or "unknown")
        status_counts[st] += 1
        tm = rec.get("timing") or {}
        tok = rec.get("tokens") or {}
        tot_wall_sec += float(tm.get("wall_sec") or 0.0)
        tot_vllm_req += float(tm.get("vllm_sum_req_sec") or tm.get("vllm_sec") or 0.0)
        tot_judge_req_sec += float(tm.get("judge_sec") or 0.0)
        tot_prompt_tok += int(tok.get("vllm_prompt_tokens") or 0)
        tot_comp_tok += int(tok.get("vllm_completion_tokens") or 0)
        v23_elites += int(rec.get("v23_skipped_non_allowed_elites") or 0)
        v23_exam3 += int(rec.get("v23_skipped_non_allowed_exam3") or 0)

        if st == "ok" and bool(rec.get("scored")):
            n_ok += 1
            if rec.get("task_success"):
                n_pass += 1
            scored_wall.append(float(tm.get("wall_sec") or 0.0))
            scored_vllm_req.append(float(tm.get("vllm_sum_req_sec") or tm.get("vllm_sec") or 0.0))
            scored_judge_req.append(float(tm.get("judge_sec") or 0.0))
            scored_steps.append(int(rec.get("steps") or 0))
            scored_intv.append(int(rec.get("interventions") or 0))
            scored_jhttp.append(int(rec.get("judge_http_calls_total") or rec.get("judge_calls_total") or 0))
        elif st == "model_contract_error":
            n_mce += 1
        else:
            n_err += 1

    totals: dict[str, Any] = {
        "total_wall_sec": round(tot_wall_sec, 1),
        "total_4b_req_sec": round(tot_vllm_req, 1),
        "total_judge_req_sec": round(tot_judge_req_sec, 1),
        "total_prompt_tokens": tot_prompt_tok,
        "total_completion_tokens": tot_comp_tok,
        "v23_skipped_non_allowed_elites": v23_elites,
        "v23_skipped_non_allowed_exam3": v23_exam3,
        "external_api_cost_usd": 0.0 if is_local_zero_api else None,
    }
    return {
        "label": label,
        "n_planned": n_plan,
        "n_present": n_present,
        "n_ok": n_ok,
        "n_pass": n_pass,
        "itt_rate": round(n_pass / max(1, n_plan), 4),
        "itt_pct": round(n_pass / max(1, n_plan) * 100.0, 2),
        "n_mce": n_mce,
        "n_err": n_err,
        "status_counts": dict(status_counts),
        "scored_means": {
            "n_scored": len(scored_wall),
            "mean_wall_sec": round(sum(scored_wall) / max(1, len(scored_wall)), 2),
            "mean_4b_req_sec": round(sum(scored_vllm_req) / max(1, len(scored_vllm_req)), 2),
            "mean_judge_req_sec": round(sum(scored_judge_req) / max(1, len(scored_judge_req)), 2),
            "mean_steps": round(sum(scored_steps) / max(1, len(scored_steps)), 2),
            "mean_interventions": round(sum(scored_intv) / max(1, len(scored_intv)), 2),
            "mean_judge_http_calls": round(sum(scored_jhttp) / max(1, len(scored_jhttp)), 2),
        },
        "attempted_means_over_planned": {
            "n_planned": n_plan,
            "mean_wall_sec": round(tot_wall_sec / max(1, n_plan), 2),
            "mean_4b_req_sec": round(tot_vllm_req / max(1, n_plan), 2),
            "mean_judge_req_sec": round(tot_judge_req_sec / max(1, n_plan), 2),
        },
        "attempted_totals": totals,
    }


def _summarize_split(
    slots: Mapping[str, Mapping[str, Any]],
    bfcl_keys: Sequence[str],
    alf_keys: Sequence[str],
    *,
    label: str,
    is_local_zero_api: bool = False,
) -> dict[str, Any]:
    all_keys = list(bfcl_keys) + list(alf_keys)
    by_cat = {}
    for cat in BFCL_CATEGORIES:
        ckeys = [k for k in bfcl_keys if k.startswith(f"bfcl::{cat}__")]
        if ckeys:
            by_cat[cat] = _summarize_cohort(
                slots, ckeys, label=f"{label}:{cat}", is_local_zero_api=is_local_zero_api
            )
    return {
        "combined": _summarize_cohort(
            slots, all_keys, label=f"{label}:combined", is_local_zero_api=is_local_zero_api
        ),
        "bfcl": _summarize_cohort(
            slots, bfcl_keys, label=f"{label}:bfcl", is_local_zero_api=is_local_zero_api
        ),
        "bfcl_by_category": by_cat,
        "alfworld": _summarize_cohort(
            slots, alf_keys, label=f"{label}:alfworld", is_local_zero_api=is_local_zero_api
        ),
    }


def audit_v23_miss_func_2_http400(
    arm_slots_map: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    bfcl_keys: Sequence[str],
) -> dict[str, Any]:
    """Explicit P1-4 audit of `multi_turn_miss_func_2` outcomes and zero vLLM HTTP 400 across all BFCL slots."""
    target_keys = sorted(k for k in bfcl_keys if k.endswith("__multi_turn_miss_func_2"))
    by_arm: dict[str, Any] = {}
    for arm_name, smap in arm_slots_map.items():
        if not smap:
            continue
        any_http400_all_bfcl = 0
        http400_ctx_overflow = 0
        http400_tool_choice_or_other = 0
        total_v23_elites = 0
        total_v23_exam3 = 0
        for k in bfcl_keys:
            rec = smap.get(k)
            if not rec:
                continue
            err_s = str(rec.get("error") or "")
            if "HTTP 400" in err_s or "vLLM HTTP 400" in err_s:
                any_http400_all_bfcl += 1
                if "maximum context length" in err_s or "196608" in err_s:
                    http400_ctx_overflow += 1
                else:
                    http400_tool_choice_or_other += 1
            total_v23_elites += int(rec.get("v23_skipped_non_allowed_elites") or 0)
            total_v23_exam3 += int(rec.get("v23_skipped_non_allowed_exam3") or 0)

        mf2_rows = []
        for k in target_keys:
            rec = smap.get(k)
            if rec is None:
                mf2_rows.append({"slot_key": k, "status": "absent", "has_vllm_http_400": None})
            else:
                err_s = str(rec.get("error") or "")
                mf2_rows.append(
                    {
                        "slot_key": k,
                        "status": rec.get("status"),
                        "scored": bool(rec.get("scored")),
                        "task_success": bool(rec.get("task_success")),
                        "has_vllm_http_400": ("HTTP 400" in err_s),
                        "v23_skipped_non_allowed_elites": int(rec.get("v23_skipped_non_allowed_elites") or 0),
                        "v23_skipped_non_allowed_exam3": int(rec.get("v23_skipped_non_allowed_exam3") or 0),
                        "error_preview": err_s[:240] if err_s else None,
                    }
                )
        by_arm[arm_name] = {
            "all_bfcl_vllm_http_400_count": any_http400_all_bfcl,
            "all_bfcl_vllm_http_400_ctx_overflow_196608": http400_ctx_overflow,
            "all_bfcl_vllm_http_400_tool_choice_or_other": http400_tool_choice_or_other,
            "all_bfcl_v23_skipped_non_allowed_elites": total_v23_elites,
            "all_bfcl_v23_skipped_non_allowed_exam3": total_v23_exam3,
            "multi_turn_miss_func_2_slots": mf2_rows,
        }
    return by_arm


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-045 M04-v2.3 Clean Clef-27B results (T_dev & T_gate)")
    ap.add_argument("--tdev-run-dir", type=Path, default=None)
    ap.add_argument("--wave1-bfcl-noe3-dir", type=Path, default=None)
    ap.add_argument("--wave2-alf-noe3-dir", type=Path, default=None)
    ap.add_argument("--wave3-bfcl-full-dir", type=Path, default=None)
    ap.add_argument("--allow-partial", action="store_true", help="Allow incomplete wave cohorts for interim check only")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {
        "schema_version": "t045-analysis-summary-v2",
        "judge_slug": FROZEN_JUDGE_SLUG,
        "local_t045_external_api_cost_usd": 0.0,
    }

    # ---- Stage 1: T_dev 156 ----
    if args.tdev_run_dir and args.tdev_run_dir.is_dir():
        units = load_verified_tdev_90_units()
        bfcl_66 = [f"bfcl::{sid}" for sid in units["bfcl"]]
        alf_24 = [f"alfworld::{tid}__s1" for tid in units["alfworld"]]
        all_90 = bfcl_66 + alf_24

        tdev_noe3 = a43._load_arm_slots_from_run(args.tdev_run_dir, "U-Prog-Clean-NoE3")
        tdev_full_bfcl = a43._load_arm_slots_from_run(args.tdev_run_dir, "U-Prog-Clean-Full")
        _assert_wave_complete(tdev_noe3, all_90, wave_name="stage1_tdev_noe3_90", allow_partial=args.allow_partial)
        _assert_wave_complete(
            tdev_full_bfcl, bfcl_66, wave_name="stage1_tdev_full_bfcl66", allow_partial=args.allow_partial
        )
        tdev_full_synth = {**tdev_full_bfcl, **{k: v for k, v in tdev_noe3.items() if k.startswith("alfworld::")}}

        ref_tdev_n0 = _load_t036_arm(T036_RUNS / "wave1_clef27b_tdev", "N0")
        ref_tdev_clef_a2 = _load_t036_arm(T036_RUNS / "wave1_clef27b_tdev", "A2+MT-Judge")
        ref_tdev_think_t1 = a43._load_arm_slots_from_run(T043_RUNS / "stage0_tdev_90_main", "B4-Think-T1")
        ref_tdev_jev_noe3 = a43._load_arm_slots_from_run(T043_RUNS / "stage1c_tdev_156_main", "U-Prog-Clean-NoE3")
        ref_tdev_jev_full_bfcl = a43._load_arm_slots_from_run(T043_RUNS / "stage1c_tdev_156_main", "U-Prog-Clean-Full")

        out["stage1_tdev"] = {
            "run_dir": str(args.tdev_run_dir),
            "arms": {
                "Clef27B_Clean_NoE3": _summarize_split(
                    tdev_noe3, bfcl_66, alf_24, label="Clef27B_Clean_NoE3", is_local_zero_api=True
                ),
                "Clef27B_Clean_Full_independent_bfcl": _summarize_cohort(
                    tdev_full_bfcl, bfcl_66, label="Clef27B_Clean_Full:bfcl66", is_local_zero_api=True
                ),
                "Clef27B_Clean_Full_shared_alf": _summarize_split(
                    tdev_full_synth, bfcl_66, alf_24, label="Clef27B_Clean_Full_shared_alf", is_local_zero_api=True
                ),
                "Ref_N0_T036": _summarize_split(
                    ref_tdev_n0, bfcl_66, alf_24, label="Ref_N0_T036", is_local_zero_api=False
                ),
                "Ref_Clef27B_A2MT_T036": _summarize_split(
                    ref_tdev_clef_a2, bfcl_66, alf_24, label="Ref_Clef27B_A2MT_T036", is_local_zero_api=False
                ),
                "Ref_B4_Think_T1": _summarize_split(
                    ref_tdev_think_t1, bfcl_66, alf_24, label="Ref_B4_Think_T1", is_local_zero_api=False
                ),
                "Ref_Jev_Clean_NoE3": _summarize_split(
                    ref_tdev_jev_noe3, bfcl_66, alf_24, label="Ref_Jev_Clean_NoE3", is_local_zero_api=False
                ),
                "Ref_Jev_Clean_Full_bfcl66": _summarize_cohort(
                    ref_tdev_jev_full_bfcl, bfcl_66, label="Ref_Jev_Clean_Full:bfcl66", is_local_zero_api=False
                ),
            },
            "paired_tdev_90": {
                "Clef_NoE3_vs_Clef_A2MT": a43.compute_paired_itt_diff(tdev_noe3, ref_tdev_clef_a2, all_90),
                "Clef_NoE3_vs_B4_Think_T1": a43.compute_paired_itt_diff(tdev_noe3, ref_tdev_think_t1, all_90),
                "Clef_NoE3_vs_Jev_NoE3": a43.compute_paired_itt_diff(tdev_noe3, ref_tdev_jev_noe3, all_90),
                "Clef_Full_vs_Clef_NoE3_bfcl66": a43.compute_paired_itt_diff(tdev_full_bfcl, tdev_noe3, bfcl_66),
            },
            "miss_func_tdev_22": a43.analyze_miss_func_organic_wakeup(
                {
                    "Clef27B_Clean_NoE3": tdev_noe3,
                    "Clef27B_Clean_Full": tdev_full_bfcl,
                    "Ref_Jev_Clean_NoE3": ref_tdev_jev_noe3,
                },
                allowed_keys=set(bfcl_66),
            ),
            "exam3_funnel_tdev_bfcl66": {
                "Clef27B_Clean_Full": a43._analyze_exam3_mechanics(
                    tdev_full_bfcl, include_by_category=True, allowed_keys=set(bfcl_66)
                ),
                "Ref_Jev_Clean_Full_T043": a43._analyze_exam3_mechanics(
                    ref_tdev_jev_full_bfcl, include_by_category=True, allowed_keys=set(bfcl_66)
                ),
            },
        }

    # ---- Stage 2: T_gate 1,468 (P1-3 fail-closed wave completion gate) ----
    if args.wave1_bfcl_noe3_dir or args.wave2_alf_noe3_dir or args.wave3_bfcl_full_dir:
        m = load_tgate_manifest()
        bfcl_600 = [f"bfcl::{s['slot_id']}" for s in m["environments"]["bfcl"]["slots"]]
        alf_268 = [f"alfworld::{s['slot_id']}" for s in m["environments"]["alfworld"]["slots"]]
        all_868 = bfcl_600 + alf_268
        mf_150 = [k for k in bfcl_600 if k.startswith("bfcl::multi_turn_miss_func__")]

        has_w1 = bool(args.wave1_bfcl_noe3_dir and args.wave1_bfcl_noe3_dir.is_dir())
        has_w2 = bool(args.wave2_alf_noe3_dir and args.wave2_alf_noe3_dir.is_dir())
        has_w3 = bool(args.wave3_bfcl_full_dir and args.wave3_bfcl_full_dir.is_dir())
        if not (has_w1 and has_w2 and has_w3) and not args.allow_partial:
            raise RuntimeError(
                f"INCOMPLETE_TGATE_WAVES: wave1={has_w1}, wave2={has_w2}, wave3={has_w3}. "
                "All three T_gate waves are required for final confirmatory analysis (or pass --allow-partial)."
            )

        clef_noe3_bfcl = (
            a43._load_arm_slots_from_run(args.wave1_bfcl_noe3_dir, "U-Prog-Clean-NoE3") if has_w1 else {}
        )
        clef_noe3_alf = (
            a43._load_arm_slots_from_run(args.wave2_alf_noe3_dir, "U-Prog-Clean-NoE3") if has_w2 else {}
        )
        clef_full_bfcl = (
            a43._load_arm_slots_from_run(args.wave3_bfcl_full_dir, "U-Prog-Clean-Full") if has_w3 else {}
        )

        wave_completeness: dict[str, Any] = {}
        if has_w1:
            wave_completeness["wave1_bfcl_noe3"] = _assert_wave_complete(
                clef_noe3_bfcl, bfcl_600, wave_name="wave1_bfcl_noe3", allow_partial=args.allow_partial
            )
        if has_w2:
            wave_completeness["wave2_alf_noe3"] = _assert_wave_complete(
                clef_noe3_alf, alf_268, wave_name="wave2_alf_noe3", allow_partial=args.allow_partial
            )
        if has_w3:
            wave_completeness["wave3_bfcl_full"] = _assert_wave_complete(
                clef_full_bfcl, bfcl_600, wave_name="wave3_bfcl_full", allow_partial=args.allow_partial
            )

        clef_noe3_all = {**clef_noe3_bfcl, **clef_noe3_alf}
        clef_full_synth = {**clef_full_bfcl, **clef_noe3_alf}

        ref_n0 = a43._load_arm_slots_from_run(T037_RUNS / "wave0_n0", "N0")
        ref_clef_a2 = {
            **a43._load_arm_slots_from_run(T037_RUNS / "wave_a1_bfcl_a2", "A2+MT-Judge"),
            **a43._load_arm_slots_from_run(T037_RUNS / "wave_b1_alf_a2", "A2+MT-Judge"),
        }
        ref_think_t1 = a43._load_arm_slots_from_run(T043_RUNS / "stage0_tgate_868_main", "B4-Think-T1")
        ref_jev_noe3 = a43._load_arm_slots_from_run(T043_RUNS / "stage2_tgate_1468_main", "U-Prog-Clean-NoE3")
        ref_jev_full_bfcl = a43._load_arm_slots_from_run(T043_RUNS / "stage2_tgate_1468_main", "U-Prog-Clean-Full")
        ref_jev_full_synth = {
            **ref_jev_full_bfcl,
            **{k: v for k, v in ref_jev_noe3.items() if k.startswith("alfworld::")},
        }
        ref_jev_a2 = {
            **a43._load_arm_slots_from_run(T041_RUNS / "wave1_bfcl_a2_a1", "A2+MT-Judge"),
            **a43._load_arm_slots_from_run(T041_RUNS / "wave2_alf_a2_a1", "A2+MT-Judge"),
        }

        arms_out: dict[str, Any] = {
            "Ref_N0_T037": _summarize_split(ref_n0, bfcl_600, alf_268, label="Ref_N0_T037", is_local_zero_api=False),
            "Ref_B4_Think_T1": _summarize_split(
                ref_think_t1, bfcl_600, alf_268, label="Ref_B4_Think_T1", is_local_zero_api=False
            ),
            "Ref_Clef27B_A2MT_T037": _summarize_split(
                ref_clef_a2, bfcl_600, alf_268, label="Ref_Clef27B_A2MT_T037", is_local_zero_api=False
            ),
            "Ref_Jev_A2MT_T041": _summarize_split(
                ref_jev_a2, bfcl_600, alf_268, label="Ref_Jev_A2MT_T041", is_local_zero_api=False
            ),
            "Ref_Jev_Clean_NoE3_T043": _summarize_split(
                ref_jev_noe3, bfcl_600, alf_268, label="Ref_Jev_Clean_NoE3_T043", is_local_zero_api=False
            ),
            "Ref_Jev_Clean_Full_T043": _summarize_split(
                ref_jev_full_synth, bfcl_600, alf_268, label="Ref_Jev_Clean_Full_T043", is_local_zero_api=False
            ),
        }
        paired_out: dict[str, Any] = {}
        if has_w1:
            arms_out["Clef27B_Clean_NoE3_bfcl600"] = _summarize_cohort(
                clef_noe3_bfcl, bfcl_600, label="Clef27B_Clean_NoE3:bfcl600", is_local_zero_api=True
            )
            paired_out["Clef_NoE3_vs_B4_Think_T1_bfcl600"] = a43.compute_paired_itt_diff(
                clef_noe3_bfcl, ref_think_t1, bfcl_600
            )
            paired_out["Clef_NoE3_vs_Clef_A2MT_bfcl600"] = a43.compute_paired_itt_diff(
                clef_noe3_bfcl, ref_clef_a2, bfcl_600
            )
            paired_out["Clef_NoE3_vs_B4_Think_T1_mf150"] = a43.compute_paired_itt_diff(
                clef_noe3_bfcl, ref_think_t1, mf_150
            )
            paired_out["Clef_NoE3_vs_Clef_A2MT_mf150"] = a43.compute_paired_itt_diff(
                clef_noe3_bfcl, ref_clef_a2, mf_150
            )
            paired_out["Clef_NoE3_vs_Jev_NoE3_bfcl600"] = a43.compute_paired_itt_diff(
                clef_noe3_bfcl, ref_jev_noe3, bfcl_600
            )
        if has_w2:
            arms_out["Clef27B_Clean_NoE3_alf268"] = _summarize_cohort(
                clef_noe3_alf, alf_268, label="Clef27B_Clean_NoE3:alf268", is_local_zero_api=True
            )
            paired_out["Clef_NoE3_vs_B4_Think_T1_alf268"] = a43.compute_paired_itt_diff(
                clef_noe3_alf, ref_think_t1, alf_268
            )
            paired_out["Clef_NoE3_vs_Clef_A2MT_alf268"] = a43.compute_paired_itt_diff(
                clef_noe3_alf, ref_clef_a2, alf_268
            )
            paired_out["Clef_NoE3_vs_Jev_NoE3_alf268"] = a43.compute_paired_itt_diff(
                clef_noe3_alf, ref_jev_noe3, alf_268
            )
        if has_w1 and has_w2:
            arms_out["Clef27B_Clean_NoE3"] = _summarize_split(
                clef_noe3_all, bfcl_600, alf_268, label="Clef27B_Clean_NoE3", is_local_zero_api=True
            )
            paired_out["Clef_NoE3_vs_B4_Think_T1_868"] = a43.compute_paired_itt_diff(
                clef_noe3_all, ref_think_t1, all_868
            )
            paired_out["Clef_NoE3_vs_Clef_A2MT_868"] = a43.compute_paired_itt_diff(
                clef_noe3_all, ref_clef_a2, all_868
            )
            paired_out["Clef_NoE3_vs_N0_868"] = a43.compute_paired_itt_diff(clef_noe3_all, ref_n0, all_868)
            paired_out["Clef_NoE3_vs_Jev_NoE3_868"] = a43.compute_paired_itt_diff(
                clef_noe3_all, ref_jev_noe3, all_868
            )
            paired_out["Clef_NoE3_vs_Jev_A2MT_868"] = a43.compute_paired_itt_diff(
                clef_noe3_all, ref_jev_a2, all_868
            )
        if has_w3:
            arms_out["Clef27B_Clean_Full_independent_bfcl600"] = _summarize_cohort(
                clef_full_bfcl, bfcl_600, label="Clef27B_Clean_Full:bfcl600", is_local_zero_api=True
            )
            paired_out["Clef_Full_vs_Clef_A2MT_bfcl600"] = a43.compute_paired_itt_diff(
                clef_full_bfcl, ref_clef_a2, bfcl_600
            )
            paired_out["Clef_Full_vs_Jev_Full_bfcl600"] = a43.compute_paired_itt_diff(
                clef_full_bfcl, ref_jev_full_bfcl, bfcl_600
            )
            if has_w1:
                paired_out["Clef_Full_vs_Clef_NoE3_bfcl600"] = a43.compute_paired_itt_diff(
                    clef_full_bfcl, clef_noe3_bfcl, bfcl_600
                )
        if has_w2 and has_w3:
            arms_out["Clef27B_Clean_Full_shared_alf"] = _summarize_split(
                clef_full_synth, bfcl_600, alf_268, label="Clef27B_Clean_Full_shared_alf", is_local_zero_api=True
            )
            paired_out["Clef_Full_vs_B4_Think_T1_868"] = a43.compute_paired_itt_diff(
                clef_full_synth, ref_think_t1, all_868
            )
            paired_out["Clef_Full_vs_Clef_A2MT_868"] = a43.compute_paired_itt_diff(
                clef_full_synth, ref_clef_a2, all_868
            )

        mf_arms: dict[str, Mapping[str, Any]] = {
            "Ref_Clef27B_A2MT_T037": ref_clef_a2,
            "Ref_Jev_Clean_NoE3_T043": ref_jev_noe3,
        }
        if has_w1:
            mf_arms["Clef27B_Clean_NoE3"] = clef_noe3_bfcl
        if has_w3:
            mf_arms["Clef27B_Clean_Full"] = clef_full_bfcl

        e3_funnel_out: dict[str, Any] = {
            "Ref_Jev_Clean_Full_T043": a43._analyze_exam3_mechanics(
                ref_jev_full_bfcl, include_by_category=True, allowed_keys=set(bfcl_600)
            )
        }
        if has_w3:
            e3_funnel_out["Clef27B_Clean_Full"] = a43._analyze_exam3_mechanics(
                clef_full_bfcl, include_by_category=True, allowed_keys=set(bfcl_600)
            )

        # Post-hoc exploratory stratification: partition BFCL 600 by frozen T-043 Ref_Jev_Clean_NoE3
        # per-slot max 4B draft prompt_tokens <= 16,384 (567) vs > 16,384 (33, all in long_context).
        # Also explicitly audit ALFWorld 268 4B draft prompt_tokens (not assumed <= 16,384!).
        bfcl_le16k: list[str] = []
        bfcl_gt16k: list[str] = []
        lc_le16k: list[str] = []
        lc_gt16k: list[str] = []
        bfcl_ref_missing_usage = 0
        for k in bfcl_600:
            ref_rec = ref_jev_noe3.get(k) or {}
            pts = [
                int((st.get("draft_a0_usage") or {}).get("prompt_tokens") or 0)
                for st in (ref_rec.get("step_traces") or [])
            ]
            mx_ptok = max(pts, default=0)
            if mx_ptok == 0:
                bfcl_ref_missing_usage += 1
            if mx_ptok > 16384:
                bfcl_gt16k.append(k)
                if k.startswith("bfcl::multi_turn_long_context__"):
                    lc_gt16k.append(k)
            else:
                bfcl_le16k.append(k)
                if k.startswith("bfcl::multi_turn_long_context__"):
                    lc_le16k.append(k)
        alf_ref_gt16k_4b_ptok = 0
        alf_t045_gt16k_4b_ptok = 0
        for k in alf_268:
            r_ref = ref_jev_noe3.get(k) or {}
            if max((int((st.get("draft_a0_usage") or {}).get("prompt_tokens") or 0) for st in (r_ref.get("step_traces") or [])), default=0) > 16384:
                alf_ref_gt16k_4b_ptok += 1
            r_45 = clef_noe3_alf.get(k) or {}
            if max((int((st.get("draft_a0_usage") or {}).get("prompt_tokens") or 0) for st in (r_45.get("step_traces") or [])), default=0) > 16384:
                alf_t045_gt16k_4b_ptok += 1
        all_excl_bfcl_gt16k = bfcl_le16k + alf_268

        def _strat_counts(smap: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
            n_p = len(keys)
            n_pass = sum(1 for k in keys if (smap.get(k) or {}).get("status") == "ok" and (smap.get(k) or {}).get("task_success"))
            n_err = sum(1 for k in keys if (smap.get(k) or {}).get("status") not in ("ok", "model_contract_error"))
            return {"n_planned": n_p, "n_pass": n_pass, "itt_pct": round(n_pass / max(1, n_p) * 100.0, 2), "n_err": n_err}

        strat_arms = {
            "Ref_N0_T037": ref_n0,
            "Ref_B4_Think_T1": ref_think_t1,
            "Ref_Clef27B_A2MT_T037": ref_clef_a2,
            "Ref_Jev_A2MT_T041": ref_jev_a2,
            "Ref_Jev_Clean_NoE3_T043": ref_jev_noe3,
            "Ref_Jev_Clean_Full_T043": ref_jev_full_synth,
            "Clef27B_Clean_NoE3": clef_noe3_all,
            "Clef27B_Clean_Full_shared_alf": clef_full_synth,
        }
        trunc_strat = {
            "note": (
                "Post-hoc exploratory stratification splitting BFCL 600 by frozen T-043 Ref_Jev_Clean_NoE3 "
                "4B draft max_prompt_tokens <= 16384 (567) vs > 16384 (33, all in multi_turn_long_context). "
                "The 835-slot cohort combines BFCL <=16k (567) + all ALFWorld (268); ALFWorld 4B prompt_tokens "
                "can exceed 16,384 on long multi-step episodes (measured below) without triggering HTTP 400 loops, "
                "so the 835 cohort is specifically 'excluding the 33 >16k BFCL long_context slots', not a guarantee "
                "of zero truncation on ALFWorld. cluster_sign_flip_p tests equal-cluster-weight sum of per-task_id "
                "mean differences (analyze_t043_results.py:L183)."
            ),
            "counts": {
                "bfcl_le16k": len(bfcl_le16k),
                "bfcl_gt16k": len(bfcl_gt16k),
                "bfcl_ref_missing_usage": bfcl_ref_missing_usage,
                "long_context_le16k": len(lc_le16k),
                "long_context_gt16k": len(lc_gt16k),
                "alfworld_ref_gt16k_4b_ptok": alf_ref_gt16k_4b_ptok,
                "alfworld_t045_gt16k_4b_ptok": alf_t045_gt16k_4b_ptok,
                "combined_excl_bfcl_gt16k": len(all_excl_bfcl_gt16k),
            },
            "by_arm": {
                name: {
                    "combined_excl_bfcl_gt16k": _strat_counts(smap, all_excl_bfcl_gt16k),
                    "bfcl_le16k": _strat_counts(smap, bfcl_le16k),
                    "long_context_le16k": _strat_counts(smap, lc_le16k),
                    "long_context_gt16k": _strat_counts(smap, lc_gt16k),
                }
                for name, smap in strat_arms.items()
            },
            "paired_stratified": (
                {
                    "Clef_NoE3_vs_Jev_NoE3_bfcl_le16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_jev_noe3, bfcl_le16k),
                    "Clef_NoE3_vs_Jev_NoE3_combined_excl_bfcl_gt16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_jev_noe3, all_excl_bfcl_gt16k),
                    "Clef_NoE3_vs_Clef_A2MT_bfcl_le16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_clef_a2, bfcl_le16k),
                    "Clef_NoE3_vs_Clef_A2MT_combined_excl_bfcl_gt16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_clef_a2, all_excl_bfcl_gt16k),
                    "Clef_Full_vs_Jev_Full_combined_excl_bfcl_gt16k": a43.compute_paired_itt_diff(clef_full_synth, ref_jev_full_synth, all_excl_bfcl_gt16k),
                    "Clef_NoE3_vs_Clef_A2MT_gt16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_clef_a2, bfcl_gt16k),
                    "Clef_NoE3_vs_Jev_NoE3_gt16k": a43.compute_paired_itt_diff(clef_noe3_all, ref_jev_noe3, bfcl_gt16k),
                }
                if (has_w1 and has_w2 and has_w3)
                else {}
            ),
        }

        out["stage2_tgate"] = {
            "confirmatory_complete": bool(has_w1 and has_w2 and has_w3 and not args.allow_partial),
            "wave_completeness": wave_completeness,
            "wave_dirs": {
                "wave1_bfcl_noe3": str(args.wave1_bfcl_noe3_dir) if has_w1 else None,
                "wave2_alf_noe3": str(args.wave2_alf_noe3_dir) if has_w2 else None,
                "wave3_bfcl_full": str(args.wave3_bfcl_full_dir) if has_w3 else None,
            },
            "arms": arms_out,
            "paired_tgate": paired_out,
            "paired_tgate_bfcl_by_category_Full_vs_NoE3": (
                {
                    cat: a43.compute_paired_itt_diff(
                        clef_full_bfcl,
                        clef_noe3_bfcl,
                        [k for k in bfcl_600 if k.startswith(f"bfcl::{cat}__")],
                    )
                    for cat in BFCL_CATEGORIES
                }
                if (has_w1 and has_w3)
                else {}
            ),
            "miss_func_tgate_150": a43.analyze_miss_func_organic_wakeup(mf_arms, allowed_keys=set(bfcl_600)),
            "exam3_funnel_tgate_bfcl600": e3_funnel_out,
            "v23_miss_func_2_http400_audit": audit_v23_miss_func_2_http400(
                {"Clef27B_Clean_NoE3": clef_noe3_bfcl, "Clef27B_Clean_Full": clef_full_bfcl},
                bfcl_keys=bfcl_600,
            ),
            "posthoc_truncation_16k_stratification": trunc_strat,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote T-045 analysis summary -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
