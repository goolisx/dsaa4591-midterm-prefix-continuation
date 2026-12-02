#!/usr/bin/env python3
"""Unified 6-Scale x 4-Rung (`14,400` BFCL Slots) Statistical, Mechanism & Ledger Analyzer for T-051.

Strictly implements S1.5 `approved_design_spec.md` (`d16948ec...`) §1.1 & §2.4.2:
- Fail-closed completion gate across:
  1. `2,400` newly executed `T-051` slots (`qwen3.5-35b-a3b-awq`, `qwen3.5-27b-awq` x `ExecJudge-NoE3`, `ExecJudge-JevMT-NoE3`)
  2. `4,800` read-only `T-050` slots (`0.8b`, `2b`, `4b`, `9b` x `ExecJudge-NoE3`, `ExecJudge-JevMT-NoE3`)
  3. `7,200` read-only `T-037`/`T-043`/`T-047` frozen `N0` & `U-Prog-Clean-NoE3` anchors across all 6 scales
  = `14,400` paired `BFCL 600` slots (`3,600/3,600` slot-by-slot telescopic identity checks).
- Asserts all 12 frozen `N0`/`Jev-NoE3` pass counts AND all 8 frozen `T-050` `ExecJudge`/`JevMT` pass counts,
  `325` BFCL task clusters, `183` scenario clusters, boolean `task_success`, `+ 0.0` zero-sign normalization,
  and 8-decimal WAL ledger closure (including `total_refused_400_long_ctx_retry`).
- Reports exact two-sided McNemar p, `325`-task & `183`-scenario sign-flip p (`20,000` perms, `seed=20261130`),
  and BOTH 2-new-tier (`m=2`) AND full 6-tier (`m=6`) Holm-Bonferroni multiplicity corrections across
  `BFCL 600`, `BFCL 506` (zero task overlap), `BFCL 372` (zero scenario overlap), `<=16k (567)` / `>16k (33)`,
  4 subcategories, `miss_func 150` wakeup funnel, and MCE cause breakdown.
"""

from __future__ import annotations
import os

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
SSD_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data"))
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
for _p in (str(EXP_DIR), str(T050_DIR), str(T047_DIR), str(T043_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_t043_results as a43  # type: ignore  # noqa: E402
from analyze_t047_scaling import (  # type: ignore  # noqa: E402
    _cluster_sign_flip_p_unrounded,
    _strict_slot_outcome,
    cluster_clopper_pearson_95,
    holm_bonferroni,
    load_verified_miss_func_heldout_tools,
    load_verified_t023_reference,
)
from t050_jev_gateway import scan_ledger_unmatched_sent  # type: ignore  # noqa: E402
from t051_frozen_guard import (  # noqa: E402
    ALL_SIX_TIERS,
    APPROVED_SPEC_SHA256,
    DEFAULT_SELF_CALIBRATION_PATH,
    EXECUTOR_REGISTRY,
    FROZEN_JEV_SLUG,
    REPORT_DIR,
    T043_JEV_CALIBRATION_SHA256,
    T050_SELF_CALIBRATION_PATH,
    T050_SELF_CALIBRATION_SHA256,
    T050_TIERS,
    T051_ARMS,
    T051_TIERS,
    load_tgate_bfcl_manifest,
    load_verified_self_judge_profile,
    load_verified_tdev_bfcl_66,
    sha256_file,
    validate_slot_record_identity,
    verify_frozen_assets,
)

DEFAULT_T051_RUNS = EXP_DIR / "artifacts" / "runs"
DEFAULT_T051_LEDGER = EXP_DIR / "artifacts" / "online_ledger" / "jev_ledger.jsonl"
DEFAULT_T051_UHOLD = EXP_DIR / "artifacts" / "online_ledger" / "jev_unknown_holds.jsonl"
DEFAULT_SUMMARY_OUT = REPORT_DIR / "t051_full6_ablation_summary.json"

T050_RUNS_ROOT = (
    SSD_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation" / "artifacts" / "runs"
)
T050_LEDGER_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261130-t050-protocol-and-mt-ablation"
    / "artifacts"
    / "online_ledger"
    / "jev_ledger.jsonl"
)
T050_UHOLD_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261130-t050-protocol-and-mt-ablation"
    / "artifacts"
    / "online_ledger"
    / "jev_unknown_holds.jsonl"
)

T037_N0_DIR = (
    SSD_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm" / "artifacts" / "runs" / "wave0_n0"
)
T043_STAGE2_DIR = (
    SSD_ROOT
    / "experiments"
    / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
    / "artifacts"
    / "runs"
    / "stage2_tgate_1468_main"
)
T043_LEDGER_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
    / "artifacts"
    / "online_ledger"
    / "jev_ledger.jsonl"
)
T047_RUNS_ROOT = (
    SSD_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev" / "artifacts" / "runs"
)

FROZEN_BFCL600_ANCHORS: dict[tuple[str, str], int] = {
    ("qwen3.5-0.8b", "N0"): 24,
    ("qwen3.5-0.8b", "U-Prog-Clean-NoE3"): 187,
    ("qwen3.5-2b", "N0"): 95,
    ("qwen3.5-2b", "U-Prog-Clean-NoE3"): 268,
    ("qwen3.5-4b", "N0"): 215,
    ("qwen3.5-4b", "U-Prog-Clean-NoE3"): 334,
    ("qwen3.5-9b", "N0"): 223,
    ("qwen3.5-9b", "U-Prog-Clean-NoE3"): 342,
    ("qwen3.5-35b-a3b-awq", "N0"): 310,
    ("qwen3.5-35b-a3b-awq", "U-Prog-Clean-NoE3"): 371,
    ("qwen3.5-27b-awq", "N0"): 354,
    ("qwen3.5-27b-awq", "U-Prog-Clean-NoE3"): 384,
}

FROZEN_T050_BFCL600_ANCHORS: dict[tuple[str, str], int] = {
    ("qwen3.5-0.8b", "ExecJudge-NoE3"): 28,
    ("qwen3.5-0.8b", "ExecJudge-JevMT-NoE3"): 34,
    ("qwen3.5-2b", "ExecJudge-NoE3"): 94,
    ("qwen3.5-2b", "ExecJudge-JevMT-NoE3"): 99,
    ("qwen3.5-4b", "ExecJudge-NoE3"): 216,
    ("qwen3.5-4b", "ExecJudge-JevMT-NoE3"): 258,
    ("qwen3.5-9b", "ExecJudge-NoE3"): 228,
    ("qwen3.5-9b", "ExecJudge-JevMT-NoE3"): 231,
}

ALL_FOUR_RUNGS: tuple[str, ...] = (
    "N0",
    "ExecJudge-NoE3",
    "ExecJudge-JevMT-NoE3",
    "U-Prog-Clean-NoE3",
)

BFCL_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)

EXPECTED_BFCL_TASK_CLUSTERS = 325
EXPECTED_BFCL_SCENARIO_CLUSTERS = 183
PERM_SEED = 20261130


def _norm_round2(val: float) -> float:
    return round(float(val), 2) + 0.0


def load_ablation_tier_arm_slots(
    runs_root: Path,
    *,
    executor_slug: str,
    arm: str,
    allowed_keys: set[str],
    expected_self_cal_sha256: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not runs_root.is_dir():
        return out
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith(("wire_", "pilot_", "s25_")):
            continue
        slot_base = run_dir / "slots" / executor_slug / arm / "bfcl"
        if not slot_base.is_dir():
            continue
        for fp in sorted(slot_base.glob("*.json")):
            if ".attempt_" in fp.name or ".err_" in fp.name:
                continue
            sid = fp.stem
            key = f"bfcl::{sid}"
            if key not in allowed_keys:
                raise RuntimeError(f"UNPLANNED_ABLATION_SLOT ({fp}): {key!r}")
            rec = json.loads(fp.read_text(encoding="utf-8"))
            ok, err = validate_slot_record_identity(
                rec,
                expected_slot_id=sid,
                expected_arm=arm,
                expected_executor_slug=executor_slug,
                expected_self_cal_sha256=expected_self_cal_sha256,
            )
            if not ok:
                raise RuntimeError(f"ABLATION_SLOT_IDENTITY_INVALID ({fp}): {err}")
            if key in out:
                raise RuntimeError(f"DUPLICATE_ABLATION_SLOT ({fp}): {executor_slug} {arm} {key}")
            out[key] = dict(rec)
    return out


def load_frozen_bfcl_anchor(
    *,
    tier: str,
    arm: str,
    allowed_keys: set[str],
    t037_n0_dir: Path,
    t043_stage2_dir: Path,
    t047_runs_root: Path,
) -> dict[str, dict[str, Any]]:
    expected_served = str(EXECUTOR_REGISTRY[tier]["served_model_name"])
    out: dict[str, dict[str, Any]] = {}
    if tier == "qwen3.5-4b":
        rdir = t037_n0_dir if arm == "N0" else t043_stage2_dir
        bases = [rdir / "slots" / arm / "bfcl", rdir / "slots" / tier / arm / "bfcl"]
    else:
        r_name = (
            f"tgate_{tier.replace('.', 'p').replace('-', '_')}_bfcl_n0_main"
            if arm == "N0"
            else f"tgate_{tier.replace('.', 'p').replace('-', '_')}_bfcl_noe3_main"
        )
        bases = [t047_runs_root / r_name / "slots" / tier / arm / "bfcl"]

    for b in bases:
        if not b.is_dir():
            continue
        for fp in sorted(b.glob("*.json")):
            if ".attempt_" in fp.name or ".err_" in fp.name:
                continue
            sid = fp.stem
            key = f"bfcl::{sid}"
            if key not in allowed_keys:
                raise RuntimeError(f"FROZEN_ANCHOR_UNPLANNED_SLOT ({fp}): {key!r}")
            rec = json.loads(fp.read_text(encoding="utf-8"))
            if str(rec.get("slot_id") or "") != sid or str(rec.get("arm") or "") != arm:
                raise RuntimeError(f"FROZEN_ANCHOR_MISMATCH ({fp})")
            if tier != "qwen3.5-4b" and str(rec.get("served_model_name") or "") != expected_served:
                raise RuntimeError(f"FROZEN_ANCHOR_MODEL_MISMATCH ({fp})")
            if not isinstance(rec.get("task_success"), bool):
                raise RuntimeError(f"FROZEN_ANCHOR_BOOL_MISMATCH ({fp})")
            if "scored" in rec and not isinstance(rec.get("scored"), bool):
                raise RuntimeError(f"FROZEN_ANCHOR_BOOL_MISMATCH ({fp})")
            rec_copy = dict(rec)
            if rec_copy.get("status") == "error":
                err_s = str(rec_copy.get("error") or "")
                if ("model_contract_error" in err_s) or ("vLLM HTTP 400" in err_s and "maximum context length is" in err_s):
                    rec_copy["status"] = "model_contract_error"
                else:
                    raise RuntimeError(f"FROZEN_ANCHOR_UNSCORED_ERROR_RECORD ({fp}): {rec_copy.get('error')!r}")
            out[key] = rec_copy
    return out


def assert_complete(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    label: str,
    allow_partial: bool,
) -> dict[str, int]:
    present = 0
    unfinished_err = 0
    for k in planned_keys:
        r = slots.get(k)
        if r is None:
            continue
        if str(r.get("status") or "") not in ("ok", "model_contract_error", "unknown_hold"):
            unfinished_err += 1
        else:
            present += 1
    missing = len(planned_keys) - present - unfinished_err
    if not allow_partial and (missing > 0 or unfinished_err > 0):
        raise RuntimeError(
            f"INCOMPLETE_COHORT [{label}]: {present}/{len(planned_keys)} terminal ({missing} missing, {unfinished_err} error)"
        )
    return {
        "planned": len(planned_keys),
        "present_terminal": present,
        "missing": missing,
        "unfinished_error": unfinished_err,
    }


def compute_paired_contrast(
    slots_a: Mapping[str, Mapping[str, Any]],
    slots_b: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    task_cluster_by_key: Mapping[str, str],
    scen_cluster_by_key: Mapping[str, str],
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    win_a = 0
    win_b = 0
    both_pass = 0
    both_fail = 0
    by_task_cl: dict[str, list[float]] = {}
    by_scen_cl: dict[str, list[float]] = {}

    for k in planned_keys:
        sa, _ = _strict_slot_outcome(slots_a.get(k))
        sb, _ = _strict_slot_outcome(slots_b.get(k))
        if sa and sb:
            both_pass += 1
        elif sa and not sb:
            win_a += 1
        elif sb and not sa:
            win_b += 1
        else:
            both_fail += 1
        diff = float(int(sa) - int(sb))
        by_task_cl.setdefault(task_cluster_by_key[k], []).append(diff)
        by_scen_cl.setdefault(scen_cluster_by_key[k], []).append(diff)

    n_plan = len(planned_keys)
    task_sums = [sum(v) for v in by_task_cl.values()]
    task_means = [sum(v) / len(v) for v in by_task_cl.values()]
    scen_sums = [sum(v) for v in by_scen_cl.values()]
    return {
        "n_planned": n_plan,
        "n_task_clusters": len(by_task_cl),
        "n_scenario_clusters": len(by_scen_cl),
        "a_pass": both_pass + win_a,
        "b_pass": both_pass + win_b,
        "net_slots": win_a - win_b,
        "net_pp": _norm_round2((win_a - win_b) / max(1, n_plan) * 100.0),
        "win_a_only": win_a,
        "win_b_only": win_b,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_p_two_sided": float(a43.exact_mcnemar_two_sided(win_a, win_b)),
        "task_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(task_sums, n_perm=20000, seed=seed),
        "scenario_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(scen_sums, n_perm=20000, seed=seed),
        "equal_task_mean_pp": _norm_round2((sum(task_means) / max(1, len(by_task_cl))) * 100.0),
        "equal_task_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(task_means, n_perm=20000, seed=seed),
    }


def summarize_rung(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
) -> dict[str, Any]:
    n_plan = len(planned_keys)
    n_ok = 0
    n_pass = 0
    n_mce = 0
    n_uhold = 0
    n_err = 0
    scored_wall: list[float] = []
    sum_vllm_req_sec = 0.0
    sum_sandbox_sec = 0.0
    sum_steps = 0
    sum_interventions = 0
    sum_mt_entered = 0
    sum_mt_probed = 0
    sum_mt_judge_calls = 0
    sum_mt_jev_http = 0
    has_mt_jev_split_field = True
    sum_judge_jev_http = 0
    sum_probes = 0
    sum_err_probes = 0
    sum_err_filtered_probes = 0
    sum_mt_a0_kept = 0
    sum_mt_guided_won = 0
    cost_dec = Decimal("0")
    lifetime_cost_dec = Decimal("0")
    has_slot_cost_field = False
    jev_in_tok = 0
    mce_probe_stop = 0
    mce_vllm_400_ctx = 0
    mce_other = 0

    by_cat: dict[str, dict[str, int]] = {c: {"planned": 0, "pass": 0} for c in BFCL_CATEGORIES}

    for k in planned_keys:
        cat = k.split("::", 1)[1].split("__", 1)[0]
        by_cat[cat]["planned"] += 1
        rec = slots.get(k)
        if rec is None:
            continue
        st = str(rec.get("status") or "")
        if st == "ok" and bool(rec.get("scored")):
            n_ok += 1
            if bool(rec.get("task_success")):
                n_pass += 1
                by_cat[cat]["pass"] += 1
            scored_wall.append(float((rec.get("timing") or {}).get("wall_sec") or 0.0))
        elif st == "model_contract_error":
            n_mce += 1
            err_txt = str(rec.get("error") or "")
            if "ProbeStop: model_contract_error" in err_txt:
                mce_probe_stop += 1
            elif ("vLLM HTTP 400" in err_txt or "vLLM HTTP_400" in err_txt) and "maximum context length" in err_txt:
                mce_vllm_400_ctx += 1
            else:
                mce_other += 1
        elif st == "unknown_hold":
            n_uhold += 1
        else:
            n_err += 1

        tm = rec.get("timing") or {}
        sum_vllm_req_sec += float(tm.get("vllm_sum_req_sec", tm.get("vllm_sec", 0.0)) or 0.0)
        sum_sandbox_sec += float(tm.get("sandbox_sec") or 0.0)
        sum_steps += int(rec.get("steps") or 0)
        sum_interventions += int(rec.get("interventions") or 0)
        sum_probes += int(rec.get("sandbox_probes_total") or 0)
        mt_jev_h = int(rec.get("mt_judge_jev_http_calls_total") or 0)
        sum_mt_jev_http += mt_jev_h
        if rec.get("judge_slug") == FROZEN_JEV_SLUG:
            j_tot = int(rec.get("judge_http_calls_total") or 0)
            sum_judge_jev_http += j_tot
            if j_tot > 0 and "mt_judge_jev_http_calls_total" not in rec:
                has_mt_jev_split_field = False
        else:
            sum_judge_jev_http += mt_jev_h
        tok = rec.get("tokens") or {}
        jev_in_tok += int(tok.get("jev_input_tokens") or 0)
        if ("external_api_cost_usd_str" in rec and rec.get("external_api_cost_usd_str") is not None) or (
            "external_api_cost_usd" in rec and rec.get("external_api_cost_usd") is not None
        ):
            has_slot_cost_field = True
        c_str = str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}")
        c_dec = Decimal(c_str)
        cost_dec += c_dec
        acct_r = rec.get("jev_accounting")
        life_str = (
            str(acct_r.get("lifetime_cost_usd_str"))
            if isinstance(acct_r, Mapping) and acct_r.get("lifetime_cost_usd_str") is not None
            else c_str
        )
        lifetime_cost_dec += Decimal(life_str)

        for tr in rec.get("step_traces") or []:
            rp = str(tr.get("route_path") or "")
            sps = tr.get("sandbox_probes") or []
            if rp.startswith("2-") and rp != "action_21_flat_pass_a0":
                sum_mt_entered += 1
            if sps:
                sum_mt_probed += 1
                chosen_sig = tr.get("chosen_sig")
                for sp in sps:
                    if sp.get("had_error"):
                        sum_err_probes += 1
                        if sp.get("action_sig") != chosen_sig:
                            sum_err_filtered_probes += 1
            mta = tr.get("mt_arbitrator")
            if isinstance(mta, Mapping):
                sum_mt_judge_calls += 1
                if tr.get("intervened"):
                    sum_mt_guided_won += 1
                else:
                    sum_mt_a0_kept += 1

    ci_lo, ci_hi, n_cl, n_eff = cluster_clopper_pearson_95(slots, planned_keys)
    return {
        "n_planned": n_plan,
        "n_scored_ok": n_ok,
        "n_pass": n_pass,
        "itt_pass_pct": _norm_round2(n_pass / max(1, n_plan) * 100.0),
        "cluster_ci95_pct": [_norm_round2(ci_lo * 100.0), _norm_round2(ci_hi * 100.0)],
        "n_task_clusters": n_cl,
        "n_eff": n_eff,
        "n_model_contract_error": n_mce,
        "mce_causes": {
            "probe_stop_contract": mce_probe_stop,
            "vllm_http_400_max_context": mce_vllm_400_ctx,
            "other": mce_other,
        },
        "n_unknown_hold": n_uhold,
        "n_error": n_err,
        "by_category": {
            c: {
                "planned": v["planned"],
                "pass": v["pass"],
                "itt_pass_pct": _norm_round2(v["pass"] / max(1, v["planned"]) * 100.0),
            }
            for c, v in by_cat.items()
        },
        "mean_scored_wall_sec": _norm_round2(sum(scored_wall) / len(scored_wall)) if scored_wall else 0.0,
        "vllm_sum_req_sec": round(sum_vllm_req_sec, 1) + 0.0,
        "sandbox_sec": _norm_round2(sum_sandbox_sec),
        "steps_total": sum_steps,
        "interventions_total": sum_interventions,
        "intervention_rate_pct": _norm_round2(sum_interventions / max(1, sum_steps) * 100.0) if sum_steps else 0.0,
        "mt_entered_steps": sum_mt_entered,
        "mt_probed_steps": sum_mt_probed,
        "mt_judge_calls": sum_mt_judge_calls,
        "mt_a0_kept": sum_mt_a0_kept,
        "mt_guided_won": sum_mt_guided_won,
        "mt_guided_win_rate_pct": (
            _norm_round2(sum_mt_guided_won / max(1, sum_mt_judge_calls) * 100.0) if sum_mt_judge_calls else 0.0
        ),
        "sandbox_probes_total": sum_probes,
        "sandbox_err_probes": sum_err_probes,
        "sandbox_err_filtered_probes": sum_err_filtered_probes,
        "sandbox_err_filter_rate_pct": (
            _norm_round2(sum_err_filtered_probes / max(1, sum_err_probes) * 100.0) if sum_err_probes else 0.0
        ),
        "mt_judge_jev_http_calls": sum_mt_jev_http if (has_mt_jev_split_field or sum_judge_jev_http == 0) else None,
        "mt_judge_jev_http_calls_split_recorded": bool(has_mt_jev_split_field or sum_judge_jev_http == 0),
        "judge_jev_http_calls_total": sum_judge_jev_http,
        "jev_input_tokens": jev_in_tok,
        "has_slot_cost_field": has_slot_cost_field,
        "cost_accounting_source": "slot_json_sum" if (has_slot_cost_field or sum_judge_jev_http == 0) else "pending_run_ledger",
        "external_api_cost_usd_str": f"{cost_dec:.8f}" if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
        "external_api_cost_usd": float(cost_dec) if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
        "lifetime_external_api_cost_usd_str": f"{lifetime_cost_dec:.8f}" if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
        "lifetime_external_api_cost_usd": float(lifetime_cost_dec) if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
    }


def _extract_step_tool_names(sig_str: Any, fallback_tool: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(sig_str, str) and sig_str.strip().startswith("{"):
        try:
            parsed = json.loads(sig_str)
        except Exception:
            parsed = None
        if isinstance(parsed, Mapping):
            tcs = parsed.get("tool_calls")
            if isinstance(tcs, list):
                for item in tcs:
                    if isinstance(item, Mapping) and item.get("tool"):
                        names.add(str(item["tool"]))
            elif parsed.get("tool"):
                names.add(str(parsed["tool"]))
    if not names and fallback_tool:
        names.add(str(fallback_tool))
    return names


def dissect_miss_func_150(
    slots: Mapping[str, Mapping[str, Any]],
    mf_keys: Sequence[str],
    heldout_by_task: Mapping[str, set[str]],
) -> dict[str, Any]:
    scored_slots = 0
    unlock_turns = 0
    a0_spont_tool = 0
    a0_spont_hit_new = 0
    a0_refusal_turns = 0
    when_refusal_exam1_hit_new = 0
    when_refusal_exam1_contagion = 0
    when_guided_selected_tool = 0
    when_guided_selected_new = 0
    when_guided_zero_tool_cands = 0
    unlock_any_step_hit_new = 0
    itt_pass = 0

    for k in mf_keys:
        rec = slots.get(k)
        sa, _ = _strict_slot_outcome(rec)
        if sa:
            itt_pass += 1
        if rec is None or rec.get("status") != "ok" or not rec.get("scored"):
            continue
        scored_slots += 1
        tid = str(rec.get("task_id") or k.split("__")[-1])
        target_new = heldout_by_task.get(tid, set())
        traces = rec.get("step_traces") or []
        prev_allowed: set[str] | None = None
        in_unlock_turn = False
        unlock_turn_u_cnt = -1
        turn_newly_added: set[str] = set()
        turn_hit_new = False

        for tr in traces:
            cur_u = int(tr.get("user_turn_count") or 0)
            allowed = set(tr.get("allowed_actions") or [])
            newly_added = (allowed - prev_allowed) & target_new if prev_allowed is not None else set()
            prev_allowed = allowed

            if in_unlock_turn and cur_u != unlock_turn_u_cnt:
                if turn_hit_new:
                    unlock_any_step_hit_new += 1
                in_unlock_turn = False
                turn_newly_added = set()
                turn_hit_new = False

            if newly_added:
                if in_unlock_turn and turn_hit_new:
                    unlock_any_step_hit_new += 1
                in_unlock_turn = True
                unlock_turn_u_cnt = cur_u
                turn_newly_added = set(newly_added)
                turn_hit_new = False
                unlock_turns += 1

                a0_kind = tr.get("draft_a0_kind")
                a0_tools = _extract_step_tool_names(tr.get("draft_a0_sig"), tr.get("draft_a0_tool"))
                if a0_kind == "tool_call":
                    a0_spont_tool += 1
                    if a0_tools & turn_newly_added:
                        a0_spont_hit_new += 1
                else:
                    a0_refusal_turns += 1
                    jcs = tr.get("judge_calls") or []
                    if jcs:
                        top1 = str(jcs[0].get("calibrated_choice") or jcs[0].get("raw_choice") or "")
                        if top1 in turn_newly_added:
                            when_refusal_exam1_hit_new += 1
                        elif top1 in ("COMPLETE", "ASK"):
                            when_refusal_exam1_contagion += 1
                        if top1 not in ("COMPLETE", "ASK", ""):
                            rc_tools = [
                                rc
                                for rc in (tr.get("regen_calls") or [])
                                if rc.get("mode") in ("pure_named_tool_choice", "empty_param_direct")
                            ]
                            if not rc_tools:
                                when_guided_zero_tool_cands += 1
                            if tr.get("chosen_kind") == "tool_call":
                                when_guided_selected_tool += 1
                                chosen_tools = _extract_step_tool_names(tr.get("chosen_sig"), tr.get("chosen_tool"))
                                if chosen_tools & turn_newly_added:
                                    when_guided_selected_new += 1

            if in_unlock_turn and tr.get("chosen_kind") == "tool_call":
                chosen_tools = _extract_step_tool_names(tr.get("chosen_sig"), tr.get("chosen_tool"))
                if chosen_tools & turn_newly_added:
                    turn_hit_new = True

        if in_unlock_turn and turn_hit_new:
            unlock_any_step_hit_new += 1

    return {
        "n_planned": len(mf_keys),
        "itt_pass": itt_pass,
        "itt_pass_pct": _norm_round2(itt_pass / max(1, len(mf_keys)) * 100.0),
        "scored_slots": scored_slots,
        "unlock_turns": unlock_turns,
        "a0_spontaneous_tool_turns": a0_spont_tool,
        "a0_spontaneous_hit_new": a0_spont_hit_new,
        "a0_refusal_turns": a0_refusal_turns,
        "a0_refusal_rate_pct": _norm_round2(a0_refusal_turns / max(1, unlock_turns) * 100.0) if unlock_turns else 0.0,
        "when_a0_refused_exam1_hit_new": when_refusal_exam1_hit_new,
        "when_a0_refused_exam1_hit_new_pct": (
            _norm_round2(when_refusal_exam1_hit_new / max(1, a0_refusal_turns) * 100.0) if a0_refusal_turns else 0.0
        ),
        "when_a0_refused_exam1_contagion": when_refusal_exam1_contagion,
        "when_guided_zero_tool_cands": when_guided_zero_tool_cands,
        "when_guided_selected_tool": when_guided_selected_tool,
        "when_guided_selected_new": when_guided_selected_new,
        "unlock_turn_any_step_hit_new": unlock_any_step_hit_new,
        "unlock_turn_any_step_hit_new_pct": (
            _norm_round2(unlock_any_step_hit_new / max(1, unlock_turns) * 100.0) if unlock_turns else 0.0
        ),
    }


def reconcile_jev_ledger(
    ledger_path: Path,
    uhold_path: Path,
    slots_by_tier_arm: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    *,
    target_tiers: Sequence[str],
    allow_partial: bool = False,
) -> dict[str, Any]:
    unmatched_sent = scan_ledger_unmatched_sent(ledger_path.parent) if ledger_path.parent.is_dir() else []
    if unmatched_sent:
        raise RuntimeError(f"LEDGER_UNMATCHED_SENT: {len(unmatched_sent)} open sent records in {ledger_path}")

    target_set = set(target_tiers)
    _, tg_manifest_slots = load_tgate_bfcl_manifest()
    tdev_66_ids = set(load_verified_tdev_bfcl_66())
    allowed_tgate_lsids = {
        f"{t}::ExecJudge-JevMT-NoE3::{s['slot_id']}"
        for t in target_set
        for s in tg_manifest_slots
    }
    allowed_tdev_lsids = {
        f"{t}::ExecJudge-JevMT-NoE3::{sid}"
        for t in target_set
        for sid in tdev_66_ids
    }
    present_tgate_lsids = {
        str(rec.get("ledger_slot_id"))
        for (tier, arm), smap in slots_by_tier_arm.items()
        if tier in target_set and arm == "ExecJudge-JevMT-NoE3"
        for rec in smap.values()
        if rec.get("ledger_slot_id")
    }
    if not present_tgate_lsids.issubset(allowed_tgate_lsids):
        bad = sorted(present_tgate_lsids - allowed_tgate_lsids)
        raise RuntimeError(f"INVALID_PRESENT_TGATE_LEDGER_SLOT_IDS: {bad[:5]}")
    recognized_lsids = allowed_tgate_lsids | allowed_tdev_lsids

    req_to_slot: dict[str, str] = {}
    att_to_slot: dict[str, str] = {}
    total_ok = 0
    total_429_529 = 0
    total_400_long_retry = 0
    total_long_ctx = 0
    total_in_tok = 0
    total_out_tok = 0
    total_cost = Decimal("0")
    tgate_cost = Decimal("0")
    present_tgate_cost = Decimal("0")
    non_tgate_cost = Decimal("0")
    cost_by_lsid: dict[str, Decimal] = {}
    ok_calls_by_lsid: Counter[str] = Counter()
    jerr_by_lsid: Counter[str] = Counter()
    in_tok_by_lsid: Counter[str] = Counter()
    out_tok_by_lsid: Counter[str] = Counter()
    holds_by_lsid: Counter[str] = Counter()
    seen_hold_ids: set[str] = set()
    parsed_ledger_events: list[tuple[int, str, str, dict[str, Any]]] = []

    if ledger_path.is_file():
        for idx, ln in enumerate(ledger_path.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("request_id") or "")
            aid = str(r.get("attempt_id") or "")
            sid = str(r.get("slot_id") or "")
            if sid:
                if rid:
                    req_to_slot[rid] = sid
                if aid:
                    att_to_slot[aid] = sid
            eff_sid = sid or att_to_slot.get(aid, "") or req_to_slot.get(rid, "")
            if eff_sid not in recognized_lsids or "::ExecJudge-NoE3::" in eff_sid:
                raise RuntimeError(
                    f"UNATTRIBUTED_OR_SELF_ARM_LEDGER_ENTRY ({ledger_path}:{idx + 1}): slot_id={eff_sid!r}"
                )
            ev = str(r.get("event") or "")
            parsed_ledger_events.append((idx, eff_sid, ev, r))
            if ev == "ok":
                c = Decimal(str(r.get("cost_usd") or "0"))
                in_t = int(r.get("input_tokens") or 0)
                out_t = int(r.get("output_tokens") or 0)
                total_ok += 1
                total_in_tok += in_t
                total_out_tok += out_t
                if r.get("long_context_header_used"):
                    total_long_ctx += 1
                total_cost += c
                cost_by_lsid[eff_sid] = cost_by_lsid.get(eff_sid, Decimal("0")) + c
                ok_calls_by_lsid[eff_sid] += 1
                in_tok_by_lsid[eff_sid] += in_t
                out_tok_by_lsid[eff_sid] += out_t
                if eff_sid in allowed_tgate_lsids:
                    tgate_cost += c
                    if eff_sid in present_tgate_lsids:
                        present_tgate_cost += c
                else:
                    non_tgate_cost += c
            elif ev == "judge_error":
                jerr_by_lsid[eff_sid] += 1
                if r.get("usage_available") is True:
                    c = Decimal(str(r.get("cost_usd") or "0"))
                    in_t = int(r.get("input_tokens") or 0)
                    out_t = int(r.get("output_tokens") or 0)
                    total_in_tok += in_t
                    total_out_tok += out_t
                    total_cost += c
                    cost_by_lsid[eff_sid] = cost_by_lsid.get(eff_sid, Decimal("0")) + c
                    in_tok_by_lsid[eff_sid] += in_t
                    out_tok_by_lsid[eff_sid] += out_t
                    if eff_sid in allowed_tgate_lsids:
                        tgate_cost += c
                        if eff_sid in present_tgate_lsids:
                            present_tgate_cost += c
                    else:
                        non_tgate_cost += c
            elif ev == "unknown_hold":
                uk = aid or rid or f"l:{idx}"
                if uk not in seen_hold_ids:
                    seen_hold_ids.add(uk)
                    holds_by_lsid[eff_sid] += 1
            elif ev == "refused_429_529":
                total_429_529 += 1
            elif ev == "refused_400_max_tokens":
                total_400_long_retry += 1

    if uhold_path.is_file():
        for uidx, ln in enumerate(uhold_path.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("request_id") or "")
            aid = str(r.get("attempt_id") or "")
            eff_sid = str(r.get("slot_id") or "") or att_to_slot.get(aid, "") or req_to_slot.get(rid, "")
            if eff_sid not in recognized_lsids or "::ExecJudge-NoE3::" in eff_sid:
                raise RuntimeError(
                    f"UNATTRIBUTED_OR_SELF_ARM_UHOLD_ENTRY ({uhold_path}:{uidx + 1}): slot_id={eff_sid!r}"
                )
            uk = aid or rid or f"u:{uidx}"
            if uk not in seen_hold_ids:
                seen_hold_ids.add(uk)
                holds_by_lsid[eff_sid] += 1

    slot_attempt_sum = Decimal("0")
    slot_lifetime_sum = Decimal("0")
    mismatch_count = 0
    for (tier, arm), smap in slots_by_tier_arm.items():
        if tier not in target_set:
            continue
        if arm == "ExecJudge-NoE3":
            for rec in smap.values():
                c_self = Decimal(str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}"))
                if c_self != Decimal("0") or int(rec.get("mt_judge_jev_http_calls_total") or 0) != 0:
                    raise RuntimeError(f"SELF_ARM_NONZERO_CHARGE on {tier} {rec.get('slot_id')}")
            continue
        if arm != "ExecJudge-JevMT-NoE3":
            continue
        for rec in smap.values():
            lsid = str(rec.get("ledger_slot_id") or "")
            acct = rec.get("jev_accounting") or {}
            tok = rec.get("tokens") or {}
            slot_att = Decimal(str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}"))
            acct_att = Decimal(str(acct.get("cost_usd_str") or f"{float(acct.get('cost_usd') or 0.0):.8f}"))
            slot_life = Decimal(str(acct.get("lifetime_cost_usd_str") or slot_att))
            slot_attempt_sum += slot_att
            slot_lifetime_sum += slot_life

            led_c = cost_by_lsid.get(lsid, Decimal("0"))
            led_ok = ok_calls_by_lsid.get(lsid, 0)
            led_jerr = jerr_by_lsid.get(lsid, 0)
            led_in = in_tok_by_lsid.get(lsid, 0)
            led_out = out_tok_by_lsid.get(lsid, 0)
            led_holds = holds_by_lsid.get(lsid, 0)

            slot_ok_att = int(acct.get("ok_calls") or 0)
            slot_ok_life = int(acct.get("lifetime_ok_calls") if acct.get("lifetime_ok_calls") is not None else slot_ok_att)
            slot_jerr_att = int(acct.get("judge_errors") or 0)
            slot_jerr_life = int(acct.get("lifetime_judge_errors") if acct.get("lifetime_judge_errors") is not None else slot_jerr_att)
            slot_holds_life = int(acct.get("lifetime_unknown_holds") or 0)
            slot_in = int(tok.get("jev_input_tokens") or 0)
            slot_out = int(tok.get("jev_output_tokens") or 0)
            acct_in = int(acct.get("input_tokens") or 0)
            acct_out = int(acct.get("output_tokens") or 0)

            window_mismatch = False
            if "attempt_start_ledger_line" in acct and "attempt_end_ledger_line" in acct:
                w_start = int(acct["attempt_start_ledger_line"])
                w_end = int(acct["attempt_end_ledger_line"])
                win_c = Decimal("0")
                win_ok = 0
                win_jerr = 0
                win_in = 0
                win_out = 0
                for l_idx, e_sid, ev_w, r_w in parsed_ledger_events:
                    if e_sid != lsid or l_idx < w_start or l_idx >= w_end:
                        continue
                    if ev_w == "ok":
                        win_ok += 1
                        win_c += Decimal(str(r_w.get("cost_usd") or "0"))
                        win_in += int(r_w.get("input_tokens") or 0)
                        win_out += int(r_w.get("output_tokens") or 0)
                    elif ev_w == "judge_error":
                        win_jerr += 1
                        if r_w.get("usage_available") is True:
                            win_c += Decimal(str(r_w.get("cost_usd") or "0"))
                            win_in += int(r_w.get("input_tokens") or 0)
                            win_out += int(r_w.get("output_tokens") or 0)
                if (
                    slot_att != win_c
                    or slot_ok_att != win_ok
                    or slot_jerr_att != win_jerr
                    or slot_in != win_in
                    or slot_out != win_out
                ):
                    window_mismatch = True

            full_lifetime_attempt = (slot_ok_life == slot_ok_att and slot_jerr_life == slot_jerr_att)
            has_bounds = ("attempt_start_ledger_line" in acct and "attempt_end_ledger_line" in acct)
            missing_required_bounds = (not has_bounds) and (tier in T051_TIERS or not full_lifetime_attempt)
            if (
                slot_att != acct_att
                or slot_att > slot_life
                or slot_life != led_c
                or slot_ok_life != led_ok
                or slot_jerr_life != led_jerr
                or slot_holds_life != led_holds
                or slot_in != acct_in
                or slot_out != acct_out
                or slot_in > led_in
                or slot_out > led_out
                or missing_required_bounds
                or window_mismatch
                or (rec.get("status") == "ok" and int(rec.get("mt_judge_jev_http_calls_total") or 0) != slot_ok_att)
                or (full_lifetime_attempt and (slot_att != led_c or slot_in != led_in or slot_out != led_out or slot_ok_att != led_ok))
            ):
                mismatch_count += 1
            if led_holds > 0 and rec.get("status") == "ok":
                raise RuntimeError(f"LEDGER_HOLD_MASKED_AS_OK on {lsid}")

    expected_gate_sum = present_tgate_cost if allow_partial else tgate_cost
    if slot_lifetime_sum != expected_gate_sum or mismatch_count > 0:
        raise RuntimeError(
            f"LEDGER_CLOSURE_MISMATCH ({ledger_path}): slot_lifetime_sum={slot_lifetime_sum:.8f} vs expected_gate_sum={expected_gate_sum:.8f} (mismatches={mismatch_count})"
        )

    return {
        "total_ok_calls": total_ok,
        "total_retry_429_529": total_429_529,
        "total_refused_400_long_ctx_retry": total_400_long_retry,
        "total_long_context_calls": total_long_ctx,
        "total_unknown_holds": sum(holds_by_lsid.values()),
        "tgate_unknown_holds": sum(v for k, v in holds_by_lsid.items() if k in allowed_tgate_lsids),
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "total_cost_usd_str": f"{total_cost:.8f}",
        "total_cost_usd": float(total_cost),
        "tgate_cost_usd_str": f"{tgate_cost:.8f}",
        "tgate_cost_usd": float(tgate_cost),
        "tgate_final_attempt_cost_usd_str": f"{slot_attempt_sum:.8f}",
        "tgate_final_attempt_cost_usd": float(slot_attempt_sum),
        "pilot_and_wire_cost_usd_str": f"{non_tgate_cost:.8f}",
        "pilot_and_wire_cost_usd": float(non_tgate_cost),
        "slot_vs_ledger_mismatch_count": mismatch_count,
    }


def count_terminal_and_verified_pairs(
    slots_by_tier_arm: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    *,
    tiers: Sequence[str],
    planned_keys: Sequence[str],
) -> tuple[int, int]:
    """Count observed terminal arm-slots and complete 4-rung verified telescopic pairs."""
    terminal_statuses = {"ok", "model_contract_error", "unknown_hold"}
    observed_terminal = 0
    verified_pairs = 0
    for tier in tiers:
        for k in planned_keys:
            rungs_present_terminal = 0
            outcomes: list[int] = []
            for arm in ALL_FOUR_RUNGS:
                rec = (slots_by_tier_arm.get((tier, arm)) or {}).get(k)
                if rec is not None and str(rec.get("status") or "") in terminal_statuses:
                    observed_terminal += 1
                    rungs_present_terminal += 1
                    outcomes.append(int(_strict_slot_outcome(rec)[0]))
            if rungs_present_terminal == len(ALL_FOUR_RUNGS):
                y0, y1, y2, y3 = outcomes
                if (y3 - y0) != ((y1 - y0) + (y2 - y1) + (y3 - y2)):
                    raise RuntimeError(f"PER_SLOT_TELESCOPIC_BROKEN on {tier} {k}")
                verified_pairs += 1
    return observed_terminal, verified_pairs


def analyze_t051(
    *,
    t051_runs_root: Path = DEFAULT_T051_RUNS,
    t051_ledger_path: Path = DEFAULT_T051_LEDGER,
    t051_uhold_path: Path = DEFAULT_T051_UHOLD,
    t051_self_cal_path: Path = DEFAULT_SELF_CALIBRATION_PATH,
    t050_runs_root: Path = T050_RUNS_ROOT,
    t050_ledger_path: Path = T050_LEDGER_PATH,
    t050_uhold_path: Path = T050_UHOLD_PATH,
    t050_self_cal_path: Path = T050_SELF_CALIBRATION_PATH,
    t037_n0_dir: Path = T037_N0_DIR,
    t043_stage2_dir: Path = T043_STAGE2_DIR,
    t047_runs_root: Path = T047_RUNS_ROOT,
    allow_partial: bool = False,
) -> dict[str, Any]:
    frozen_hashes = verify_frozen_assets()
    t051_cal_sha = sha256_file(t051_self_cal_path)
    t051_cal_doc = json.loads(t051_self_cal_path.read_text(encoding="utf-8"))
    for tier in T051_TIERS:
        load_verified_self_judge_profile(tier, t051_self_cal_path)

    t050_cal_sha = sha256_file(t050_self_cal_path)
    if t050_cal_sha != T050_SELF_CALIBRATION_SHA256:
        raise RuntimeError(f"T050_SELF_CAL_SHA_MISMATCH: {t050_cal_sha} != {T050_SELF_CALIBRATION_SHA256}")
    t050_cal_doc = json.loads(t050_self_cal_path.read_text(encoding="utf-8"))
    for tier in T050_TIERS:
        load_verified_self_judge_profile(tier, t050_self_cal_path)

    _, bfcl_entries = load_tgate_bfcl_manifest()
    bfcl_600 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries]
    bfcl_600_set = set(bfcl_600)
    bfcl_506 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries if s.get("in_bfcl_506")]
    bfcl_372 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries if s.get("in_bfcl_372")]
    mf_150 = [k for k in bfcl_600 if k.startswith("bfcl::multi_turn_miss_func__")]

    task_cluster_by_key = {f"bfcl::{s['slot_id']}": f"bfcl::{s['category']}::{s['task_id']}" for s in bfcl_entries}
    scen_cluster_by_key = {f"bfcl::{s['slot_id']}": str(s["scenario_cluster_id"]) for s in bfcl_entries}
    if len(set(task_cluster_by_key.values())) != EXPECTED_BFCL_TASK_CLUSTERS:
        raise RuntimeError("Unexpected BFCL task cluster count")
    if len(set(scen_cluster_by_key.values())) != EXPECTED_BFCL_SCENARIO_CLUSTERS:
        raise RuntimeError("Unexpected BFCL scenario cluster count")

    completeness: dict[str, Any] = {}
    slots_by_tier_arm: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for tier in ALL_SIX_TIERS:
        for arm in ("N0", "U-Prog-Clean-NoE3"):
            s_map = load_frozen_bfcl_anchor(
                tier=tier,
                arm=arm,
                allowed_keys=bfcl_600_set,
                t037_n0_dir=t037_n0_dir,
                t043_stage2_dir=t043_stage2_dir,
                t047_runs_root=t047_runs_root,
            )
            completeness[f"{tier}::{arm}_frozen"] = assert_complete(
                s_map, bfcl_600, label=f"{tier}::{arm}_frozen", allow_partial=allow_partial
            )
            if len(s_map) == 600:
                got_p = sum(1 for k in bfcl_600 if _strict_slot_outcome(s_map.get(k))[0])
                exp_p = FROZEN_BFCL600_ANCHORS[(tier, arm)]
                if got_p != exp_p:
                    raise RuntimeError(f"FROZEN_ANCHOR_PASS_MISMATCH [{tier}::{arm}]: got {got_p}, expected {exp_p}")
            slots_by_tier_arm[(tier, arm)] = s_map

        for arm in T051_ARMS:
            if tier in T050_TIERS:
                s_ab = load_ablation_tier_arm_slots(
                    t050_runs_root,
                    executor_slug=tier,
                    arm=arm,
                    allowed_keys=bfcl_600_set,
                    expected_self_cal_sha256=t050_cal_sha,
                )
                completeness[f"{tier}::{arm}_t050_frozen"] = assert_complete(
                    s_ab, bfcl_600, label=f"{tier}::{arm}_t050_frozen", allow_partial=allow_partial
                )
                if len(s_ab) == 600:
                    got_t50 = sum(1 for k in bfcl_600 if _strict_slot_outcome(s_ab.get(k))[0])
                    exp_t50 = FROZEN_T050_BFCL600_ANCHORS[(tier, arm)]
                    if got_t50 != exp_t50:
                        raise RuntimeError(
                            f"FROZEN_T050_ANCHOR_PASS_MISMATCH [{tier}::{arm}]: got {got_t50}, expected {exp_t50}"
                        )
            else:
                s_ab = load_ablation_tier_arm_slots(
                    t051_runs_root,
                    executor_slug=tier,
                    arm=arm,
                    allowed_keys=bfcl_600_set,
                    expected_self_cal_sha256=t051_cal_sha,
                )
                completeness[f"{tier}::{arm}_t051_new"] = assert_complete(
                    s_ab, bfcl_600, label=f"{tier}::{arm}_t051_new", allow_partial=allow_partial
                )
            slots_by_tier_arm[(tier, arm)] = s_ab

    le16k_567: list[str] = []
    gt16k_33: list[str] = []
    for k in bfcl_600:
        r4 = slots_by_tier_arm[("qwen3.5-4b", "U-Prog-Clean-NoE3")].get(k)
        max_pt = 0
        if r4 is not None:
            for tr in r4.get("step_traces") or []:
                max_pt = max(max_pt, int((tr.get("draft_a0_usage") or {}).get("prompt_tokens") or 0))
        if max_pt > 16384:
            gt16k_33.append(k)
        else:
            le16k_567.append(k)

    heldout_tools = load_verified_miss_func_heldout_tools()
    t023_ref = load_verified_t023_reference()

    slices: dict[str, list[str]] = {
        "bfcl_600": bfcl_600,
        "bfcl_506_zero_task_overlap": bfcl_506,
        "bfcl_372_zero_scenario_overlap": bfcl_372,
        "bfcl_le16k_567": le16k_567,
        "bfcl_gt16k_33": gt16k_33,
    }
    for cat in BFCL_CATEGORIES:
        slices[cat] = [k for k in bfcl_600 if k.startswith(f"bfcl::{cat}__")]

    contrast_specs: tuple[tuple[str, str, str], ...] = (
        ("C_proto__ExecJudge_vs_N0", "ExecJudge-NoE3", "N0"),
        ("C_mt_jev__JevMT_vs_ExecJudge", "ExecJudge-JevMT-NoE3", "ExecJudge-NoE3"),
        ("C_exam1_jev__JevAll_vs_JevMT", "U-Prog-Clean-NoE3", "ExecJudge-JevMT-NoE3"),
        ("C_total__JevAll_vs_N0", "U-Prog-Clean-NoE3", "N0"),
        ("C_proto_plus_mt__JevMT_vs_N0", "ExecJudge-JevMT-NoE3", "N0"),
        ("C_jev_over_self__JevAll_vs_ExecJudge", "U-Prog-Clean-NoE3", "ExecJudge-NoE3"),
    )

    rungs_by_tier: dict[str, dict[str, Any]] = {}
    contrasts_by_slice: dict[str, dict[str, dict[str, Any]]] = {sl: {} for sl in slices}
    miss_func_by_tier: dict[str, dict[str, Any]] = {}
    planned_arm_slots = len(ALL_SIX_TIERS) * len(ALL_FOUR_RUNGS) * len(bfcl_600)
    planned_four_rung_pairs = len(ALL_SIX_TIERS) * len(bfcl_600)
    observed_terminal_arm_slots, per_slot_telescopic_verified = count_terminal_and_verified_pairs(
        slots_by_tier_arm,
        tiers=ALL_SIX_TIERS,
        planned_keys=bfcl_600,
    )
    if not allow_partial and (
        observed_terminal_arm_slots != planned_arm_slots
        or per_slot_telescopic_verified != planned_four_rung_pairs
    ):
        raise RuntimeError(
            f"INCOMPLETE_TELESCOPIC_MATRIX: terminal={observed_terminal_arm_slots}/{planned_arm_slots}, "
            f"pairs={per_slot_telescopic_verified}/{planned_four_rung_pairs}"
        )

    for tier in ALL_SIX_TIERS:
        rungs_by_tier[tier] = {
            arm: summarize_rung(slots_by_tier_arm[(tier, arm)], bfcl_600) for arm in ALL_FOUR_RUNGS
        }
        r4_clean = rungs_by_tier[tier]["U-Prog-Clean-NoE3"]
        if (
            tier == "qwen3.5-4b"
            and r4_clean["cost_accounting_source"] == "pending_run_ledger"
            and T043_LEDGER_PATH.is_file()
        ):
            t043_summ_fp = t043_stage2_dir / "summary.json"
            t043_summ = json.loads(t043_summ_fp.read_text(encoding="utf-8")) if t043_summ_fp.is_file() else {}
            t043_lines = T043_LEDGER_PATH.read_text(encoding="utf-8").splitlines()
            t043_wins = a43._extract_ledger_windows_from_summary(
                t043_summ, run_dir=t043_stage2_dir, total_ledger_lines=len(t043_lines)
            )
            t043_cost = a43.compute_run_scoped_ledger_cost(
                t043_lines,
                windows=t043_wins,
                arm_filter="U-Prog-Clean-NoE3",
                planned_slot_ids={str(s["slot_id"]) for s in bfcl_entries},
                n_planned_slots=len(bfcl_600),
            )
            if t043_cost.get("status") == "ok" and t043_cost.get("cost_usd_8dp") is not None:
                c43 = Decimal(f"{float(t043_cost['cost_usd_8dp']):.8f}")
                r4_clean["cost_accounting_source"] = "t043_stage2_ledger_scoped"
                r4_clean["jev_input_tokens"] = int(t043_cost.get("input_tokens") or 0)
                r4_clean["external_api_cost_usd_str"] = f"{c43:.8f}"
                r4_clean["external_api_cost_usd"] = float(c43)
                r4_clean["lifetime_external_api_cost_usd_str"] = f"{c43:.8f}"
                r4_clean["lifetime_external_api_cost_usd"] = float(c43)
        miss_func_by_tier[tier] = {
            arm: dissect_miss_func_150(slots_by_tier_arm[(tier, arm)], mf_150, heldout_tools)
            for arm in ALL_FOUR_RUNGS
        }
        for sl_name, sl_keys in slices.items():
            t_dict: dict[str, Any] = {}
            for cname, arm_a, arm_b in contrast_specs:
                t_dict[cname] = compute_paired_contrast(
                    slots_by_tier_arm[(tier, arm_a)],
                    slots_by_tier_arm[(tier, arm_b)],
                    sl_keys,
                    task_cluster_by_key=task_cluster_by_key,
                    scen_cluster_by_key=scen_cluster_by_key,
                )
            sum_three = (
                t_dict["C_proto__ExecJudge_vs_N0"]["net_slots"]
                + t_dict["C_mt_jev__JevMT_vs_ExecJudge"]["net_slots"]
                + t_dict["C_exam1_jev__JevAll_vs_JevMT"]["net_slots"]
            )
            tot_slots = t_dict["C_total__JevAll_vs_N0"]["net_slots"]
            if sum_three != tot_slots:
                raise RuntimeError(
                    f"TELESCOPIC_IDENTITY_BROKEN on {tier} {sl_name}: {sum_three} != {tot_slots}"
                )
            t_dict["telescopic_shares_of_total_gain_pct"] = (
                {
                    "proto_share_pct": _norm_round2(t_dict["C_proto__ExecJudge_vs_N0"]["net_slots"] / tot_slots * 100.0),
                    "mt_jev_share_pct": _norm_round2(t_dict["C_mt_jev__JevMT_vs_ExecJudge"]["net_slots"] / tot_slots * 100.0),
                    "exam1_jev_share_pct": _norm_round2(t_dict["C_exam1_jev__JevAll_vs_JevMT"]["net_slots"] / tot_slots * 100.0),
                }
                if tot_slots > 0
                else None
            )
            contrasts_by_slice[sl_name][tier] = t_dict

    holm_2new_by_slice: dict[str, dict[str, Any]] = {}
    holm_6tier_by_slice: dict[str, dict[str, Any]] = {}
    for sl_name in slices:
        fam_2: dict[str, Any] = {}
        fam_6: dict[str, Any] = {}
        for cname, _, _ in contrast_specs:
            mc_2 = {t: contrasts_by_slice[sl_name][t][cname]["mcnemar_p_two_sided"] for t in T051_TIERS}
            tc_2 = {t: contrasts_by_slice[sl_name][t][cname]["task_cluster_sign_flip_p"] for t in T051_TIERS}
            sc_2 = {t: contrasts_by_slice[sl_name][t][cname]["scenario_cluster_sign_flip_p"] for t in T051_TIERS}
            fam_2[cname] = {
                "mcnemar_holm_2tier": holm_bonferroni(mc_2),
                "task_cluster_holm_2tier": holm_bonferroni(tc_2),
                "scenario_cluster_holm_2tier": holm_bonferroni(sc_2),
            }

            mc_6 = {t: contrasts_by_slice[sl_name][t][cname]["mcnemar_p_two_sided"] for t in ALL_SIX_TIERS}
            tc_6 = {t: contrasts_by_slice[sl_name][t][cname]["task_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
            sc_6 = {t: contrasts_by_slice[sl_name][t][cname]["scenario_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
            fam_6[cname] = {
                "mcnemar_holm_6tier": holm_bonferroni(mc_6),
                "task_cluster_holm_6tier": holm_bonferroni(tc_6),
                "scenario_cluster_holm_6tier": holm_bonferroni(sc_6),
            }
        holm_2new_by_slice[sl_name] = fam_2
        holm_6tier_by_slice[sl_name] = fam_6

    t051_ledger_reconciliation = reconcile_jev_ledger(
        t051_ledger_path,
        t051_uhold_path,
        slots_by_tier_arm,
        target_tiers=T051_TIERS,
        allow_partial=allow_partial,
    )
    t050_ledger_reconciliation = reconcile_jev_ledger(
        t050_ledger_path,
        t050_uhold_path,
        slots_by_tier_arm,
        target_tiers=T050_TIERS,
        allow_partial=False,
    )

    merged_self_profiles = {}
    merged_self_profiles.update(t050_cal_doc.get("models") or {})
    merged_self_profiles.update(t051_cal_doc.get("models") or {})

    return {
        "schema_version": "t051-full6-protocol-and-mt-ablation-summary-v1",
        "task_id": "T-051",
        "approved_design_spec_sha256": APPROVED_SPEC_SHA256,
        "t051_self_calibration_sha256": t051_cal_sha,
        "t050_self_calibration_sha256": t050_cal_sha,
        "jev_calibration_sha256": T043_JEV_CALIBRATION_SHA256,
        "self_calibration_profiles_all6": {t: merged_self_profiles[t] for t in ALL_SIX_TIERS if t in merged_self_profiles},
        "frozen_hashes": frozen_hashes,
        "completeness": completeness,
        "planned_arm_slots": planned_arm_slots,
        "observed_terminal_arm_slots": observed_terminal_arm_slots,
        "total_paired_slots": observed_terminal_arm_slots,
        "planned_four_rung_pairs": planned_four_rung_pairs,
        "per_slot_telescopic_verified_pairs": per_slot_telescopic_verified,
        "t051_ledger_reconciliation": t051_ledger_reconciliation,
        "t050_readonly_ledger_reconciliation": t050_ledger_reconciliation,
        "rungs_by_tier_bfcl_600": rungs_by_tier,
        "contrasts_by_slice": contrasts_by_slice,
        "holm_2new_by_slice": holm_2new_by_slice,
        "holm_6tier_by_slice": holm_6tier_by_slice,
        "miss_func_150_dissection": miss_func_by_tier,
        "t023_sc5_er_reference": {t: t023_ref["by_tier"][t] for t in ALL_SIX_TIERS},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-051 Unified 6x4 Protocol & Microtree Ablation on BFCL 600")
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_T051_RUNS)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_T051_LEDGER)
    ap.add_argument("--uhold-path", type=Path, default=DEFAULT_T051_UHOLD)
    ap.add_argument("--self-calibration-json", type=Path, default=DEFAULT_SELF_CALIBRATION_PATH)
    ap.add_argument("--output", type=Path, default=DEFAULT_SUMMARY_OUT)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    summary = analyze_t051(
        t051_runs_root=args.runs_root,
        t051_ledger_path=args.ledger_path,
        t051_uhold_path=args.uhold_path,
        t051_self_cal_path=args.self_calibration_json,
        allow_partial=args.allow_partial,
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.verify_only:
        if not args.output.is_file():
            raise RuntimeError(f"--verify-only failed: {args.output} does not exist")
        on_disk = args.output.read_text(encoding="utf-8")
        if on_disk != rendered:
            raise RuntimeError(f"--verify-only mismatch on {args.output}")
        print(f"[OK] Verified byte-identical summary at {args.output}", flush=True)
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"[OK] Wrote {args.output} ({len(rendered.encode('utf-8'))} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
