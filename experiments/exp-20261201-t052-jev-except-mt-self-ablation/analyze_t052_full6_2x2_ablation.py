#!/usr/bin/env python3
"""Unified 6-Scale x 5-Arm (`18,000` BFCL Slots, Full `2 x 2` + `N0`) Statistical, Mechanism & Ledger Analyzer for T-052.

Strictly implements S1.5 `approved_design_spec.md` (`4444449f...`) §1.1 & §2.4:
- Fail-closed completion gate across:
  1. `3,600` newly executed `T-052` slots (`JevExam1-SelfMT-NoE3` = `(Jev Exam I, Self MT-Judge)` across all 6 scales)
  2. `2,400` read-only `T-051` slots (`35b-a3b-awq`, `27b-awq` x `ExecJudge-NoE3`, `ExecJudge-JevMT-NoE3`)
  3. `4,800` read-only `T-050` slots (`0.8b`, `2b`, `4b`, `9b` x `ExecJudge-NoE3`, `ExecJudge-JevMT-NoE3`)
  4. `7,200` read-only `T-037`/`T-043`/`T-047` frozen `N0` & `U-Prog-Clean-NoE3` anchors across all 6 scales
  = `18,000` paired `BFCL 600` arm-slots (`3,600/3,600` 5-arm paired slot-tier units).
- Verifies BOTH Path A (`T-050/T-051`) and Path B (`T-052`) slot-by-slot telescopic identities AND computes
  the exact `2 x 2` interaction term `Delta_inter = [(Jev,Jev) - (Jev,Self)] - [(Self,Jev) - (Self,Self)]`
  with `325`-task & `183`-scenario cluster sign-flip p-values (`m<=16` exact 2^m; `m>16` 20,000 perms, `seed=20261130`)
  plus full 6-tier (`m=6`) Holm-Bonferroni corrections across all `9` slices.
- Reconciles `T-052` `jev_ledger.jsonl` to 8 decimals (`slot_vs_ledger_mismatch_count == 0` across all `3,600` `T_gate` slots).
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
T051_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"
for _p in (str(EXP_DIR), str(T051_DIR), str(T050_DIR), str(T047_DIR), str(T043_DIR)):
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
from analyze_t051_full6_ablation import (  # type: ignore  # noqa: E402
    BFCL_CATEGORIES,
    EXPECTED_BFCL_SCENARIO_CLUSTERS,
    EXPECTED_BFCL_TASK_CLUSTERS,
    FROZEN_BFCL600_ANCHORS,
    FROZEN_T050_BFCL600_ANCHORS,
    PERM_SEED,
    T037_N0_DIR,
    T043_LEDGER_PATH,
    T043_STAGE2_DIR,
    T047_RUNS_ROOT,
    T050_LEDGER_PATH,
    T050_RUNS_ROOT,
    T050_UHOLD_PATH,
    _norm_round2,
    assert_complete,
    compute_paired_contrast,
    dissect_miss_func_150,
    load_ablation_tier_arm_slots as load_t050_t051_slots,
    load_frozen_bfcl_anchor,
    reconcile_jev_ledger as reconcile_t050_t051_ledger,
)
from t050_jev_gateway import scan_ledger_unmatched_sent  # type: ignore  # noqa: E402
from t052_frozen_guard import (  # noqa: E402
    ALL_SIX_TIERS,
    APPROVED_SPEC_SHA256,
    FROZEN_JEV_SLUG,
    REPORT_DIR,
    T043_JEV_CALIBRATION_SHA256,
    T050_SELF_CALIBRATION_PATH,
    T050_SELF_CALIBRATION_SHA256,
    T051_SELF_CALIBRATION_PATH,
    T051_SELF_CALIBRATION_SHA256,
    T052_ARM,
    get_self_calibration_path_and_sha,
    is_synchronous_zero_charge_402_event,
    load_tgate_bfcl_manifest,
    load_verified_self_judge_profile,
    load_verified_tdev_bfcl_66,
    sha256_file,
    validate_slot_record_identity,
    verify_frozen_assets,
)

DEFAULT_T052_RUNS = EXP_DIR / "artifacts" / "runs"
DEFAULT_T052_LEDGER = EXP_DIR / "artifacts" / "online_ledger" / "jev_ledger.jsonl"
DEFAULT_T052_UHOLD = EXP_DIR / "artifacts" / "online_ledger" / "jev_unknown_holds.jsonl"
DEFAULT_SUMMARY_OUT = REPORT_DIR / "t052_full6_2x2_ablation_summary.json"

T051_RUNS_ROOT = (
    SSD_ROOT / "experiments" / "exp-20261201-t051-large-tier-self-and-jevmt-ablation" / "artifacts" / "runs"
)
T051_LEDGER_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"
    / "artifacts"
    / "online_ledger"
    / "jev_ledger.jsonl"
)
T051_UHOLD_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"
    / "artifacts"
    / "online_ledger"
    / "jev_unknown_holds.jsonl"
)

T050_TIERS: tuple[str, ...] = ("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b")
T051_TIERS: tuple[str, ...] = ("qwen3.5-35b-a3b-awq", "qwen3.5-27b-awq")

FROZEN_T051_BFCL600_ANCHORS: dict[tuple[str, str], int] = {
    ("qwen3.5-35b-a3b-awq", "ExecJudge-NoE3"): 342,
    ("qwen3.5-35b-a3b-awq", "ExecJudge-JevMT-NoE3"): 338,
    ("qwen3.5-27b-awq", "ExecJudge-NoE3"): 358,
    ("qwen3.5-27b-awq", "ExecJudge-JevMT-NoE3"): 374,
}

ALL_FIVE_ARMS: tuple[str, ...] = (
    "N0",
    "ExecJudge-NoE3",
    "ExecJudge-JevMT-NoE3",
    "JevExam1-SelfMT-NoE3",
    "U-Prog-Clean-NoE3",
)


def load_t052_tier_slots(
    runs_root: Path,
    *,
    executor_slug: str,
    allowed_keys: set[str],
    expected_self_cal_sha256: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not runs_root.is_dir():
        return out
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith(("wire_", "pilot_", "s25_")):
            continue
        bfcl_dir = run_dir / "slots" / executor_slug / T052_ARM / "bfcl"
        if not bfcl_dir.is_dir():
            continue
        for fp in sorted(bfcl_dir.glob("*.json")):
            if ".attempt_" in fp.name or ".err_" in fp.name:
                continue
            sid = fp.stem
            full_key = f"bfcl::{sid}"
            if full_key not in allowed_keys:
                continue
            rec = json.loads(fp.read_text(encoding="utf-8"))
            id_ok, id_err = validate_slot_record_identity(
                rec,
                expected_slot_id=sid,
                expected_arm=T052_ARM,
                expected_executor_slug=executor_slug,
                expected_self_cal_sha256=expected_self_cal_sha256,
            )
            if not id_ok:
                raise RuntimeError(f"T-052 slot identity mismatch ({fp}): {id_err}")
            if full_key in out:
                raise RuntimeError(f"DUPLICATE_T052_SLOT ({executor_slug}::{T052_ARM}::{full_key}) across runs in {runs_root}")
            out[full_key] = rec
    return out


def summarize_rung_v2(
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
    sum_action_jev_http = 0
    has_action_jev_split = True
    sum_mt_jev_http = 0
    has_mt_jev_split = True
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

        act_jev_h = int(rec.get("action_judge_jev_http_calls_total") or 0)
        mt_jev_h = int(rec.get("mt_judge_jev_http_calls_total") or 0)
        if rec.get("judge_slug") == FROZEN_JEV_SLUG:
            # Frozen R3 (T-043/T-047): total Jev HTTP recorded, stage split not stored as top-level fields
            j_tot = int(rec.get("judge_http_calls_total") or 0)
            sum_judge_jev_http += j_tot
            if j_tot > 0 and "action_judge_jev_http_calls_total" not in rec:
                has_action_jev_split = False
            if j_tot > 0 and "mt_judge_jev_http_calls_total" not in rec:
                has_mt_jev_split = False
        elif rec.get("action_judge_slug") == FROZEN_JEV_SLUG:
            # T-052 JevExam1-SelfMT-NoE3: Exam I = Jev, MT = Self
            sum_action_jev_http += act_jev_h
            sum_mt_jev_http += mt_jev_h
            sum_judge_jev_http += act_jev_h + mt_jev_h
        else:
            # N0 (0 calls), R1 ExecJudge (0 Jev calls), R2 JevMT (0 Exam I Jev calls, mt_jev_h > 0)
            sum_action_jev_http += act_jev_h
            sum_mt_jev_http += mt_jev_h
            sum_judge_jev_http += act_jev_h + mt_jev_h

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
                if isinstance(chosen_sig, str) and chosen_sig:
                    for sp in sps:
                        if sp.get("had_error"):
                            sum_err_probes += 1
                            if sp.get("action_sig") != chosen_sig:
                                sum_err_filtered_probes += 1
            mta = tr.get("mt_arbitrator")
            mt_jcs_step = [
                jc
                for jc in (tr.get("judge_calls") or [])
                if jc.get("level") == "mt_judge" and int(jc.get("batched_call_index") or 0) == 0
            ]
            if mt_jcs_step:
                sum_mt_judge_calls += len(mt_jcs_step)
            elif isinstance(mta, Mapping):
                sum_mt_judge_calls += 1
            if isinstance(mta, Mapping):
                if tr.get("intervened"):
                    sum_mt_guided_won += 1
                else:
                    sum_mt_a0_kept += 1

    mt_completed = sum_mt_guided_won + sum_mt_a0_kept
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
        "mt_completed_decisions": mt_completed,
        "mt_a0_kept": sum_mt_a0_kept,
        "mt_guided_won": sum_mt_guided_won,
        "mt_guided_win_rate_pct": (
            _norm_round2(sum_mt_guided_won / max(1, mt_completed) * 100.0) if mt_completed else 0.0
        ),
        "sandbox_probes_total": sum_probes,
        "sandbox_err_probes": sum_err_probes,
        "sandbox_err_filtered_probes": sum_err_filtered_probes,
        "sandbox_err_filter_rate_pct": (
            _norm_round2(sum_err_filtered_probes / max(1, sum_err_probes) * 100.0) if sum_err_probes else 0.0
        ),
        "action_judge_jev_http_calls": (
            sum_action_jev_http if (has_action_jev_split or sum_judge_jev_http == 0) else None
        ),
        "mt_judge_jev_http_calls": sum_mt_jev_http if (has_mt_jev_split or sum_judge_jev_http == 0) else None,
        "jev_http_calls_split_recorded": bool((has_action_jev_split and has_mt_jev_split) or sum_judge_jev_http == 0),
        "judge_jev_http_calls_total": sum_judge_jev_http,
        "jev_input_tokens": jev_in_tok,
        "has_slot_cost_field": has_slot_cost_field,
        "cost_accounting_source": "slot_json_sum" if (has_slot_cost_field or sum_judge_jev_http == 0) else "pending_run_ledger",
        "external_api_cost_usd_str": f"{cost_dec:.8f}" if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
        "external_api_cost_usd": float(cost_dec) if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
        "lifetime_external_api_cost_usd_str": (
            f"{lifetime_cost_dec:.8f}" if (has_slot_cost_field or sum_judge_jev_http == 0) else None
        ),
        "lifetime_external_api_cost_usd": float(lifetime_cost_dec) if (has_slot_cost_field or sum_judge_jev_http == 0) else None,
    }


def compute_2x2_interaction(
    *,
    slots_self_self: Mapping[str, Mapping[str, Any]],
    slots_self_jev: Mapping[str, Mapping[str, Any]],
    slots_jev_self: Mapping[str, Mapping[str, Any]],
    slots_jev_jev: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    task_cluster_by_key: Mapping[str, str],
    scen_cluster_by_key: Mapping[str, str],
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """Compute `Delta_inter = [(Jev,Jev) - (Jev,Self)] - [(Self,Jev) - (Self,Self)]`."""
    by_task_cl: dict[str, list[float]] = {}
    by_scen_cl: dict[str, list[float]] = {}
    diff_hist: Counter[int] = Counter()
    net_inter_slots = 0

    for k in planned_keys:
        y00, _ = _strict_slot_outcome(slots_self_self.get(k))
        y01, _ = _strict_slot_outcome(slots_self_jev.get(k))
        y10, _ = _strict_slot_outcome(slots_jev_self.get(k))
        y11, _ = _strict_slot_outcome(slots_jev_jev.get(k))
        d_int = (int(y11) - int(y10)) - (int(y01) - int(y00))
        net_inter_slots += d_int
        diff_hist[d_int] += 1
        by_task_cl.setdefault(task_cluster_by_key[k], []).append(float(d_int))
        by_scen_cl.setdefault(scen_cluster_by_key[k], []).append(float(d_int))

    n_plan = len(planned_keys)
    task_sums = [sum(v) for v in by_task_cl.values()]
    task_means = [sum(v) / len(v) for v in by_task_cl.values()]
    scen_sums = [sum(v) for v in by_scen_cl.values()]
    return {
        "n_planned": n_plan,
        "n_task_clusters": len(by_task_cl),
        "n_scenario_clusters": len(by_scen_cl),
        "net_interaction_slots": net_inter_slots,
        "net_interaction_pp": _norm_round2(net_inter_slots / max(1, n_plan) * 100.0),
        "slot_diff_histogram": {str(dv): int(diff_hist.get(dv, 0)) for dv in (-2, -1, 0, 1, 2)},
        "task_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(task_sums, n_perm=20000, seed=seed),
        "scenario_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(scen_sums, n_perm=20000, seed=seed),
        "equal_task_mean_interaction_pp": _norm_round2((sum(task_means) / max(1, len(by_task_cl))) * 100.0),
        "equal_task_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(task_means, n_perm=20000, seed=seed),
    }


def _scan_explicit_unmatched_sent(ledger_path: Path, uhold_path: Path) -> list[dict[str, Any]]:
    """Scan explicit `ledger_path` and `uhold_path` in chronological order for any open `sent` record."""
    open_by_attempt: dict[str, dict[str, Any]] = {}
    terminal_events = {
        "ok",
        "unknown_hold",
        "judge_error",
        "refused_429_529",
        "refused_400_max_tokens",
        "long_context_400_retry",
        "not_sent_pre_connect",
    }
    if ledger_path.is_file():
        for line_no, raw in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            ev = str(rec.get("event") or "")
            aid = str(rec.get("attempt_id") or "") or f"line_{line_no}"
            if ev == "sent":
                open_by_attempt[aid] = {"line": line_no, "record": rec}
            elif ev in terminal_events:
                open_by_attempt.pop(aid, None)
    if uhold_path.is_file():
        for raw in uhold_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            aid = str(rec.get("attempt_id") or "")
            if aid:
                open_by_attempt.pop(aid, None)
    return list(open_by_attempt.values())


def reconcile_t052_ledger(
    ledger_path: Path,
    uhold_path: Path,
    slots_by_tier_arm: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    *,
    target_tiers: Sequence[str],
    allow_partial: bool = False,
) -> dict[str, Any]:
    unmatched_sent = _scan_explicit_unmatched_sent(ledger_path, uhold_path)
    if unmatched_sent:
        raise RuntimeError(f"LEDGER_UNMATCHED_SENT: {len(unmatched_sent)} open sent records in {ledger_path}")

    target_set = set(target_tiers)
    _, tg_manifest_slots = load_tgate_bfcl_manifest()
    tdev_66_ids = set(load_verified_tdev_bfcl_66())
    allowed_tgate_lsids = {
        f"{t}::{T052_ARM}::{s['slot_id']}" for t in target_set for s in tg_manifest_slots
    }
    allowed_tdev_lsids = {f"{t}::{T052_ARM}::{sid}" for t in target_set for sid in tdev_66_ids}
    present_tgate_lsids = {
        str(rec.get("ledger_slot_id"))
        for (tier, arm), smap in slots_by_tier_arm.items()
        if tier in target_set and arm == T052_ARM
        for rec in smap.values()
        if rec.get("ledger_slot_id")
    }
    if not present_tgate_lsids.issubset(allowed_tgate_lsids):
        bad = sorted(present_tgate_lsids - allowed_tgate_lsids)
        raise RuntimeError(f"INVALID_PRESENT_TGATE_LEDGER_SLOT_IDS: {bad[:5]}")
    recognized_lsids = allowed_tgate_lsids | allowed_tdev_lsids

    req_to_slot: dict[str, str] = {}
    att_to_slot: dict[str, str] = {}
    req_to_lines: dict[str, list[int]] = {}
    att_to_lines: dict[str, list[int]] = {}
    open_sent_by_aid: dict[str, int] = {}
    open_sent_by_rid: dict[str, int] = {}
    sent_line_for_billed_idx: dict[int, int] = {}
    terminal_frozen_lsids: set[str] = set()
    dispatch_lines_by_lsid: dict[str, list[int]] = {}
    hold_lines_by_lsid: dict[str, list[int]] = {}
    total_ok = 0
    total_429_529 = 0
    total_400_long_retry = 0
    total_402_billing = 0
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

    ledger_lines = ledger_path.read_text(encoding="utf-8").splitlines() if ledger_path.is_file() else []
    n_ledger_lines = len(ledger_lines)
    for idx, ln in enumerate(ledger_lines):
        if not ln.strip():
            continue
        r = json.loads(ln)
        ev = str(r.get("event") or "")
        rid = str(r.get("request_id") or "")
        aid = str(r.get("attempt_id") or "")
        sid = str(r.get("slot_id") or "")
        if sid:
            if rid:
                req_to_slot[rid] = sid
            if aid:
                att_to_slot[aid] = sid
        if ev == "sent":
            if rid:
                req_to_lines.setdefault(rid, []).append(idx)
                open_sent_by_rid[rid] = idx
            if aid:
                att_to_lines.setdefault(aid, []).append(idx)
                open_sent_by_aid[aid] = idx
        elif sid:
            if rid:
                req_to_lines.setdefault(rid, []).append(idx)
            if aid:
                att_to_lines.setdefault(aid, []).append(idx)

        eff_sid = sid or att_to_slot.get(aid, "") or req_to_slot.get(rid, "")
        if ev in (
            "request_bound",
            "sent",
            "ok",
            "judge_error",
            "unknown_hold",
            "refused_429_529",
            "refused_400_max_tokens",
            "not_sent_pre_connect",
        ):
            if eff_sid not in recognized_lsids:
                raise RuntimeError(
                    f"UNATTRIBUTED_T052_LEDGER_ENTRY ({ledger_path}:{idx + 1}): event={ev!r} slot_id={eff_sid!r}"
                )
        if ev == "sent":
            stg = str(r.get("stage") or "")
            if stg != "uprog_blind_exam1":
                raise RuntimeError(
                    f"ILLEGAL_T052_SENT_STAGE ({ledger_path}:{idx + 1}): expected 'uprog_blind_exam1', got {stg!r} on {eff_sid!r}"
                )
        elif r.get("stage") is not None and str(r.get("stage")) != "uprog_blind_exam1":
            raise RuntimeError(
                f"ILLEGAL_T052_LEDGER_STAGE ({ledger_path}:{idx + 1}): expected 'uprog_blind_exam1', got {r.get('stage')!r} on {eff_sid!r}"
            )
        if ev in ("request_bound", "sent"):
            if eff_sid in terminal_frozen_lsids:
                raise RuntimeError(
                    f"LEDGER_REPLAY_AFTER_TERMINAL ({ledger_path}:{idx + 1}): new {ev!r} after terminal hold/judge_error on {eff_sid!r}"
                )
            dispatch_lines_by_lsid.setdefault(eff_sid, []).append(idx)

        eff_ev = "refused_402_billing" if is_synchronous_zero_charge_402_event(r) else ev
        parsed_ledger_events.append((idx, eff_sid, eff_ev, r))
        if eff_ev == "ok":
            matched_sent = open_sent_by_aid.pop(aid, None) if aid else None
            if matched_sent is None and rid:
                matched_sent = open_sent_by_rid.pop(rid, None)
            elif rid:
                open_sent_by_rid.pop(rid, None)
            if matched_sent is None:
                raise RuntimeError(
                    f"LEDGER_OK_WITHOUT_PRECEDING_SENT ({ledger_path}:{idx + 1}): request_id={rid!r} attempt_id={aid!r}"
                )
            sent_line_for_billed_idx[idx] = matched_sent
            total_ok += 1
            c = Decimal(str(r.get("cost_usd") or "0"))
            in_t = int(r.get("input_tokens") or 0)
            out_t = int(r.get("output_tokens") or 0)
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
        elif eff_ev == "refused_402_billing":
            matched_sent_402 = open_sent_by_aid.pop(aid, None) if aid else None
            if matched_sent_402 is None and rid:
                matched_sent_402 = open_sent_by_rid.pop(rid, None)
            elif rid:
                open_sent_by_rid.pop(rid, None)
            if matched_sent_402 is None:
                raise RuntimeError(
                    f"LEDGER_402_WITHOUT_PRECEDING_SENT ({ledger_path}:{idx + 1}): request_id={rid!r} attempt_id={aid!r}"
                )
            total_402_billing += 1
        elif eff_ev == "judge_error":
            matched_sent_je = open_sent_by_aid.pop(aid, None) if aid else None
            if matched_sent_je is None and rid:
                matched_sent_je = open_sent_by_rid.pop(rid, None)
            elif rid:
                open_sent_by_rid.pop(rid, None)
            jerr_by_lsid[eff_sid] += 1
            terminal_frozen_lsids.add(eff_sid)
            if r.get("usage_available") is True:
                if matched_sent_je is None:
                    raise RuntimeError(
                        f"LEDGER_BILLED_JUDGE_ERROR_WITHOUT_PRECEDING_SENT ({ledger_path}:{idx + 1}): request_id={rid!r}"
                    )
                sent_line_for_billed_idx[idx] = matched_sent_je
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
            if aid:
                open_sent_by_aid.pop(aid, None)
            if rid:
                open_sent_by_rid.pop(rid, None)
            terminal_frozen_lsids.add(eff_sid)
            hold_lines_by_lsid.setdefault(eff_sid, []).append(idx)
            uk = aid or rid or f"l:{idx}"
            if uk not in seen_hold_ids:
                seen_hold_ids.add(uk)
                holds_by_lsid[eff_sid] += 1
        elif ev == "refused_429_529":
            if aid:
                open_sent_by_aid.pop(aid, None)
            total_429_529 += 1
        elif ev == "refused_400_max_tokens":
            if aid:
                open_sent_by_aid.pop(aid, None)
            total_400_long_retry += 1

    if uhold_path.is_file():
        for uidx, ln in enumerate(uhold_path.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("request_id") or "")
            aid = str(r.get("attempt_id") or "")
            eff_sid = str(r.get("slot_id") or "") or att_to_slot.get(aid, "") or req_to_slot.get(rid, "")
            if eff_sid not in recognized_lsids:
                raise RuntimeError(f"UNATTRIBUTED_T052_UHOLD_ENTRY ({uhold_path}:{uidx + 1}): slot_id={eff_sid!r}")
            if r.get("stage") is not None and str(r.get("stage")) != "uprog_blind_exam1":
                raise RuntimeError(
                    f"ILLEGAL_T052_UHOLD_STAGE ({uhold_path}:{uidx + 1}): stage={r.get('stage')!r} on {eff_sid!r}"
                )
            cand_lines = att_to_lines.get(aid) if aid in att_to_lines else req_to_lines.get(rid)
            orig_line = min(cand_lines) if cand_lines else None
            if orig_line is not None:
                hold_lines_by_lsid.setdefault(eff_sid, []).append(orig_line)
                if any(dl > orig_line for dl in dispatch_lines_by_lsid.get(eff_sid, ())):
                    raise RuntimeError(
                        f"LEDGER_REPLAY_AFTER_UHOLD ({uhold_path}:{uidx + 1}): later dispatch after held line {orig_line} on {eff_sid!r}"
                    )
            uk = aid or rid or f"u:{uidx}"
            if uk not in seen_hold_ids:
                seen_hold_ids.add(uk)
                holds_by_lsid[eff_sid] += 1

    # Index parsed events by lsid for O(1) window verification across 3,600 T_gate slots!
    events_by_lsid: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    for l_idx, e_sid, ev_w, r_w in parsed_ledger_events:
        if ev_w in ("ok", "judge_error"):
            events_by_lsid.setdefault(e_sid, []).append((l_idx, ev_w, r_w))

    slot_attempt_sum = Decimal("0")
    slot_lifetime_sum = Decimal("0")
    mismatch_count = 0
    for (tier, arm), smap in slots_by_tier_arm.items():
        if tier not in target_set or arm != T052_ARM:
            continue
        for rec in smap.values():
            lsid = str(rec.get("ledger_slot_id") or "")
            acct = rec.get("jev_accounting") or {}
            tok = rec.get("tokens") or {}
            slot_att = Decimal(
                str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}")
            )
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
            slot_ok_life = int(
                acct.get("lifetime_ok_calls") if acct.get("lifetime_ok_calls") is not None else slot_ok_att
            )
            slot_jerr_att = int(acct.get("judge_errors") or 0)
            slot_jerr_life = int(
                acct.get("lifetime_judge_errors") if acct.get("lifetime_judge_errors") is not None else slot_jerr_att
            )
            slot_holds_life = int(acct.get("lifetime_unknown_holds") or 0)
            slot_in = int(tok.get("jev_input_tokens") or 0)
            slot_out = int(tok.get("jev_output_tokens") or 0)
            acct_in = int(acct.get("input_tokens") or 0)
            acct_out = int(acct.get("output_tokens") or 0)

            raw_ws = acct.get("attempt_start_ledger_line")
            raw_we = acct.get("attempt_end_ledger_line")
            has_valid_bounds = (
                isinstance(raw_ws, int)
                and not isinstance(raw_ws, bool)
                and isinstance(raw_we, int)
                and not isinstance(raw_we, bool)
                and 0 <= raw_ws <= raw_we <= n_ledger_lines
            )
            window_mismatch = not has_valid_bounds
            if has_valid_bounds:
                w_start = int(raw_ws)
                w_end = int(raw_we)
                win_c = Decimal("0")
                win_ok = 0
                win_jerr = 0
                win_in = 0
                win_out = 0
                for l_idx, ev_w, r_w in events_by_lsid.get(lsid, ()):
                    if l_idx < w_start or l_idx >= w_end:
                        continue
                    if ev_w == "ok":
                        s_idx = sent_line_for_billed_idx.get(l_idx)
                        if s_idx is None or s_idx < w_start or s_idx >= l_idx:
                            window_mismatch = True
                        win_ok += 1
                        win_c += Decimal(str(r_w.get("cost_usd") or "0"))
                        win_in += int(r_w.get("input_tokens") or 0)
                        win_out += int(r_w.get("output_tokens") or 0)
                    elif ev_w == "judge_error":
                        win_jerr += 1
                        if r_w.get("usage_available") is True:
                            s_idx_je = sent_line_for_billed_idx.get(l_idx)
                            if s_idx_je is None or s_idx_je < w_start or s_idx_je >= l_idx:
                                window_mismatch = True
                            win_c += Decimal(str(r_w.get("cost_usd") or "0"))
                            win_in += int(r_w.get("input_tokens") or 0)
                            win_out += int(r_w.get("output_tokens") or 0)
                win_holds_exist = any(w_start <= hl < w_end for hl in hold_lines_by_lsid.get(lsid, ()))
                if win_holds_exist and int(acct.get("unknown_holds") or 0) < 1:
                    window_mismatch = True
                if (
                    slot_att != win_c
                    or slot_ok_att != win_ok
                    or slot_jerr_att != win_jerr
                    or slot_in != win_in
                    or slot_out != win_out
                ):
                    window_mismatch = True

            full_lifetime_attempt = slot_ok_life == slot_ok_att and slot_jerr_life == slot_jerr_att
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
                or window_mismatch
                or int(rec.get("mt_judge_jev_http_calls_total") or 0) != 0
                or (
                    rec.get("status") == "ok"
                    and int(rec.get("action_judge_jev_http_calls_total") or 0) != slot_ok_att
                )
                or (
                    full_lifetime_attempt
                    and (slot_att != led_c or slot_in != led_in or slot_out != led_out or slot_ok_att != led_ok)
                )
            ):
                mismatch_count += 1
            if led_holds > 0 and rec.get("status") != "unknown_hold":
                raise RuntimeError(f"LEDGER_HOLD_MASKED_AS_{rec.get('status')} on {lsid}")
            if led_jerr > 0 and rec.get("status") == "ok":
                raise RuntimeError(f"LEDGER_JUDGE_ERROR_MASKED_AS_OK on {lsid}")

    expected_gate_sum = present_tgate_cost if allow_partial else tgate_cost
    if slot_lifetime_sum != expected_gate_sum or mismatch_count > 0:
        raise RuntimeError(
            f"LEDGER_CLOSURE_MISMATCH ({ledger_path}): slot_lifetime_sum={slot_lifetime_sum:.8f} vs "
            f"expected_gate_sum={expected_gate_sum:.8f} (mismatches={mismatch_count})"
        )

    return {
        "total_ok_calls": total_ok,
        "total_retry_429_529": total_429_529,
        "total_refused_400_long_ctx_retry": total_400_long_retry,
        "total_refused_402_billing": total_402_billing,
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


def count_terminal_and_verified_5arm_groups(
    slots_by_tier_arm: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    *,
    tiers: Sequence[str],
    planned_keys: Sequence[str],
) -> tuple[int, int]:
    terminal_statuses = {"ok", "model_contract_error", "unknown_hold"}
    n_terminal = 0
    n_verified = 0
    for tier in tiers:
        arm_maps = {arm: slots_by_tier_arm[(tier, arm)] for arm in ALL_FIVE_ARMS}
        for k in planned_keys:
            present_all = True
            outcomes: dict[str, int] = {}
            for arm, amap in arm_maps.items():
                rec = amap.get(k)
                st_r = str(rec.get("status") or "") if rec is not None else ""
                is_valid_terminal = (
                    (st_r == "ok" and rec.get("scored") is True)
                    or st_r in ("model_contract_error", "unknown_hold")
                ) if rec is not None else False
                if rec is None or not is_valid_terminal:
                    present_all = False
                else:
                    n_terminal += 1
                    succ, _ = _strict_slot_outcome(rec)
                    outcomes[arm] = int(succ)
            if present_all:
                y_n0 = outcomes["N0"]
                y_ss = outcomes["ExecJudge-NoE3"]
                y_sj = outcomes["ExecJudge-JevMT-NoE3"]
                y_js = outcomes["JevExam1-SelfMT-NoE3"]
                y_jj = outcomes["U-Prog-Clean-NoE3"]
                tot = y_jj - y_n0
                path_a = (y_ss - y_n0) + (y_sj - y_ss) + (y_jj - y_sj)
                path_b = (y_ss - y_n0) + (y_js - y_ss) + (y_jj - y_js)
                if path_a != tot or path_b != tot:
                    raise RuntimeError(f"PER_SLOT_TELESCOPIC_FAIL on {tier} {k}: {outcomes}")
                n_verified += 1
    return n_terminal, n_verified


def analyze_t052(
    *,
    t052_runs_root: Path = DEFAULT_T052_RUNS,
    t052_ledger_path: Path = DEFAULT_T052_LEDGER,
    t052_uhold_path: Path = DEFAULT_T052_UHOLD,
    t051_runs_root: Path = T051_RUNS_ROOT,
    t051_ledger_path: Path = T051_LEDGER_PATH,
    t051_uhold_path: Path = T051_UHOLD_PATH,
    t050_runs_root: Path = T050_RUNS_ROOT,
    t050_ledger_path: Path = T050_LEDGER_PATH,
    t050_uhold_path: Path = T050_UHOLD_PATH,
    t037_n0_dir: Path = T037_N0_DIR,
    t043_stage2_dir: Path = T043_STAGE2_DIR,
    t047_runs_root: Path = T047_RUNS_ROOT,
    allow_partial: bool = False,
) -> dict[str, Any]:
    frozen_hashes = verify_frozen_assets()
    for tier in ALL_SIX_TIERS:
        load_verified_self_judge_profile(tier)

    t050_cal_doc = json.loads(T050_SELF_CALIBRATION_PATH.read_text(encoding="utf-8"))
    t051_cal_doc = json.loads(T051_SELF_CALIBRATION_PATH.read_text(encoding="utf-8"))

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
        _, self_cal_sha = get_self_calibration_path_and_sha(tier)

        # 1. Frozen N0 & U-Prog-Clean-NoE3 anchors (7,200 slots)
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

        # 2. Frozen T-050 / T-051 ExecJudge-NoE3 & ExecJudge-JevMT-NoE3 (7,200 slots)
        for arm in ("ExecJudge-NoE3", "ExecJudge-JevMT-NoE3"):
            if tier in T050_TIERS:
                s_ab = load_t050_t051_slots(
                    t050_runs_root,
                    executor_slug=tier,
                    arm=arm,
                    allowed_keys=bfcl_600_set,
                    expected_self_cal_sha256=T050_SELF_CALIBRATION_SHA256,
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
                s_ab = load_t050_t051_slots(
                    t051_runs_root,
                    executor_slug=tier,
                    arm=arm,
                    allowed_keys=bfcl_600_set,
                    expected_self_cal_sha256=T051_SELF_CALIBRATION_SHA256,
                )
                completeness[f"{tier}::{arm}_t051_frozen"] = assert_complete(
                    s_ab, bfcl_600, label=f"{tier}::{arm}_t051_frozen", allow_partial=allow_partial
                )
                if len(s_ab) == 600:
                    got_t51 = sum(1 for k in bfcl_600 if _strict_slot_outcome(s_ab.get(k))[0])
                    exp_t51 = FROZEN_T051_BFCL600_ANCHORS[(tier, arm)]
                    if got_t51 != exp_t51:
                        raise RuntimeError(
                            f"FROZEN_T051_ANCHOR_PASS_MISMATCH [{tier}::{arm}]: got {got_t51}, expected {exp_t51}"
                        )
            slots_by_tier_arm[(tier, arm)] = s_ab

        # 3. Newly executed T-052 JevExam1-SelfMT-NoE3 (3,600 slots)
        s_t052 = load_t052_tier_slots(
            t052_runs_root,
            executor_slug=tier,
            allowed_keys=bfcl_600_set,
            expected_self_cal_sha256=self_cal_sha,
        )
        completeness[f"{tier}::{T052_ARM}_t052_new"] = assert_complete(
            s_t052, bfcl_600, label=f"{tier}::{T052_ARM}_t052_new", allow_partial=allow_partial
        )
        slots_by_tier_arm[(tier, T052_ARM)] = s_t052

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
        ("C_mt_jev_given_self_exam1__JevMT_vs_ExecJudge", "ExecJudge-JevMT-NoE3", "ExecJudge-NoE3"),
        ("C_exam1_jev_given_jev_mt__JevAll_vs_JevMT", "U-Prog-Clean-NoE3", "ExecJudge-JevMT-NoE3"),
        ("C_exam1_jev_given_self_mt__JevExam1SelfMT_vs_ExecJudge", "JevExam1-SelfMT-NoE3", "ExecJudge-NoE3"),
        ("C_mt_jev_given_jev_exam1__JevAll_vs_JevExam1SelfMT", "U-Prog-Clean-NoE3", "JevExam1-SelfMT-NoE3"),
        ("C_jev_exam1_self_mt_over_n0__JevExam1SelfMT_vs_N0", "JevExam1-SelfMT-NoE3", "N0"),
        ("C_jev_mt_over_n0__JevMT_vs_N0", "ExecJudge-JevMT-NoE3", "N0"),
        ("C_diagonal_swap__JevExam1SelfMT_vs_JevMT", "JevExam1-SelfMT-NoE3", "ExecJudge-JevMT-NoE3"),
        ("C_jev_over_self__JevAll_vs_ExecJudge", "U-Prog-Clean-NoE3", "ExecJudge-NoE3"),
        ("C_total__JevAll_vs_N0", "U-Prog-Clean-NoE3", "N0"),
    )

    planned_arm_slots = len(ALL_SIX_TIERS) * len(ALL_FIVE_ARMS) * len(bfcl_600)
    planned_five_arm_groups = len(ALL_SIX_TIERS) * len(bfcl_600)
    observed_terminal_arm_slots, per_slot_dual_telescopic_verified = count_terminal_and_verified_5arm_groups(
        slots_by_tier_arm,
        tiers=ALL_SIX_TIERS,
        planned_keys=bfcl_600,
    )
    if not allow_partial and (
        observed_terminal_arm_slots != planned_arm_slots
        or per_slot_dual_telescopic_verified != planned_five_arm_groups
    ):
        raise RuntimeError(
            f"INCOMPLETE_5ARM_MATRIX: terminal={observed_terminal_arm_slots}/{planned_arm_slots}, "
            f"groups={per_slot_dual_telescopic_verified}/{planned_five_arm_groups}"
        )

    arms_by_tier: dict[str, dict[str, Any]] = {}
    contrasts_by_slice: dict[str, dict[str, dict[str, Any]]] = {sl: {} for sl in slices}
    interactions_by_slice: dict[str, dict[str, dict[str, Any]]] = {sl: {} for sl in slices}
    miss_func_by_tier: dict[str, dict[str, Any]] = {}

    for tier in ALL_SIX_TIERS:
        arms_by_tier[tier] = {
            arm: summarize_rung_v2(slots_by_tier_arm[(tier, arm)], bfcl_600) for arm in ALL_FIVE_ARMS
        }
        r_clean = arms_by_tier[tier]["U-Prog-Clean-NoE3"]
        if (
            tier == "qwen3.5-4b"
            and r_clean["cost_accounting_source"] == "pending_run_ledger"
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
                r_clean["cost_accounting_source"] = "t043_stage2_ledger_scoped"
                r_clean["jev_input_tokens"] = int(t043_cost.get("input_tokens") or 0)
                r_clean["external_api_cost_usd_str"] = f"{c43:.8f}"
                r_clean["external_api_cost_usd"] = float(c43)
                r_clean["lifetime_external_api_cost_usd_str"] = f"{c43:.8f}"
                r_clean["lifetime_external_api_cost_usd"] = float(c43)

        miss_func_by_tier[tier] = {
            arm: dissect_miss_func_150(slots_by_tier_arm[(tier, arm)], mf_150, heldout_tools)
            for arm in ALL_FIVE_ARMS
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
            tot_slots = t_dict["C_total__JevAll_vs_N0"]["net_slots"]
            sum_path_a = (
                t_dict["C_proto__ExecJudge_vs_N0"]["net_slots"]
                + t_dict["C_mt_jev_given_self_exam1__JevMT_vs_ExecJudge"]["net_slots"]
                + t_dict["C_exam1_jev_given_jev_mt__JevAll_vs_JevMT"]["net_slots"]
            )
            sum_path_b = (
                t_dict["C_proto__ExecJudge_vs_N0"]["net_slots"]
                + t_dict["C_exam1_jev_given_self_mt__JevExam1SelfMT_vs_ExecJudge"]["net_slots"]
                + t_dict["C_mt_jev_given_jev_exam1__JevAll_vs_JevExam1SelfMT"]["net_slots"]
            )
            if sum_path_a != tot_slots or sum_path_b != tot_slots:
                raise RuntimeError(
                    f"DUAL_TELESCOPIC_IDENTITY_BROKEN on {tier} {sl_name}: "
                    f"path_a={sum_path_a}, path_b={sum_path_b}, total={tot_slots}"
                )

            inter = compute_2x2_interaction(
                slots_self_self=slots_by_tier_arm[(tier, "ExecJudge-NoE3")],
                slots_self_jev=slots_by_tier_arm[(tier, "ExecJudge-JevMT-NoE3")],
                slots_jev_self=slots_by_tier_arm[(tier, "JevExam1-SelfMT-NoE3")],
                slots_jev_jev=slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")],
                planned_keys=sl_keys,
                task_cluster_by_key=task_cluster_by_key,
                scen_cluster_by_key=scen_cluster_by_key,
            )
            expected_inter = (
                t_dict["C_mt_jev_given_jev_exam1__JevAll_vs_JevExam1SelfMT"]["net_slots"]
                - t_dict["C_mt_jev_given_self_exam1__JevMT_vs_ExecJudge"]["net_slots"]
            )
            if inter["net_interaction_slots"] != expected_inter:
                raise RuntimeError(
                    f"INTERACTION_IDENTITY_BROKEN on {tier} {sl_name}: "
                    f"{inter['net_interaction_slots']} != {expected_inter}"
                )
            t_dict["path_b_shares_of_total_gain_pct"] = (
                {
                    "proto_share_pct": _norm_round2(
                        t_dict["C_proto__ExecJudge_vs_N0"]["net_slots"] / tot_slots * 100.0
                    ),
                    "exam1_jev_given_self_mt_share_pct": _norm_round2(
                        t_dict["C_exam1_jev_given_self_mt__JevExam1SelfMT_vs_ExecJudge"]["net_slots"]
                        / tot_slots
                        * 100.0
                    ),
                    "mt_jev_given_jev_exam1_share_pct": _norm_round2(
                        t_dict["C_mt_jev_given_jev_exam1__JevAll_vs_JevExam1SelfMT"]["net_slots"] / tot_slots * 100.0
                    ),
                }
                if tot_slots > 0
                else None
            )
            contrasts_by_slice[sl_name][tier] = t_dict
            interactions_by_slice[sl_name][tier] = inter

    holm_6tier_by_slice: dict[str, dict[str, Any]] = {}
    for sl_name in slices:
        fam_6: dict[str, Any] = {}
        for cname, _, _ in contrast_specs:
            mc_6 = {t: contrasts_by_slice[sl_name][t][cname]["mcnemar_p_two_sided"] for t in ALL_SIX_TIERS}
            tc_6 = {t: contrasts_by_slice[sl_name][t][cname]["task_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
            sc_6 = {t: contrasts_by_slice[sl_name][t][cname]["scenario_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
            fam_6[cname] = {
                "mcnemar_holm_6tier": holm_bonferroni(mc_6),
                "task_cluster_holm_6tier": holm_bonferroni(tc_6),
                "scenario_cluster_holm_6tier": holm_bonferroni(sc_6),
            }
        tc_int = {t: interactions_by_slice[sl_name][t]["task_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
        sc_int = {t: interactions_by_slice[sl_name][t]["scenario_cluster_sign_flip_p"] for t in ALL_SIX_TIERS}
        fam_6["Delta_interaction_2x2"] = {
            "task_cluster_holm_6tier": holm_bonferroni(tc_int),
            "scenario_cluster_holm_6tier": holm_bonferroni(sc_int),
        }
        holm_6tier_by_slice[sl_name] = fam_6

    t052_ledger_reconciliation = reconcile_t052_ledger(
        t052_ledger_path,
        t052_uhold_path,
        slots_by_tier_arm,
        target_tiers=ALL_SIX_TIERS,
        allow_partial=allow_partial,
    )
    t051_ledger_reconciliation = reconcile_t050_t051_ledger(
        t051_ledger_path,
        t051_uhold_path,
        slots_by_tier_arm,
        target_tiers=T051_TIERS,
        allow_partial=False,
    )
    t050_ledger_reconciliation = reconcile_t050_t051_ledger(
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
        "schema_version": "t052-full6-2x2-judge-ablation-summary-v1",
        "task_id": "T-052",
        "approved_design_spec_sha256": APPROVED_SPEC_SHA256,
        "t051_self_calibration_sha256": T051_SELF_CALIBRATION_SHA256,
        "t050_self_calibration_sha256": T050_SELF_CALIBRATION_SHA256,
        "jev_calibration_sha256": T043_JEV_CALIBRATION_SHA256,
        "self_calibration_profiles_all6": {
            t: merged_self_profiles[t] for t in ALL_SIX_TIERS if t in merged_self_profiles
        },
        "frozen_hashes": frozen_hashes,
        "completeness": completeness,
        "planned_arm_slots": planned_arm_slots,
        "observed_terminal_arm_slots": observed_terminal_arm_slots,
        "total_paired_slots": observed_terminal_arm_slots,
        "planned_five_arm_groups": planned_five_arm_groups,
        "per_slot_dual_telescopic_verified_groups": per_slot_dual_telescopic_verified,
        "t052_ledger_reconciliation": t052_ledger_reconciliation,
        "t051_readonly_ledger_reconciliation": t051_ledger_reconciliation,
        "t050_readonly_ledger_reconciliation": t050_ledger_reconciliation,
        "arms_by_tier_bfcl_600": arms_by_tier,
        "contrasts_by_slice": contrasts_by_slice,
        "interactions_2x2_by_slice": interactions_by_slice,
        "holm_6tier_by_slice": holm_6tier_by_slice,
        "miss_func_150_dissection": miss_func_by_tier,
        "t023_sc5_er_reference": {t: t023_ref["by_tier"][t] for t in ALL_SIX_TIERS},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-052 Full 6x5 (N0 + 2x2) Judge Ablation on BFCL 600")
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_T052_RUNS)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_T052_LEDGER)
    ap.add_argument("--uhold-path", type=Path, default=DEFAULT_T052_UHOLD)
    ap.add_argument("--output", type=Path, default=DEFAULT_SUMMARY_OUT)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    summary = analyze_t052(
        t052_runs_root=args.runs_root,
        t052_ledger_path=args.ledger_path,
        t052_uhold_path=args.uhold_path,
        allow_partial=args.allow_partial,
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    out_path = args.output
    if args.allow_partial and out_path.resolve() == DEFAULT_SUMMARY_OUT.resolve():
        out_path = DEFAULT_SUMMARY_OUT.with_name("t052_partial_dev_summary.json")

    if args.verify_only:
        if not out_path.is_file():
            raise RuntimeError(f"--verify-only failed: {out_path} does not exist")
        on_disk = out_path.read_text(encoding="utf-8")
        if rendered != on_disk:
            raise RuntimeError(f"--verify-only mismatch against {out_path}")
        print(f"[OK] Verified byte-identical summary at {out_path}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(rendered, encoding="utf-8")
    tmp.replace(out_path)
    print(f"[OK] Wrote summary to {out_path} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
