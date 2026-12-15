#!/usr/bin/env python3
"""Unified 6-Scale x 5-Arm (`18,000` Clean-MT-NoSandbox BFCL Slots) Statistical, Mechanism, 10-Leaf & WAL Analyzer for T-064.

Strictly implements S1.5 `approved_design_spec.md` (`c2c36b00...`) `WB-09`:
- Combines `30` Clean-MT-NoSandbox cohorts x `600` = `18,000` paired arm-slots:
  1. `6 x 600 = 3,600` frozen read-only `N0` slots (`T-037` 4B + `T-047` other 5 scales)
  2. `1 x 600 = 600` frozen read-only `4B (Jev, Jev)-NoSandbox` slots (`T-057 C2: Jev-Clean-MT-NoSandbox`, `334/600`)
  3. `23 x 600 = 13,800` newly executed `T-064` `Clean-MT-NoSandbox` slots across all 6 scales
- Also loads all `24 x 600 = 14,400` frozen read-only With-Sandbox (`Clean-NoE3`) cohorts (`T-043 / T-047 / T-050 / T-051 / T-052`)
  for exact slot-paired `NoSandbox - WithSandbox` accuracy and 10-leaf difference comparisons.
- Verifies `sandbox_probes_total == 0` across all `14,400` non-`N0` Clean-MT-NoSandbox slots, `3,600/3,600`
  slot-by-slot Path A & Path B telescopic identities, exact `Delta_inter(s)` 2x2 interaction, `325`-task &
  `183`-scenario cluster sign-flip p-values (`PERM_SEED = 20261130`, `20,000` permutations; exact `2^m` for `m <= 16`)
  with `m=6` Holm-Bonferroni correction across `bfcl_600`, 4 categories, `bfcl_506`, `bfcl_372`, `bfcl_488_excl_t042`,
  `bfcl_311_zero_contact`, and `bfcl_le16k_567 / bfcl_gt16k_33`.
- Imports frozen `T-054 / T-055` `classify_slot_record` with zero modification, verifies `100.00%` official checker
  parity across all scored slots, and reconciles `T-064` `jev_ledger.jsonl` to 8 decimal places (`0` mismatches).
"""

from __future__ import annotations
import os

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
import multiprocessing
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
SSD_EXPERIMENTS = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"
REPORTS_DIR = WORKTREE_ROOT / "outputs" / "reports"

T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
T051_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"
T052_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t052-jev-except-mt-self-ablation"
T054_DIR = REPORTS_DIR / "2026-12-02-t054-clean-track-b-bfcl"
T055_DIR = REPORTS_DIR / "2026-12-03-t055-multiscale-clean-track-b"
for _p in (str(EXP_DIR), str(T052_DIR), str(T051_DIR), str(T050_DIR), str(T047_DIR), str(T043_DIR), str(T054_DIR), str(T055_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_t047_scaling import (  # type: ignore  # noqa: E402
    _cluster_sign_flip_p_unrounded,
    _strict_slot_outcome,
    cluster_clopper_pearson_95,
    holm_bonferroni,
    load_verified_miss_func_heldout_tools,
)
from analyze_t051_full6_ablation import (  # type: ignore  # noqa: E402
    BFCL_CATEGORIES,
    EXPECTED_BFCL_SCENARIO_CLUSTERS,
    EXPECTED_BFCL_TASK_CLUSTERS,
    PERM_SEED,
    _norm_round2,
    compute_paired_contrast,
    dissect_miss_func_150,
)
from analyze_t052_full6_2x2_ablation import compute_2x2_interaction  # type: ignore  # noqa: E402
import analyze_t054_clean_track_b as t054  # type: ignore  # noqa: E402
import analyze_t055_multiscale_clean_track_b as t055  # type: ignore  # noqa: E402
from t064_frozen_guard import (  # noqa: E402
    ALL_SIX_TIERS,
    APPROVED_SPEC_SHA256,
    ARM_JEV_JEV,
    ARM_JEV_SELF,
    ARM_SELF_JEV,
    ARM_SELF_SELF,
    ARM_SPECS,
    REPORT_DIR,
    T064_ARMS,
    assert_not_midterm_admin_path,
    build_ledger_slot_id,
    get_self_calibration_path_and_sha,
    is_synchronous_zero_charge_402_event,
    load_tgate_bfcl_manifest,
    load_verified_tdev_bfcl_66,
    validate_slot_record_identity,
    verify_frozen_assets,
)

DEFAULT_T064_RUNS = EXP_DIR / "artifacts" / "runs"
DEFAULT_T064_LEDGER = EXP_DIR / "artifacts" / "online_ledger" / "jev_ledger.jsonl"
DEFAULT_T064_UHOLD = EXP_DIR / "artifacts" / "online_ledger" / "jev_unknown_holds.jsonl"
DEFAULT_SUMMARY_OUT = REPORT_DIR / "t064_nosandbox_2x2_scaling_summary.json"

ALL_FIVE_NOSANDBOX_ARMS: tuple[str, ...] = (
    "N0",
    ARM_SELF_SELF,
    ARM_SELF_JEV,
    ARM_JEV_SELF,
    ARM_JEV_JEV,
)

FROZEN_N0_EXPECTED_PASS: dict[str, int] = {
    "qwen3.5-0.8b": 24,
    "qwen3.5-2b": 95,
    "qwen3.5-4b": 215,
    "qwen3.5-9b": 223,
    "qwen3.5-35b-a3b-awq": 310,
    "qwen3.5-27b-awq": 354,
}
FROZEN_T057_4B_JEV_NOSANDBOX_EXPECTED_PASS = 334

FROZEN_WITH_SANDBOX_EXPECTED_PASS: dict[tuple[str, str], int] = {
    ("qwen3.5-0.8b", ARM_SELF_SELF): 28,
    ("qwen3.5-0.8b", ARM_SELF_JEV): 34,
    ("qwen3.5-0.8b", ARM_JEV_SELF): 107,
    ("qwen3.5-0.8b", ARM_JEV_JEV): 187,
    ("qwen3.5-2b", ARM_SELF_SELF): 94,
    ("qwen3.5-2b", ARM_SELF_JEV): 99,
    ("qwen3.5-2b", ARM_JEV_SELF): 179,
    ("qwen3.5-2b", ARM_JEV_JEV): 268,
    ("qwen3.5-4b", ARM_SELF_SELF): 216,
    ("qwen3.5-4b", ARM_SELF_JEV): 258,
    ("qwen3.5-4b", ARM_JEV_SELF): 309,
    ("qwen3.5-4b", ARM_JEV_JEV): 334,
    ("qwen3.5-9b", ARM_SELF_SELF): 228,
    ("qwen3.5-9b", ARM_SELF_JEV): 231,
    ("qwen3.5-9b", ARM_JEV_SELF): 313,
    ("qwen3.5-9b", ARM_JEV_JEV): 342,
    ("qwen3.5-35b-a3b-awq", ARM_SELF_SELF): 342,
    ("qwen3.5-35b-a3b-awq", ARM_SELF_JEV): 338,
    ("qwen3.5-35b-a3b-awq", ARM_JEV_SELF): 362,
    ("qwen3.5-35b-a3b-awq", ARM_JEV_JEV): 371,
    ("qwen3.5-27b-awq", ARM_SELF_SELF): 358,
    ("qwen3.5-27b-awq", ARM_SELF_JEV): 374,
    ("qwen3.5-27b-awq", ARM_JEV_SELF): 371,
    ("qwen3.5-27b-awq", ARM_JEV_JEV): 384,
}

P_FIELDS: tuple[str, ...] = (
    "mcnemar_p_two_sided",
    "task_cluster_sign_flip_p",
    "equal_task_cluster_sign_flip_p",
    "scenario_cluster_sign_flip_p",
)
INTER_P_FIELDS: tuple[str, ...] = (
    "task_cluster_sign_flip_p",
    "equal_task_cluster_sign_flip_p",
    "scenario_cluster_sign_flip_p",
)
TERMINAL_STATUSES = frozenset({"ok", "model_contract_error", "unknown_hold"})

_REPLAY_ENV: Any = None


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"T064_ANALYZER_ERROR: {msg}")


def _collect_run_slot_files(runs_root: Path, rel_subpath: Path, expected_keys: set[str], label: str) -> list[Path]:
    found: dict[str, Path] = {}
    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir()):
            if not run_dir.is_dir() or run_dir.name.startswith(("wire_", "pilot_", "s25_")):
                continue
            bfcl_dir = run_dir / rel_subpath
            if not bfcl_dir.is_dir():
                continue
            for fp in sorted(bfcl_dir.glob("*.json")):
                if ".attempt_" in fp.name or ".err_" in fp.name:
                    continue
                k = f"bfcl::{fp.stem}"
                if k not in expected_keys:
                    continue
                if k in found:
                    _require(False, f"{label}: duplicate slot {k} across runs ({found[k]} vs {fp})")
                found[k] = fp
    _require(set(found.keys()) == expected_keys, f"{label}: found {len(found)}/{len(expected_keys)} slots")
    return [found[k] for k in sorted(found.keys())]


def discover_nosandbox_cohort_files(runs_root: Path, expected_keys: set[str]) -> dict[tuple[str, str], list[Path]]:
    out: dict[tuple[str, str], list[Path]] = {}
    for tier in ALL_SIX_TIERS:
        # 1. Frozen read-only N0
        if tier == "qwen3.5-4b":
            n0_dir = SSD_EXPERIMENTS / "exp-20261126-t037-m04-tgate-confirm/artifacts/runs/wave0_n0/slots/N0/bfcl"
            fps = [fp for fp in sorted(n0_dir.glob("*.json")) if f"bfcl::{fp.stem}" in expected_keys]
            _require(len(fps) == 600, f"T-037 4B N0 expected 600 files, got {len(fps)}")
            out[(tier, "N0")] = fps
        else:
            out[(tier, "N0")] = _collect_run_slot_files(
                SSD_EXPERIMENTS / "exp-20261129-t047-executor-scaling-jev/artifacts/runs",
                Path("slots") / tier / "N0" / "bfcl",
                expected_keys,
                f"T-047 {tier} N0",
            )
        # 2. Four Clean-MT-NoSandbox arms
        for arm in T064_ARMS:
            if tier == "qwen3.5-4b" and arm == ARM_JEV_JEV:
                out[(tier, arm)] = _collect_run_slot_files(
                    SSD_EXPERIMENTS / "exp-20261204-t057-m04v23-component-ablation/artifacts/runs",
                    Path("slots/qwen3.5-4b/Jev-Clean-MT-NoSandbox/bfcl"),
                    expected_keys,
                    "T-057 4B Jev-Clean-MT-NoSandbox",
                )
            else:
                out[(tier, arm)] = _collect_run_slot_files(
                    runs_root,
                    Path("slots") / tier / arm / "bfcl",
                    expected_keys,
                    f"T-064 {tier} {arm}",
                )
    return out


def discover_with_sandbox_cohort_files(expected_keys: set[str]) -> dict[tuple[str, str], list[Path]]:
    out: dict[tuple[str, str], list[Path]] = {}
    t050_runs = SSD_EXPERIMENTS / "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs"
    t051_runs = SSD_EXPERIMENTS / "exp-20261201-t051-large-tier-self-and-jevmt-ablation/artifacts/runs"
    t052_runs = SSD_EXPERIMENTS / "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs"
    t047_runs = SSD_EXPERIMENTS / "exp-20261129-t047-executor-scaling-jev/artifacts/runs"
    t043_dir = SSD_EXPERIMENTS / "exp-20261128-t043-thinking-anchor-and-progressive-m04/artifacts/runs/stage2_tgate_1468_main/slots/U-Prog-Clean-NoE3/bfcl"

    for tier in ALL_SIX_TIERS:
        self_runs = t050_runs if tier in ("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b") else t051_runs
        out[(tier, ARM_SELF_SELF)] = _collect_run_slot_files(
            self_runs, Path("slots") / tier / "ExecJudge-NoE3" / "bfcl", expected_keys, f"WithSandbox {tier} (S,S)"
        )
        out[(tier, ARM_SELF_JEV)] = _collect_run_slot_files(
            self_runs, Path("slots") / tier / "ExecJudge-JevMT-NoE3" / "bfcl", expected_keys, f"WithSandbox {tier} (S,J)"
        )
        out[(tier, ARM_JEV_SELF)] = _collect_run_slot_files(
            t052_runs, Path("slots") / tier / "JevExam1-SelfMT-NoE3" / "bfcl", expected_keys, f"WithSandbox {tier} (J,S)"
        )
        if tier == "qwen3.5-4b":
            fps = [fp for fp in sorted(t043_dir.glob("*.json")) if f"bfcl::{fp.stem}" in expected_keys]
            _require(len(fps) == 600, f"T-043 4B U-Prog-Clean-NoE3 expected 600 files, got {len(fps)}")
            out[(tier, ARM_JEV_JEV)] = fps
        else:
            out[(tier, ARM_JEV_JEV)] = _collect_run_slot_files(
                t047_runs, Path("slots") / tier / "U-Prog-Clean-NoE3" / "bfcl", expected_keys, f"WithSandbox {tier} (J,J)"
            )
    return out


def build_slices(entries: Mapping[str, Mapping[str, Any]], frozen_4b_jev_noe3_records: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    ordered_keys = sorted(entries.keys())
    slices: dict[str, list[str]] = {"bfcl_600": ordered_keys}
    for cat in BFCL_CATEGORIES:
        slices[cat] = [k for k in ordered_keys if entries[k]["category"] == cat]
        _require(len(slices[cat]) == 150, f"slice {cat} expected 150, got {len(slices[cat])}")
    for name in ("bfcl_506", "bfcl_372"):
        slices[name] = [k for k in ordered_keys if entries[k].get(f"in_{name}")]
    slices["bfcl_488_excl_t042"] = [
        k for k in ordered_keys if int(entries[k]["stem"]) not in t054.T042_EXCLUDED_BASE_NUMS
    ]
    clean_set = set(slices["bfcl_488_excl_t042"])
    slices["bfcl_311_zero_contact"] = [k for k in slices["bfcl_372"] if k in clean_set]

    short_ctx, long_ctx = [], []
    for k in ordered_keys:
        max_pt = max(
            (int((tr.get("draft_a0_usage") or {}).get("prompt_tokens") or 0) for tr in frozen_4b_jev_noe3_records[k].get("step_traces") or []),
            default=0,
        )
        (long_ctx if max_pt > 16384 else short_ctx).append(k)
    _require((len(short_ctx), len(long_ctx)) == (567, 33), f"Context split mismatch: {len(short_ctx)}/{len(long_ctx)}")
    slices["bfcl_le16k_567"] = short_ctx
    slices["bfcl_gt16k_33"] = long_ctx

    for nm, exp_n in (
        ("bfcl_600", 600),
        ("bfcl_506", 506),
        ("bfcl_372", 372),
        ("bfcl_488_excl_t042", 488),
        ("bfcl_311_zero_contact", 311),
        ("bfcl_le16k_567", 567),
        ("bfcl_gt16k_33", 33),
    ):
        _require(len(slices[nm]) == exp_n, f"Slice {nm} expected {exp_n}, got {len(slices[nm])}")
    return slices


def summarize_cohort(
    records: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    mf_keys: Sequence[str],
    heldout: Mapping[str, Any],
    *,
    is_n0: bool,
) -> dict[str, Any]:
    n_plan = len(planned_keys)
    n_ok = n_pass = n_mce = n_uhold = n_err = 0
    steps_sum = intv_sum = mt_entered = mt_judge_calls = mt_guided_won = mt_a0_kept = probes_sum = 0
    act_jev_http = mt_jev_http = 0
    cost_dec = Decimal("0")
    life_cost_dec = Decimal("0")
    wall_scored: list[float] = []
    by_cat = {c: {"planned": 0, "pass": 0} for c in BFCL_CATEGORIES}

    for k in planned_keys:
        rec = records[k]
        cat = k.split("::", 1)[1].split("__", 1)[0]
        by_cat[cat]["planned"] += 1
        st = str(rec.get("status") or "")
        if st == "ok" and bool(rec.get("scored")):
            n_ok += 1
            if bool(rec.get("task_success")):
                n_pass += 1
                by_cat[cat]["pass"] += 1
            wall_scored.append(float((rec.get("timing") or {}).get("wall_sec") or 0.0))
        elif st == "model_contract_error":
            n_mce += 1
        elif st == "unknown_hold":
            n_uhold += 1
        else:
            n_err += 1

        steps_sum += int(rec.get("steps") or 0)
        intv_sum += int(rec.get("interventions") or 0)
        probes_sum += int(rec.get("sandbox_probes_total") or 0)
        act_jev_http += int(rec.get("action_judge_jev_http_calls_total") or 0)
        mt_jev_http += int(rec.get("mt_judge_jev_http_calls_total") or 0)

        c_str = str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}")
        cost_dec += Decimal(c_str)
        acct = rec.get("jev_accounting")
        l_str = str(acct.get("lifetime_cost_usd_str")) if isinstance(acct, Mapping) and acct.get("lifetime_cost_usd_str") is not None else c_str
        life_cost_dec += Decimal(l_str)

        for tr in rec.get("step_traces") or []:
            rp = str(tr.get("route_path") or "")
            if rp.startswith("2-") and rp != "action_21_flat_pass_a0":
                mt_entered += 1
            mta = tr.get("mt_arbitrator")
            mt_jcs = [
                jc for jc in (tr.get("judge_calls") or [])
                if jc.get("level") == "mt_judge" and int(jc.get("batched_call_index") or 0) == 0
            ]
            if mt_jcs:
                mt_judge_calls += len(mt_jcs)
            elif isinstance(mta, Mapping):
                mt_judge_calls += 1
            if isinstance(mta, Mapping):
                if tr.get("intervened"):
                    mt_guided_won += 1
                else:
                    mt_a0_kept += 1

    mt_completed = mt_guided_won + mt_a0_kept
    ci_lo, ci_hi, n_cl, n_eff = cluster_clopper_pearson_95(records, planned_keys)
    mf_dissect = None if is_n0 else dissect_miss_func_150(records, mf_keys, heldout)
    return {
        "n_planned": n_plan,
        "n_scored_ok": n_ok,
        "n_pass": n_pass,
        "itt_pass_pct": _norm_round2(n_pass / max(1, n_plan) * 100.0),
        "cluster_ci95_pct": [_norm_round2(ci_lo * 100.0), _norm_round2(ci_hi * 100.0)],
        "n_task_clusters": n_cl,
        "n_eff": n_eff,
        "n_model_contract_error": n_mce,
        "n_unknown_hold": n_uhold,
        "n_error": n_err,
        "by_category": {
            c: {"planned": v["planned"], "pass": v["pass"], "itt_pass_pct": _norm_round2(v["pass"] / max(1, v["planned"]) * 100.0)}
            for c, v in by_cat.items()
        },
        "mean_scored_wall_sec": _norm_round2(sum(wall_scored) / len(wall_scored)) if wall_scored else 0.0,
        "steps_total": steps_sum,
        "interventions_total": intv_sum,
        "intervention_rate_pct": _norm_round2(intv_sum / max(1, steps_sum) * 100.0) if steps_sum else 0.0,
        "mt_entered_steps": mt_entered,
        "mt_judge_calls": mt_judge_calls,
        "mt_completed_decisions": mt_completed,
        "mt_a0_kept": mt_a0_kept,
        "mt_guided_won": mt_guided_won,
        "mt_guided_win_rate_pct": _norm_round2(mt_guided_won / mt_completed * 100.0) if mt_completed else None,
        "sandbox_probes_total": probes_sum,
        "action_judge_jev_http_calls": act_jev_http,
        "mt_judge_jev_http_calls": mt_jev_http,
        "external_api_cost_usd_str": f"{cost_dec:.8f}",
        "lifetime_external_api_cost_usd_str": f"{life_cost_dec:.8f}",
        "miss_func_dissection": mf_dissect,
    }


def reconcile_t064_jev_wal(
    ledger_path: Path,
    uhold_path: Path,
    slot_windows: Mapping[str, tuple[int, int, Decimal, Decimal]],
    *,
    tgate_bare_ids: set[str] | None = None,
    tdev_bare_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Exact 8-decimal reconciliation of every Jev-touching T-064 slot's attempt window AND lifetime sum."""
    if tgate_bare_ids is None:
        _, _tgate_entries = load_tgate_bfcl_manifest()
        tgate_bare_ids = {str(e["slot_id"]) for e in _tgate_entries}
    if tdev_bare_ids is None:
        tdev_bare_ids = set(load_verified_tdev_bfcl_66())

    terminal_events = {
        "ok",
        "unknown_hold",
        "judge_error",
        "refused_429_529",
        "refused_400_max_tokens",
        "long_context_400_retry",
        "not_sent_pre_connect",
        "refused_402_billing",
    }
    open_attempts: set[str] = set()
    by_attempt: dict[str, str] = {}
    by_request: dict[str, str] = {}
    billed_events_by_slot: dict[str, list[tuple[int, Decimal]]] = defaultdict(list)
    billed_lifetime: dict[str, Decimal] = defaultdict(Decimal)
    n_refused_402 = 0
    n_ok_events = 0

    _require(ledger_path.is_file(), f"Missing T-064 jev_ledger.jsonl at {ledger_path}")
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line_idx, raw in enumerate(fh):
            s = raw.strip()
            if not s:
                continue
            row = json.loads(s, parse_float=Decimal)
            ev = "refused_402_billing" if is_synchronous_zero_charge_402_event(row) else str(row.get("event") or "")
            if ev == "refused_402_billing":
                n_refused_402 += 1
            aid = str(row.get("attempt_id") or "")
            rid = str(row.get("request_id") or "")
            sid = str(row.get("slot_id") or "")
            if sid:
                if aid:
                    by_attempt[aid] = sid
                if rid:
                    by_request[rid] = sid
            eff_sid = sid or (by_attempt.get(aid) if aid else "") or (by_request.get(rid) if rid else "")
            if ev == "sent" and aid:
                open_attempts.add(aid)
            elif ev in terminal_events and aid:
                open_attempts.discard(aid)
            raw_cost = row.get("cost_usd")
            c_dec = Decimal(str(raw_cost if raw_cost is not None else "0"))
            _require(c_dec >= Decimal("0"), f"Negative WAL cost_usd at line {line_idx}: {c_dec}")
            if ev == "ok" or row.get("usage_available") is True or c_dec != Decimal("0"):
                if ev == "ok":
                    n_ok_events += 1
                _require(bool(eff_sid), f"Billed WAL event at line {line_idx} has no slot attribution")
                billed_events_by_slot[eff_sid].append((line_idx, c_dec))
                billed_lifetime[eff_sid] += c_dec

    if uhold_path.is_file():
        with uhold_path.open("r", encoding="utf-8") as fh_u:
            for raw_u in fh_u:
                su = raw_u.strip()
                if not su:
                    continue
                ru = json.loads(su)
                aid_u = str(ru.get("attempt_id") or "")
                if aid_u:
                    open_attempts.discard(aid_u)

    _require(len(open_attempts) == 0, f"unmatched_sent={len(open_attempts)}")

    window_mismatches = 0
    lifetime_mismatches = 0
    tgate_attempt_total = Decimal("0")
    tgate_lifetime_total = Decimal("0")
    pilot_wire_total = Decimal("0")
    by_tier_arm_usd: dict[str, Decimal] = defaultdict(Decimal)

    for lsid, (start_l, end_l, exp_win_cost, exp_life_cost) in slot_windows.items():
        evs = billed_events_by_slot.get(lsid, ())
        win_sum = sum((c for idx, c in evs if start_l <= idx < end_l), Decimal("0")).quantize(Decimal("0.00000001"))
        life_sum = billed_lifetime.get(lsid, Decimal("0")).quantize(Decimal("0.00000001"))
        if win_sum != exp_win_cost.quantize(Decimal("0.00000001")):
            window_mismatches += 1
        if life_sum != exp_life_cost.quantize(Decimal("0.00000001")):
            lifetime_mismatches += 1
        tgate_attempt_total += win_sum
        tgate_lifetime_total += life_sum
        parts = lsid.split("::")
        if len(parts) >= 2:
            by_tier_arm_usd[f"{parts[0]}::{parts[1]}"] += life_sum

    for lsid, life_raw in billed_lifetime.items():
        parts = lsid.split("::", 2)
        _require(len(parts) == 3, f"Invalid WAL ledger_slot_id format: {lsid!r}")
        _exec_s, arm_s, bare_sid = parts
        _require(
            arm_s != ARM_SELF_SELF and ARM_SPECS.get(arm_s, {}).get("uses_jev") is True,
            f"Forbidden WAL billing on zero-Jev or unknown arm: {lsid!r} (cost={life_raw})",
        )
        if lsid in slot_windows:
            continue
        _require(
            bare_sid not in tgate_bare_ids,
            f"Unreconciled T_gate WAL charge outside T-064 Jev slot windows: {lsid!r} (cost={life_raw})",
        )
        _require(
            bare_sid in tdev_bare_ids,
            f"Unclassified WAL charge neither in T_gate nor T_dev 66: {lsid!r} (cost={life_raw})",
        )
        pilot_wire_total += life_raw.quantize(Decimal("0.00000001"))

    full_ledger_total = sum((v.quantize(Decimal("0.00000001")) for v in billed_lifetime.values()), Decimal("0"))
    _require(
        tgate_lifetime_total + pilot_wire_total == full_ledger_total,
        f"WAL total split mismatch: {tgate_lifetime_total} + {pilot_wire_total} != {full_ledger_total}",
    )
    _require(window_mismatches == 0, f"slot_vs_ledger_window_mismatch_count={window_mismatches}")
    _require(lifetime_mismatches == 0, f"slot_vs_ledger_lifetime_mismatch_count={lifetime_mismatches}")

    return {
        "unmatched_sent": 0,
        "ok_events_total": n_ok_events,
        "refused_402_billing_events": n_refused_402,
        "tgate_jev_slots_reconciled": len(slot_windows),
        "slot_vs_ledger_mismatch_count": window_mismatches + lifetime_mismatches,
        "slot_vs_ledger_window_mismatch_count": window_mismatches,
        "slot_vs_ledger_lifetime_mismatch_count": lifetime_mismatches,
        "tgate_final_attempt_usd_str": f"{tgate_attempt_total:.8f}",
        "tgate_lifetime_usd_str": f"{tgate_lifetime_total:.8f}",
        "pilot_wire_tdev_usd_str": f"{pilot_wire_total:.8f}",
        "full_ledger_lifetime_usd_str": f"{full_ledger_total:.8f}",
        "by_tier_arm_lifetime_usd_str": {k: f"{v:.8f}" for k, v in sorted(by_tier_arm_usd.items())},
    }


def _init_replay_worker() -> None:
    global _REPLAY_ENV
    _REPLAY_ENV = t054._load_bfcl_environment(WORKTREE_ROOT)
    t055._install_per_scenario_clean_hooks(*t055._snapshot_long_context_module())


def _replay_one_slot(job: tuple[str, str, Path]) -> tuple[str, str, str, dict[str, Any], str | None]:
    cohort_key, sid, path = job
    raw = json.loads(path.read_bytes())
    rec = t054.classify_slot_record(raw, sid, _REPLAY_ENV, uid_prefix=f"t064_{cohort_key}_{sid}")
    cause = None if rec["scored"] else t055._classify_e0_runtime_cause(raw)
    return cohort_key, sid, rec["leaf"], rec, cause


def _short_leaf(name: str) -> str:
    return name if name == "E0_UNSCORED" else name.split("_", 1)[0]


def run_track_b_10leaf(
    nosandbox_files: Mapping[tuple[str, str], list[Path]],
    with_sandbox_files: Mapping[tuple[str, str], list[Path]],
    workers: int,
) -> dict[str, Any]:
    all_jobs: list[tuple[str, str, Path]] = []
    for (tier, arm), fps in sorted(nosandbox_files.items()):
        ckey = f"nosandbox::{tier}::{arm}"
        for fp in fps:
            all_jobs.append((ckey, fp.stem, fp))
    for (tier, arm), fps in sorted(with_sandbox_files.items()):
        ckey = f"withsandbox::{tier}::{arm}"
        for fp in fps:
            all_jobs.append((ckey, fp.stem, fp))

    records_by_cohort: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    e0_by_cohort: dict[str, Counter[str]] = defaultdict(Counter)
    with multiprocessing.Pool(max(1, int(workers)), initializer=_init_replay_worker) as pool:
        for ckey, sid, _leaf, rec, cause in pool.imap_unordered(_replay_one_slot, all_jobs, chunksize=24):
            records_by_cohort[ckey][sid] = rec
            if cause is not None:
                e0_by_cohort[ckey][cause] += 1

    leaves = [_short_leaf(k) for k in t054.CANONICAL_LEAVES]
    cohorts_out: dict[str, Any] = {}
    total_mismatches = 0
    total_scored = 0
    for ckey in sorted(records_by_cohort.keys()):
        rows = records_by_cohort[ckey]
        summ = t054._summarize_cohort(rows)
        mism = sum(1 for r in rows.values() if r["scored"] and r["official_valid"] != r["replay_valid"])
        _require(mism == 0, f"{ckey}: official_parity_mismatches={mism}")
        total_mismatches += mism
        total_scored += int(summ["scored_slots"])
        cohorts_out[ckey] = {
            "scored_slots": int(summ["scored_slots"]),
            "official_parity_mismatches": mism,
            "leaf_counts": {_short_leaf(k): int(v) for k, v in summ["leaf_counts"].items()},
            "e0_runtime_causes": dict(sorted(e0_by_cohort[ckey].items())),
        }

    # Compute exact NoSandbox - WithSandbox per-tier, per-arm leaf shifts + N2a inverted-U summary
    nosandbox_vs_withsandbox_leaf_deltas: dict[str, dict[str, dict[str, int]]] = {}
    for tier in ALL_SIX_TIERS:
        nosandbox_vs_withsandbox_leaf_deltas[tier] = {}
        for arm in T064_ARMS:
            c_ns = cohorts_out[f"nosandbox::{tier}::{arm}"]["leaf_counts"]
            c_ws = cohorts_out[f"withsandbox::{tier}::{arm}"]["leaf_counts"]
            nosandbox_vs_withsandbox_leaf_deltas[tier][arm] = {
                lf: int(c_ns[lf]) - int(c_ws[lf]) for lf in leaves
            }

    n2a_inverted_u: dict[str, dict[str, int]] = {}
    for arm in ALL_FIVE_NOSANDBOX_ARMS:
        n2a_inverted_u[arm] = {
            tier: int(cohorts_out[f"nosandbox::{tier}::{arm}"]["leaf_counts"]["N2a"]) for tier in ALL_SIX_TIERS
        }

    return {
        "leaves_order": leaves,
        "total_cohorts_replayed": len(cohorts_out),
        "total_scored_slots_replayed": total_scored,
        "official_checker_mismatch_count": total_mismatches,
        "cohorts": cohorts_out,
        "nosandbox_minus_withsandbox_leaf_deltas": nosandbox_vs_withsandbox_leaf_deltas,
        "n2a_inverted_u_nosandbox": n2a_inverted_u,
    }


def analyze(
    runs_root: Path,
    ledger_path: Path,
    uhold_path: Path,
    workers: int,
) -> dict[str, Any]:
    verify_frozen_assets()
    _, rows = load_tgate_bfcl_manifest()
    entries = {f"bfcl::{e['slot_id']}": e for e in rows}
    expected_keys = set(entries.keys())
    task_clusters = {k: str(e["task_cluster_id"]) for k, e in entries.items()}
    scen_clusters = {k: str(e["scenario_cluster_id"]) for k, e in entries.items()}
    _require(len(set(task_clusters.values())) == EXPECTED_BFCL_TASK_CLUSTERS, "Task cluster count != 325")
    _require(len(set(scen_clusters.values())) == EXPECTED_BFCL_SCENARIO_CLUSTERS, "Scenario cluster count != 183")

    nosandbox_files = discover_nosandbox_cohort_files(runs_root, expected_keys)
    with_sandbox_files = discover_with_sandbox_cohort_files(expected_keys)

    # Load frozen 4B Jev-NoE3 first strictly for canonical context slice definition (567 / 33)
    frozen_4b_noe3_recs = {f"bfcl::{fp.stem}": json.loads(fp.read_bytes()) for fp in with_sandbox_files[("qwen3.5-4b", ARM_JEV_JEV)]}
    slices = build_slices(entries, frozen_4b_noe3_recs)
    del frozen_4b_noe3_recs

    heldout = load_verified_miss_func_heldout_tools()

    # Load & validate all 30 Clean-MT-NoSandbox cohorts (18,000 slots)
    ns_summaries: dict[str, dict[str, Any]] = {t: {} for t in ALL_SIX_TIERS}
    ns_outcomes: dict[str, dict[str, dict[str, dict[str, Any]]]] = {t: {} for t in ALL_SIX_TIERS}
    slot_windows: dict[str, tuple[int, int, Decimal, Decimal]] = {}
    total_ns_sandbox_probes = 0

    for tier in ALL_SIX_TIERS:
        _, self_sha = get_self_calibration_path_and_sha(tier)
        for arm in ALL_FIVE_NOSANDBOX_ARMS:
            fps = nosandbox_files[(tier, arm)]
            recs: dict[str, dict[str, Any]] = {}
            is_new_t064 = (arm != "N0") and not (tier == "qwen3.5-4b" and arm == ARM_JEV_JEV)
            for fp in fps:
                rec = json.loads(fp.read_bytes())
                sid = fp.stem
                _require(str(rec.get("slot_id") or "") == sid, f"{tier}/{arm}: slot_id mismatch at {fp}")
                if is_new_t064:
                    id_ok, id_err = validate_slot_record_identity(
                        rec,
                        expected_slot_id=sid,
                        expected_arm=arm,
                        expected_executor_slug=tier,
                        expected_self_cal_sha256=self_sha,
                    )
                    _require(id_ok, f"{tier}/{arm}/{sid} validation failed: {id_err}")
                    _require(str(rec.get("status") or "") in TERMINAL_STATUSES, f"{tier}/{arm}/{sid} non-terminal status={rec.get('status')!r}")
                    if ARM_SPECS[arm]["uses_jev"]:
                        lsid = build_ledger_slot_id(tier, arm, sid)
                        acct = rec["jev_accounting"]
                        slot_windows[lsid] = (
                            int(acct["attempt_start_ledger_line"]),
                            int(acct["attempt_end_ledger_line"]),
                            Decimal(str(rec["external_api_cost_usd_str"])),
                            Decimal(str(acct["lifetime_cost_usd_str"])),
                        )
                elif arm != "N0":
                    _require(int(rec.get("sandbox_probes_total") or 0) == 0, f"T-057 4B C2 had non-zero probes at {fp}")
                    _require(str(rec.get("status") or "") in TERMINAL_STATUSES, f"T-057 4B C2 non-terminal status at {fp}")
                recs[f"bfcl::{sid}"] = rec

            if arm == "N0":
                n_pass = sum(1 for r in recs.values() if r.get("task_success") is True)
                _require(n_pass == FROZEN_N0_EXPECTED_PASS[tier], f"Frozen N0 {tier}: {n_pass} != {FROZEN_N0_EXPECTED_PASS[tier]}")
            elif tier == "qwen3.5-4b" and arm == ARM_JEV_JEV:
                n_pass = sum(1 for r in recs.values() if r.get("task_success") is True)
                _require(n_pass == FROZEN_T057_4B_JEV_NOSANDBOX_EXPECTED_PASS, f"Frozen T-057 4B C2: {n_pass} != 334")

            summ = summarize_cohort(recs, slices["bfcl_600"], slices["multi_turn_miss_func"], heldout, is_n0=(arm == "N0"))
            if arm != "N0":
                total_ns_sandbox_probes += int(summ["sandbox_probes_total"])
                _require(int(summ["sandbox_probes_total"]) == 0, f"{tier}/{arm} sandbox_probes_total != 0")
            ns_summaries[tier][arm] = summ
            ns_outcomes[tier][arm] = {
                k: {"status": r.get("status"), "scored": r.get("scored"), "task_success": r.get("task_success")}
                for k, r in recs.items()
            }
            del recs

    # Load outcomes for 24 frozen With-Sandbox (Clean-NoE3) cohorts for paired NoSandbox vs WithSandbox contrasts
    ws_outcomes: dict[str, dict[str, dict[str, dict[str, Any]]]] = {t: {} for t in ALL_SIX_TIERS}
    for tier in ALL_SIX_TIERS:
        for arm in T064_ARMS:
            fps = with_sandbox_files[(tier, arm)]
            out_m: dict[str, dict[str, Any]] = {}
            for fp in fps:
                r = json.loads(fp.read_bytes())
                _require(str(r.get("slot_id") or "") == fp.stem, f"Frozen WithSandbox {tier}/{arm} slot_id mismatch at {fp}")
                out_m[f"bfcl::{fp.stem}"] = {"status": r.get("status"), "scored": r.get("scored"), "task_success": r.get("task_success")}
            n_pass = sum(1 for r in out_m.values() if r.get("task_success") is True)
            _require(
                n_pass == FROZEN_WITH_SANDBOX_EXPECTED_PASS[(tier, arm)],
                f"Frozen WithSandbox {tier}/{arm}: {n_pass} != {FROZEN_WITH_SANDBOX_EXPECTED_PASS[(tier, arm)]}",
            )
            ws_outcomes[tier][arm] = out_m

    # Verify exact Path A & Path B telescopic identities across all 6 x 600 = 3,600 5-arm groups
    verified_telescopic_groups = 0
    for tier in ALL_SIX_TIERS:
        for k in slices["bfcl_600"]:
            y_n0 = int(_strict_slot_outcome(ns_outcomes[tier]["N0"][k])[0])
            y_ss = int(_strict_slot_outcome(ns_outcomes[tier][ARM_SELF_SELF][k])[0])
            y_sj = int(_strict_slot_outcome(ns_outcomes[tier][ARM_SELF_JEV][k])[0])
            y_js = int(_strict_slot_outcome(ns_outcomes[tier][ARM_JEV_SELF][k])[0])
            y_jj = int(_strict_slot_outcome(ns_outcomes[tier][ARM_JEV_JEV][k])[0])
            c_tot = y_jj - y_n0
            path_a = (y_ss - y_n0) + (y_sj - y_ss) + (y_jj - y_sj)
            path_b = (y_ss - y_n0) + (y_js - y_ss) + (y_jj - y_js)
            _require(c_tot == path_a == path_b, f"Telescopic mismatch on {tier}/{k}")
            verified_telescopic_groups += 1
    _require(verified_telescopic_groups == 3600, f"Expected 3600 telescopic groups, got {verified_telescopic_groups}")

    # Paired contrasts & 2x2 interaction across all slices and all 6 scales (+ m=6 Holm-Bonferroni)
    contrast_defs: dict[str, tuple[str, str]] = {
        "total_jj_vs_n0": (ARM_JEV_JEV, "N0"),
        "proto_ss_vs_n0": (ARM_SELF_SELF, "N0"),
        "pathA_mt_jev_given_self_e1": (ARM_SELF_JEV, ARM_SELF_SELF),
        "pathA_e1_jev_given_jev_mt": (ARM_JEV_JEV, ARM_SELF_JEV),
        "pathB_e1_jev_given_self_mt": (ARM_JEV_SELF, ARM_SELF_SELF),
        "pathB_mt_jev_given_jev_e1": (ARM_JEV_JEV, ARM_JEV_SELF),
        "js_vs_n0": (ARM_JEV_SELF, "N0"),
        "sj_vs_n0": (ARM_SELF_JEV, "N0"),
        "diag_js_vs_sj": (ARM_JEV_SELF, ARM_SELF_JEV),
    }

    contrasts_by_name: dict[str, dict[str, dict[str, Any]]] = {cn: {} for cn in contrast_defs}
    for cn, (arm_a, arm_b) in contrast_defs.items():
        for sl_name, sl_keys in slices.items():
            per_tier = {
                tier: compute_paired_contrast(
                    ns_outcomes[tier][arm_a],
                    ns_outcomes[tier][arm_b],
                    sl_keys,
                    task_cluster_by_key=task_clusters,
                    scen_cluster_by_key=scen_clusters,
                    seed=PERM_SEED,
                )
                for tier in ALL_SIX_TIERS
            }
            holm_m6 = {
                pf: holm_bonferroni({tier: per_tier[tier][pf] for tier in ALL_SIX_TIERS})
                for pf in P_FIELDS
            }
            contrasts_by_name[cn][sl_name] = {"by_tier": per_tier, "holm_m6": holm_m6}

    interactions_by_slice: dict[str, dict[str, Any]] = {}
    for sl_name, sl_keys in slices.items():
        per_tier_int = {
            tier: compute_2x2_interaction(
                slots_self_self=ns_outcomes[tier][ARM_SELF_SELF],
                slots_self_jev=ns_outcomes[tier][ARM_SELF_JEV],
                slots_jev_self=ns_outcomes[tier][ARM_JEV_SELF],
                slots_jev_jev=ns_outcomes[tier][ARM_JEV_JEV],
                planned_keys=sl_keys,
                task_cluster_by_key=task_clusters,
                scen_cluster_by_key=scen_clusters,
                seed=PERM_SEED,
            )
            for tier in ALL_SIX_TIERS
        }
        holm_m6_int = {
            pf: holm_bonferroni({tier: per_tier_int[tier][pf] for tier in ALL_SIX_TIERS})
            for pf in INTER_P_FIELDS
        }
        interactions_by_slice[sl_name] = {"by_tier": per_tier_int, "holm_m6": holm_m6_int}

    # Exact paired NoSandbox vs With-Sandbox (T-052 NoE3) contrasts per arm across all 6 scales
    ns_vs_ws_by_arm: dict[str, dict[str, Any]] = {}
    for arm in T064_ARMS:
        ns_vs_ws_by_arm[arm] = {}
        for sl_name, sl_keys in slices.items():
            per_tier_cmp = {
                tier: compute_paired_contrast(
                    ns_outcomes[tier][arm],
                    ws_outcomes[tier][arm],
                    sl_keys,
                    task_cluster_by_key=task_clusters,
                    scen_cluster_by_key=scen_clusters,
                    seed=PERM_SEED,
                )
                for tier in ALL_SIX_TIERS
            }
            holm_m6_cmp = {
                pf: holm_bonferroni({tier: per_tier_cmp[tier][pf] for tier in ALL_SIX_TIERS})
                for pf in P_FIELDS
            }
            ns_vs_ws_by_arm[arm][sl_name] = {"by_tier": per_tier_cmp, "holm_m6": holm_m6_cmp}

    wal_summary = reconcile_t064_jev_wal(
        ledger_path,
        uhold_path,
        slot_windows,
        tgate_bare_ids={str(e["slot_id"]) for e in entries.values()},
        tdev_bare_ids=set(load_verified_tdev_bfcl_66()),
    )
    track_b_summary = run_track_b_10leaf(nosandbox_files, with_sandbox_files, workers)

    return {
        "schema_version": "t064-nosandbox-2x2-scaling-summary-v1",
        "task_id": "T-064",
        "approved_design_spec_sha256": APPROVED_SPEC_SHA256,
        "perm_seed": PERM_SEED,
        "planned_arm_slots": 18000,
        "observed_terminal_arm_slots": sum(len(ns_outcomes[t][a]) for t in ALL_SIX_TIERS for a in ALL_FIVE_NOSANDBOX_ARMS),
        "reused_frozen_slots": 4200,
        "newly_executed_slots": 13800,
        "per_slot_dual_telescopic_verified_groups": verified_telescopic_groups,
        "nosandbox_sandbox_probes_total": total_ns_sandbox_probes,
        "slices": {
            k: {
                "n_slots": len(v),
                "n_task_clusters": len({task_clusters[i] for i in v}),
                "n_scenario_clusters": len({scen_clusters[i] for i in v}),
            }
            for k, v in slices.items()
        },
        "cohorts_nosandbox": ns_summaries,
        "contrasts_nosandbox": contrasts_by_name,
        "interactions_2x2_nosandbox": interactions_by_slice,
        "nosandbox_vs_withsandbox": ns_vs_ws_by_arm,
        "jev_wal_reconciliation": wal_summary,
        "track_b_10leaf": track_b_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze T-064 18,000-slot Clean-MT-NoSandbox 2x2 scaling matrix")
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_T064_RUNS)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_T064_LEDGER)
    ap.add_argument("--uhold-path", type=Path, default=DEFAULT_T064_UHOLD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_SUMMARY_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    for p in (args.runs_root, args.ledger_path, args.uhold_path, args.out_json):
        assert_not_midterm_admin_path(p)
    summary = analyze(args.runs_root, args.ledger_path, args.uhold_path, args.workers)
    rendered = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.verify_only:
        _require(args.out_json.is_file(), f"--verify-only: missing existing {args.out_json}")
        existing = args.out_json.read_text(encoding="utf-8")
        _require(existing == rendered, f"--verify-only: byte mismatch vs {args.out_json}")
        print(f"[T064-ANALYZER VERIFY-ONLY PASS] 100% byte-identical ({len(rendered)} bytes)", flush=True)
        return 0
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(rendered, encoding="utf-8")
    print(f"[T064-ANALYZER PASS] Wrote {args.out_json} ({len(rendered)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
