#!/usr/bin/env python3
"""T-041 Stage A: Deterministic quantization-aware 5-fold calibration on frozen T_dev `jev-1.14.0` predictions.

Strictly implements S1.5 approved_design_spec.md §1 & §3 (Fix E1 + E2 parity, $0.00 duplicate API spend):
- Verifies SHA-256 of all frozen upstream assets (`arena_dataset.jsonl` 0% T_gate overlap,
  `t040_tdev_jev_preds` 927/927 ok, `calibrate_m04_thresholds.py`, `t040_jev_calibrated_profile.json`).
- Keeps runtime power scaling `cal.scale_probs_temp(probs, temp)` 100% identical to frozen T-036
  (with its `eps=1e-12` numerical floor; at fitted `T_action=1.4203`, a 0.00 entry receives ~3.56e-9 mass
  and 33 zero entries on a 35-option menu total ~1.04e-7, avoiding per-option 0.005 mass dilution).
- Replaces continuous-logprob `eps=1e-12` NLL evaluation with 2-decimal half-quantum resolution floor
  `eta_nll = 0.005` (`-log(max(0.005, p_acc))`) inside 5-fold OOF temperature fitting (`fit_cv5_temperature_quantized`).
- Offline Exam I disagreement filtering (`is_offline_same_as_draft`) excludes the 63 rows where
  `draft_act == "DIRECT_MESSAGE"` and `top1 in {"COMPLETE", "ASK"}` (per approved_design_spec.md §1 E1;
  of those 63 rows, 48 are all-terminal online short-circuits and 15 have mixed tool elites retained online by E2).
- Invokes frozen `cal.calibrate_action_thresholds` and `cal.calibrate_l1_and_param_thresholds` with ZERO hyperparameter changes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_m04_thresholds as cal  # type: ignore  # noqa: E402
from t041_frozen_guard import (  # noqa: E402
    FROZEN_ASSET_SHA256,
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    QUANT_HALF_STEP_NLL_FLOOR,
    T035_ARENA_DATASET_PATH,
    T035_ARENA_MANIFEST_PATH,
    T035_CLEF_PREDS_PATH,
    T040_DIR,
    T040_TDEV_PREDS_PATH,
    sha256_file,
    verify_frozen_assets,
)

TERMINAL_ACTIONS: frozenset[str] = frozenset({"COMPLETE", "ASK"})


def nll_quantized(
    probs_list: Sequence[Mapping[str, float]],
    accept_list: Sequence[Sequence[str]],
    temp: float,
    *,
    eta_nll: float = QUANT_HALF_STEP_NLL_FLOOR,
) -> float:
    """Quantization-aware NLL with half-quantum floor `eta_nll=0.005` on support-preserving scaled probs."""
    floor = float(eta_nll)
    if floor <= 0.0:
        raise ValueError(f"eta_nll must be > 0, got {eta_nll!r}")
    total = 0.0
    for probs, acc in zip(probs_list, accept_list):
        sp = cal.scale_probs_temp(probs, temp)
        p_acc = sum(sp.get(a, 0.0) for a in acc)
        total -= math.log(max(floor, p_acc))
    return total / max(1, len(probs_list))


def fit_cv5_temperature_quantized(
    probs_list: Sequence[Mapping[str, float]],
    accept_list: Sequence[Sequence[str]],
    *,
    eta_nll: float = QUANT_HALF_STEP_NLL_FLOOR,
) -> tuple[float, list[dict[str, float]], dict[str, Any]]:
    """5-fold out-of-fold temperature scaling fit using identical T-036 grid and `eta_nll=0.005`."""
    n = len(probs_list)
    grid = [round(0.25 * (1.10**k), 4) for k in range(42)]  # Exact T-036 grid: 0.25 .. ~12.4
    oof_probs: list[dict[str, float] | None] = [None] * n
    fold_temps: list[float] = []
    for fold in range(5):
        tr_p = [probs_list[i] for i in range(n) if i % 5 != fold]
        tr_a = [accept_list[i] for i in range(n) if i % 5 != fold]
        best_t = min(grid, key=lambda t: nll_quantized(tr_p, tr_a, t, eta_nll=eta_nll))
        fold_temps.append(best_t)
        for i in range(n):
            if i % 5 == fold:
                oof_probs[i] = cal.scale_probs_temp(probs_list[i], best_t)
    mean_t = round(sum(fold_temps) / len(fold_temps), 4)
    oof_list = [p for p in oof_probs if p is not None]
    stats: dict[str, Any] = {
        "n": n,
        "eta_nll": eta_nll,
        "mean_temp": mean_t,
        "fold_temps": fold_temps,
        "raw_ece": round(cal._ece(probs_list, accept_list), 4),
        "oof_ece": round(cal._ece(oof_list, accept_list), 4),
        "raw_nll_q0005": round(nll_quantized(probs_list, accept_list, 1.0, eta_nll=eta_nll), 4),
        "oof_nll_q0005": round(nll_quantized(oof_list, accept_list, 1.0, eta_nll=eta_nll), 4),
        "raw_nll_eps1e12": round(cal._nll(probs_list, accept_list, 1.0), 4),
        "oof_nll_eps1e12": round(cal._nll(oof_list, accept_list, 1.0), 4),
    }
    return mean_t, oof_list, stats


def is_offline_same_as_draft(draft_action_label: str, judge_top1: str) -> bool:
    """Exact parity with online M04T041Controller agreement (tool exact match OR terminal direct_message)."""
    da = str(draft_action_label or "").strip()
    top1 = str(judge_top1 or "").strip()
    if da == "DIRECT_MESSAGE":
        return top1 in TERMINAL_ACTIONS
    return top1 == da


def calibrate_t041_from_predictions(
    *,
    items: list[dict[str, Any]],
    preds_by_id: Mapping[str, dict[str, Any]],
    dataset_sha256: str,
    preds_sha256: str,
    eta_nll: float = QUANT_HALF_STEP_NLL_FLOOR,
) -> dict[str, Any]:
    items_by_id = {it["item_id"]: it for it in items}

    # Exam I (Action routing)
    e1_items = sorted((it for it in items_by_id.values() if it["exam"] == "exam1"), key=lambda x: x["item_id"])
    e1_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e1_items]
    e1_acc = [it["acceptable_answers"] for it in e1_items]
    t_action, e1_oof, e1_cal_stats = fit_cv5_temperature_quantized(e1_probs, e1_acc, eta_nll=eta_nll)

    disagree_rows: list[dict[str, Any]] = []
    n_terminal_short_circuit = 0
    for it, oof_p in zip(e1_items, e1_oof):
        ranked = cal.sorted_distribution(oof_p)
        top1 = str(ranked[0][0]).strip()
        draft_act = str(it.get("draft_action_label") or "").strip()
        if draft_act == "DIRECT_MESSAGE" and top1 in TERMINAL_ACTIONS:
            n_terminal_short_circuit += 1
        if not is_offline_same_as_draft(draft_act, top1):
            acc_set = set(it["acceptable_answers"])
            disagree_rows.append(
                {
                    "item_id": it["item_id"],
                    "env": it["env"],
                    "oof_probs": oof_p,
                    "acceptable": acc_set,
                    "top1_ok": top1 in acc_set,
                    "draft_is_error": bool(it.get("draft_is_error")),
                }
            )
    action_thr, action_diag = cal.calibrate_action_thresholds(disagree_rows, m_max=FROZEN_M_MAX)
    action_diag["n_terminal_short_circuit_excluded"] = n_terminal_short_circuit

    # Exam II (L1 Diagnosis)
    e2_items = sorted((it for it in items_by_id.values() if it["exam"] == "exam2"), key=lambda x: x["item_id"])
    e2_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e2_items]
    e2_acc = [it["acceptable_answers"] for it in e2_items]
    t_l1, e2_oof, e2_cal_stats = fit_cv5_temperature_quantized(e2_probs, e2_acc, eta_nll=eta_nll)
    e2_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e2_items, e2_oof)]

    # Exam III (Parameter Slot Review: real + controlled)
    e3_items = sorted(
        (it for it in items_by_id.values() if it["exam"] in ("exam3_real", "exam3_controlled")),
        key=lambda x: x["item_id"],
    )
    e3_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e3_items]
    e3_acc = [it["acceptable_answers"] for it in e3_items]
    t_param, e3_oof, e3_cal_stats = fit_cv5_temperature_quantized(e3_probs, e3_acc, eta_nll=eta_nll)
    e3_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e3_items, e3_oof)]

    l1p_thr, l1p_diag = cal.calibrate_l1_and_param_thresholds(e2_rows, e3_rows)

    if float(action_thr["tau_abs_top1"]) < float(action_thr["tau_mass"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_top1 < tau_mass in {action_thr}")
    if float(action_thr["tau_abs_gap"]) < float(action_thr["tau_cliff"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_gap < tau_cliff in {action_thr}")

    return {
        "schema_version": "t041-m04-jev-dequant-calibration-v1",
        "source_dataset_sha256": dataset_sha256,
        "source_preds_sha256": preds_sha256,
        "source_t_gate_overlap_count": 0,
        "temperature_scaling_enabled": True,
        "nll_quantization_floor": eta_nll,
        "terminal_agreement_parity": True,
        "models": {
            FROZEN_JUDGE_SLUG: {
                "temperatures": {
                    "action": t_action,
                    "l1": t_l1,
                    "param": t_param,
                    "mt_judge": t_action,
                },
                "action_routing": action_thr,
                "l1_and_param_routing": l1p_thr,
                "calibration_stats": {
                    "exam1_action": e1_cal_stats,
                    "exam2_l1": e2_cal_stats,
                    "exam3_param": e3_cal_stats,
                },
                "diagnostics": {
                    "action": action_diag,
                    "l1_and_param": l1p_diag,
                },
            }
        },
    }


def _compute_sycophancy_diagnostics(
    items: list[dict[str, Any]],
    jev_preds: Mapping[str, dict[str, Any]],
    clef_preds: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify open Surgery-1 bottleneck (draft anchoring/sycophancy on T_dev) for honest reporting."""
    e1 = [it for it in items if it["exam"] == "exam1"]
    e2 = [it for it in items if it["exam"] == "exam2"]
    out: dict[str, Any] = {}
    for label, pmap in (("jev-1.14.0", jev_preds), ("cloudflare-clef-27b", clef_preds)):
        ok_n = ok_hit = err_n = err_hit = err_copy_a0 = 0
        for it in e1:
            pr = pmap.get(it["item_id"])
            if not pr:
                continue
            ch = str(pr["choice"]).strip()
            acc = set(it["acceptable_answers"])
            da = str(it.get("draft_action_label") or "").strip()
            if it.get("draft_is_error"):
                err_n += 1
                err_hit += int(ch in acc)
                copied = (ch in TERMINAL_ACTIONS) if da == "DIRECT_MESSAGE" else (ch == da)
                err_copy_a0 += int(copied)
            else:
                ok_n += 1
                ok_hit += int(ch in acc)
        l1_err_n = l1_err_hit = l1_false_pass = 0
        for it in e2:
            pr = pmap.get(it["item_id"])
            if not pr:
                continue
            ch = str(pr["choice"]).strip()
            gold = str(it["acceptable_answers"][0]).strip()
            if gold != "PASS":
                l1_err_n += 1
                l1_err_hit += int(ch == gold)
                l1_false_pass += int(ch == "PASS")
        out[label] = {
            "exam1_when_draft_ok": {"n": ok_n, "acc": round(ok_hit / max(1, ok_n), 4)},
            "exam1_when_draft_err": {
                "n": err_n,
                "acc": round(err_hit / max(1, err_n), 4),
                "copied_wrong_draft_rate": round(err_copy_a0 / max(1, err_n), 4),
                "copied_wrong_draft_count": err_copy_a0,
            },
            "exam2_when_true_err": {
                "n": l1_err_n,
                "exact_acc": round(l1_err_hit / max(1, l1_err_n), 4),
                "false_pass_rate": round(l1_false_pass / max(1, l1_err_n), 4),
                "false_pass_count": l1_false_pass,
            },
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="T-041 quantization-aware T_dev calibration for jev-1.14.0")
    ap.add_argument("--out-calibration", type=Path, default=EXP_DIR / "t041_jev_calibrated_profile.json")
    ap.add_argument(
        "--out-summary",
        type=Path,
        default=EXP_DIR / "artifacts" / "tdev_calibration" / "t041_vs_t040_vs_clef_tdev_summary.json",
    )
    args = ap.parse_args()

    verified = verify_frozen_assets(require_arena_dataset=True)
    manifest = json.loads(T035_ARENA_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("zero_tgate_overlap_verified") is not True:
        raise RuntimeError("ARENA_MANIFEST_NOT_ZERO_TGATE_VERIFIED")

    items: list[dict[str, Any]] = []
    with T035_ARENA_DATASET_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
    if len(items) != 927:
        raise RuntimeError(f"EXPECTED_927_ARENA_ITEMS: got {len(items)}")

    preds_by_id: dict[str, dict[str, Any]] = {}
    with T040_TDEV_PREDS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    preds_by_id[row["item_id"]] = row
    if len(preds_by_id) != 927:
        raise RuntimeError(f"EXPECTED_927_OK_JEV_PREDS: got {len(preds_by_id)}")

    cal_profile = calibrate_t041_from_predictions(
        items=items,
        preds_by_id=preds_by_id,
        dataset_sha256=verified["t035_arena_dataset"],
        preds_sha256=verified["t040_tdev_jev_preds"],
        eta_nll=QUANT_HALF_STEP_NLL_FLOOR,
    )

    args.out_calibration.parent.mkdir(parents=True, exist_ok=True)
    tmp_cal = args.out_calibration.with_suffix(".json.tmp")
    tmp_cal.write_text(json.dumps(cal_profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_cal, args.out_calibration)
    cal_sha = sha256_file(args.out_calibration)

    t040_cal = json.loads((T040_DIR / "t040_jev_calibrated_profile.json").read_text(encoding="utf-8"))
    clef_preds: dict[str, dict[str, Any]] = {}
    if T035_CLEF_PREDS_PATH.is_file():
        with T035_CLEF_PREDS_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        clef_preds[r["item_id"]] = r

    summary = {
        "schema_version": "t041-tdev-calibration-summary-v1",
        "model": FROZEN_JUDGE_SLUG,
        "incremental_api_cost_usd": "0.000000",
        "dataset_sha256": verified["t035_arena_dataset"],
        "source_preds_sha256": verified["t040_tdev_jev_preds"],
        "t041_calibration_sha256": cal_sha,
        "t040_calibration_sha256": verified["t040_jev_calibrated_profile"],
        "t040_naive_profile": t040_cal["models"][FROZEN_JUDGE_SLUG],
        "t041_dequant_profile": cal_profile["models"][FROZEN_JUDGE_SLUG],
        "open_sycophancy_diagnostics_tdev": _compute_sycophancy_diagnostics(items, preds_by_id, clef_preds),
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    p41 = cal_profile["models"][FROZEN_JUDGE_SLUG]
    p40 = t040_cal["models"][FROZEN_JUDGE_SLUG]
    print("=== T-041 Quantization-Aware Calibration Complete ($0.00 Incremental API) ===")
    print(f"t041_calibration_sha256: {cal_sha}")
    print(f"T-040 temps (eps=1e-12): {p40['temperatures']}")
    print(f"T-041 temps (eta=0.005): {p41['temperatures']}")
    print(f"T-040 action_routing:    {p40['action_routing']}")
    print(f"T-041 action_routing:    {p41['action_routing']}")
    print(f"T-040 l1_param_routing:  {p40['l1_and_param_routing']}")
    print(f"T-041 l1_param_routing:  {p41['l1_and_param_routing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
