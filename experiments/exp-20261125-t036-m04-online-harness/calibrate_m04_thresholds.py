"""Zero-T_gate offline calibration of M04 temperature scaling (P1=Y) and 3-state cliff thresholds.

Reads ONLY Stage 1 (T-035) frozen T_dev dataset and predictions:
- Verifies dataset SHA-256 and 0% T_gate overlap from arena_dataset_manifest.json.
- Fits 5-fold OOF single-scalar temperature T per model and menu level
  (T_action from Exam I, T_l1 from Exam II, T_param from Exam III real+controlled).
- Calibrates per-model M04 §3 mutually exclusive 3-state thresholds
  (tau_abs_top1, tau_abs_gap, tau_mass, tau_cliff) satisfying:
      tau_abs_top1 >= tau_mass   and   tau_abs_gap >= tau_cliff
  plus L1 cliff threshold (tau_l1_cliff) and L2A param slot thresholds
  (tau_param_cliff, tau_abs_top1_l1, tau_abs_gap_l1, tau_abs_top1_param, tau_abs_gap_param).
- Outputs deterministic frozen JSON `calibrated_routing_profiles.json` for Stage 2 online runs.
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


SELECTED_MODELS = (
    "cloudflare-clef-27b",
    "pplx-decider-flash-v1.3",
    "torchcast-decision-31b",
)


def scale_probs_temp(probs: Mapping[str, float], temp: float) -> dict[str, float]:
    """Single-scalar temperature scaling p_i^(T) = p_i^(1/T) / Z with eps=1e-12 floor."""
    if not probs:
        return {}
    t = max(1e-4, float(temp))
    eps = 1e-12
    logp = {str(k): math.log(max(eps, float(v))) / t for k, v in probs.items()}
    m = max(logp.values())
    exps = {k: math.exp(v - m) for k, v in logp.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


def sorted_distribution(probs: Mapping[str, float]) -> list[tuple[str, float]]:
    """Deterministic descending sort; exact probability ties keep original key order."""
    items = list(probs.items())
    indexed = [(k, float(v), idx) for idx, (k, v) in enumerate(items)]
    indexed.sort(key=lambda x: (-x[1], x[2]))
    return [(k, v) for k, v, _ in indexed]


def compute_m_star(sorted_probs: Sequence[tuple[str, float]], tau_cliff: float, m_max: int) -> int:
    """M04 §3: last valid cliff position i in [1..min(m_max, K-1)] with Δ_i >= tau_cliff and p_(i) > 1/K."""
    k = len(sorted_probs)
    if k <= 1:
        return 0
    inv_k = 1.0 / k
    limit = min(int(m_max), k - 1)
    m_star = 0
    for idx in range(1, limit + 1):
        p_i = sorted_probs[idx - 1][1]
        p_next = sorted_probs[idx][1]
        if (p_i - p_next) >= tau_cliff and p_i > inv_k:
            m_star = idx
    return m_star


def route_action_state(
    probs: Mapping[str, float],
    *,
    tau_abs_top1: float,
    tau_abs_gap: float,
    tau_mass: float,
    tau_cliff: float,
    m_max: int = 3,
) -> dict[str, Any]:
    """Strictly mutually exclusive & exhaustive M04 §3 3-state routing."""
    ranked = sorted_distribution(probs)
    k = len(ranked)
    p1 = ranked[0][1] if k >= 1 else 0.0
    p2 = ranked[1][1] if k >= 2 else 0.0
    delta1 = p1 - p2
    m3 = sum(v for _, v in ranked[: min(3, k)])
    m_star = compute_m_star(ranked, tau_cliff=tau_cliff, m_max=m_max)
    if p1 >= tau_abs_top1 and delta1 >= tau_abs_gap:
        regime = "2-3_force"
    elif m3 < tau_mass or m_star == 0:
        regime = "2-1_pass"
    elif m_star == 1:
        regime = "2-2_mt_m1_hard_soft"
    else:
        regime = "2-2_mt_multi_elite"
    return {
        "regime": regime,
        "k": k,
        "p1": round(p1, 6),
        "p2": round(p2, 6),
        "delta1": round(delta1, 6),
        "m3": round(m3, 6),
        "m_star": m_star,
        "elites": [c for c, _ in ranked[: max(1, m_star)]],
        "top1": ranked[0][0] if ranked else None,
    }


def _nll(probs_list: Sequence[Mapping[str, float]], accept_list: Sequence[Sequence[str]], temp: float) -> float:
    eps = 1e-12
    total = 0.0
    for probs, acc in zip(probs_list, accept_list):
        sp = scale_probs_temp(probs, temp)
        p_acc = sum(sp.get(a, 0.0) for a in acc)
        total -= math.log(max(eps, p_acc))
    return total / max(1, len(probs_list))


def _ece(probs_list: Sequence[Mapping[str, float]], accept_list: Sequence[Sequence[str]], n_bins: int = 10) -> float:
    n = len(probs_list)
    if n == 0:
        return float("nan")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for probs, acc in zip(probs_list, accept_list):
        ranked = sorted_distribution(probs)
        top_k, top_p = ranked[0]
        corr = 1 if top_k in set(acc) else 0
        b = min(n_bins - 1, max(0, int(top_p * n_bins)))
        bins[b].append((top_p, corr))
    return sum((len(bk) / n) * abs(sum(x[0] for x in bk) / len(bk) - sum(x[1] for x in bk) / len(bk)) for bk in bins if bk)


def fit_cv5_temperature(
    probs_list: Sequence[Mapping[str, float]],
    accept_list: Sequence[Sequence[str]],
) -> tuple[float, list[dict[str, float]], dict[str, float]]:
    """5-fold out-of-fold temperature scaling fit (zero leakage on T_dev)."""
    n = len(probs_list)
    grid = [round(0.25 * (1.10**k), 4) for k in range(42)]  # 0.25 .. ~12.4
    oof_probs: list[dict[str, float] | None] = [None] * n
    fold_temps: list[float] = []
    for fold in range(5):
        tr_p = [probs_list[i] for i in range(n) if i % 5 != fold]
        tr_a = [accept_list[i] for i in range(n) if i % 5 != fold]
        best_t = min(grid, key=lambda t: _nll(tr_p, tr_a, t))
        fold_temps.append(best_t)
        for i in range(n):
            if i % 5 == fold:
                oof_probs[i] = scale_probs_temp(probs_list[i], best_t)
    mean_t = round(sum(fold_temps) / len(fold_temps), 4)
    oof_list = [p for p in oof_probs if p is not None]
    stats = {
        "n": n,
        "mean_temp": mean_t,
        "fold_temps": fold_temps,
        "raw_ece": round(_ece(probs_list, accept_list), 4),
        "oof_ece": round(_ece(oof_list, accept_list), 4),
        "raw_nll": round(_nll(probs_list, accept_list, 1.0), 4),
        "oof_nll": round(_nll(oof_list, accept_list, 1.0), 4),
    }
    return mean_t, oof_list, stats


def calibrate_action_thresholds(
    disagree_rows: Sequence[dict[str, Any]],
    m_max: int = 3,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calibrate (tau_abs_top1, tau_abs_gap, tau_mass, tau_cliff) on OOF calibrated Exam I disagreements.

    Principles:
    1. 2-3 (direct force without microtree) must achieve high Top-1 precision (>=0.80, target >=0.85)
       with minimum floors tau_abs_top1 >= 0.70, tau_abs_gap >= 0.40 so uncertain choices enter 2-2 microtree.
    2. 2-1 (pass a_0) vs 2-2 (microtree) maximizes net utility on non-2-3 disagreements:
       - Reward placing steps into 2-2 when an acceptable action is inside the elite set {c_1..c_{m*}}
         AND 4B's draft was actually an error (+1.0),
       - Penalize placing steps into 2-2 when 4B was already OK (-2.0) or none of the elites are acceptable (-0.75),
       - Enforce hard spec inequalities tau_abs_top1 >= tau_mass and tau_abs_gap >= tau_cliff.
    """
    # Step A: Choose (tau_abs_top1, tau_abs_gap) for 2-3 direct directive
    best_23 = None
    for t1 in (0.70, 0.75, 0.80, 0.85, 0.90):
        for tg in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            hits = 0
            wrong = 0
            harm_ok = 0
            for r in disagree_rows:
                ranked = sorted_distribution(r["oof_probs"])
                p1 = ranked[0][1]
                d1 = p1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
                if p1 >= t1 and d1 >= tg:
                    if r["top1_ok"]:
                        hits += 1
                    else:
                        wrong += 1
                        if not r["draft_is_error"]:
                            harm_ok += 1
            n23 = hits + wrong
            prec = hits / n23 if n23 > 0 else 0.0
            # Utility favors high precision (>=0.82) and zero/low harm on already-correct 4B steps
            qualifies = 1 if (n23 >= 5 and prec >= 0.82) else 0
            util = hits * 1.0 - wrong * 3.0 - harm_ok * 2.0
            cand = (qualifies, util, prec, hits, -t1, -tg, t1, tg)
            if best_23 is None or cand > best_23:
                best_23 = cand
    assert best_23 is not None
    if best_23[0] == 0:
        # Conservative fallback if no pair hits >=82% precision with n>=5: keep high bar so uncertain cases use microtree
        tau_abs_top1, tau_abs_gap = 0.85, 0.60
    else:
        tau_abs_top1, tau_abs_gap = best_23[6], best_23[7]

    # Step B: Choose (tau_mass, tau_cliff) satisfying tau_mass <= tau_abs_top1, tau_cliff <= tau_abs_gap
    best_22 = None
    for tm in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        if tm > tau_abs_top1:
            continue
        for tc in (0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25):
            if tc > tau_abs_gap:
                continue
            util = 0.0
            n_22 = 0
            n_22_elite_hit = 0
            n_21 = 0
            for r in disagree_rows:
                rt = route_action_state(
                    r["oof_probs"],
                    tau_abs_top1=tau_abs_top1,
                    tau_abs_gap=tau_abs_gap,
                    tau_mass=tm,
                    tau_cliff=tc,
                    m_max=m_max,
                )
                if rt["regime"] == "2-3_force":
                    continue
                if rt["regime"] == "2-1_pass":
                    n_21 += 1
                    continue
                n_22 += 1
                elites = set(rt["elites"])
                elite_hit = bool(elites & r["acceptable"])
                if elite_hit:
                    n_22_elite_hit += 1
                if not r["draft_is_error"]:
                    util -= 2.0
                elif elite_hit:
                    util += 1.0
                else:
                    util -= 0.75
            # Slight tie-breaker preferring clean middle cliffs (0.12-0.18) and non-degenerate 2-1/2-2 split
            tie_pref = -abs(tc - 0.15) - 0.5 * abs(tm - 0.55)
            cand = (round(util, 4), tie_pref, tm, tc, n_22, n_22_elite_hit, n_21)
            if best_22 is None or cand > best_22:
                best_22 = cand
    assert best_22 is not None
    tau_mass, tau_cliff = best_22[2], best_22[3]

    # Diagnostic breakdown under calibrated thresholds + M_max sweep {2, 3, 4}
    def _summarize(mm: int) -> dict[str, Any]:
        buckets: dict[str, dict[str, int]] = {
            "2-3_force": {"n": 0, "top1_hit": 0, "elite_hit": 0, "draft_err": 0},
            "2-2_mt_m1_hard_soft": {"n": 0, "top1_hit": 0, "elite_hit": 0, "draft_err": 0},
            "2-2_mt_multi_elite": {"n": 0, "top1_hit": 0, "elite_hit": 0, "draft_err": 0},
            "2-1_pass": {"n": 0, "top1_hit": 0, "elite_hit": 0, "draft_err": 0},
        }
        for r in disagree_rows:
            rt = route_action_state(
                r["oof_probs"],
                tau_abs_top1=tau_abs_top1,
                tau_abs_gap=tau_abs_gap,
                tau_mass=tau_mass,
                tau_cliff=tau_cliff,
                m_max=mm,
            )
            b = buckets[rt["regime"]]
            b["n"] += 1
            b["top1_hit"] += int(r["top1_ok"])
            b["elite_hit"] += int(bool(set(rt["elites"]) & r["acceptable"]))
            b["draft_err"] += int(r["draft_is_error"])
        out: dict[str, Any] = {}
        for k_b, v_b in buckets.items():
            n_b = v_b["n"]
            out[k_b] = {
                "n": n_b,
                "top1_acc": round(v_b["top1_hit"] / n_b, 4) if n_b else None,
                "elite_recall": round(v_b["elite_hit"] / n_b, 4) if n_b else None,
                "true_4b_err_rate": round(v_b["draft_err"] / n_b, 4) if n_b else None,
            }
        return out

    thresholds = {
        "tau_abs_top1": tau_abs_top1,
        "tau_abs_gap": tau_abs_gap,
        "tau_mass": tau_mass,
        "tau_cliff": tau_cliff,
        "m_max_default": m_max,
    }
    diag = {
        "n_disagree": len(disagree_rows),
        "m_max_sweep": {str(mm): _summarize(mm) for mm in (2, 3, 4)},
    }
    return thresholds, diag


def calibrate_l1_and_param_thresholds(
    e2_rows: Sequence[dict[str, Any]],
    e3_rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fit ALL L1 and L2A param cliff & 2-3 directive thresholds strictly on OOF T_dev predictions (zero fixed constants)."""
    # 1) L1 effective cliff threshold: maximize error-interception utility on OOF Exam II
    best_l1 = None
    for tc in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
        tp = fp = 0
        for r in e2_rows:
            ranked = sorted_distribution(r["oof_probs"])
            k = len(ranked)
            top_lbl, p1 = ranked[0]
            d1 = p1 - (ranked[1][1] if k > 1 else 0.0)
            if top_lbl != "PASS" and d1 >= tc and p1 > 1.0 / k:
                if r["gold"] != "PASS":
                    tp += 1
                else:
                    fp += 1
        util = tp * 1.0 - fp * 2.5
        cand = (util, -abs(tc - 0.10), tc, tp, fp)
        if best_l1 is None or cand > best_l1:
            best_l1 = cand
    assert best_l1 is not None
    tau_l1_cliff = best_l1[2]

    # 2) L1 2-3 directive thresholds (tau_abs_top1_l1, tau_abs_gap_l1): fitted on OOF Exam II non-PASS predictions
    best_l1_23 = None
    for t1 in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for tg in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            if tg < tau_l1_cliff:
                continue
            tp_exact = fp_pass = wrong_err = 0
            for r in e2_rows:
                ranked = sorted_distribution(r["oof_probs"])
                top_lbl, p1 = ranked[0]
                d1 = p1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
                if top_lbl != "PASS" and p1 >= t1 and d1 >= tg:
                    if r["gold"] == top_lbl:
                        tp_exact += 1
                    elif r["gold"] == "PASS":
                        fp_pass += 1
                    else:
                        wrong_err += 1
            n_hit = tp_exact + fp_pass + wrong_err
            prec = tp_exact / n_hit if n_hit > 0 else 0.0
            qualifies = 1 if (n_hit >= 3 and prec >= 0.85) else 0
            util = tp_exact * 1.0 - fp_pass * 3.0 - wrong_err * 1.5
            cand = (qualifies, round(util, 4), prec, tp_exact, t1, tg, fp_pass, wrong_err)
            if best_l1_23 is None or cand > best_l1_23:
                best_l1_23 = cand
    assert best_l1_23 is not None
    if best_l1_23[0] == 1:
        tau_abs_top1_l1, tau_abs_gap_l1 = best_l1_23[4], best_l1_23[5]
    else:
        # Strict OOF abstention (no magic constants): if no OOF grid point qualifies, never emit 2-3 directive
        tau_abs_top1_l1, tau_abs_gap_l1 = 1.01, 1.01

    # 3) Param slot effective cliff threshold: fitted on OOF Exam III
    best_p = None
    for tc in (0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
        tp = fp = wrong_cls = 0
        for r in e3_rows:
            ranked = sorted_distribution(r["oof_probs"])
            top_lbl, p1 = ranked[0]
            d1 = p1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
            if top_lbl != "OK" and d1 >= tc and p1 > 0.25:
                if r["gold"] == top_lbl:
                    tp += 1
                elif r["gold"] == "OK":
                    fp += 1
                else:
                    wrong_cls += 1
        util = tp * 1.0 - fp * 2.0 - wrong_cls * 0.5
        cand = (util, -abs(tc - 0.15), tc, tp, fp, wrong_cls)
        if best_p is None or cand > best_p:
            best_p = cand
    assert best_p is not None
    tau_param_cliff = best_p[2]

    # 4) Param slot 2-3 directive thresholds (tau_abs_top1_param, tau_abs_gap_param): fitted on OOF Exam III
    best_p_23 = None
    for t1 in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for tg in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            if tg < tau_param_cliff:
                continue
            tp_exact = fp_ok = wrong_cls = 0
            for r in e3_rows:
                ranked = sorted_distribution(r["oof_probs"])
                top_lbl, p1 = ranked[0]
                d1 = p1 - (ranked[1][1] if len(ranked) > 1 else 0.0)
                if top_lbl != "OK" and p1 >= t1 and d1 >= tg:
                    if r["gold"] == top_lbl:
                        tp_exact += 1
                    elif r["gold"] == "OK":
                        fp_ok += 1
                    else:
                        wrong_cls += 1
            n_hit = tp_exact + fp_ok + wrong_cls
            prec = tp_exact / n_hit if n_hit > 0 else 0.0
            qualifies = 1 if (n_hit >= 10 and prec >= 0.92) else 0
            util = tp_exact * 1.0 - fp_ok * 3.0 - wrong_cls * 1.5
            cand = (qualifies, round(util, 4), prec, tp_exact, t1, tg, fp_ok, wrong_cls)
            if best_p_23 is None or cand > best_p_23:
                best_p_23 = cand
    assert best_p_23 is not None
    if best_p_23[0] == 1:
        tau_abs_top1_param, tau_abs_gap_param = best_p_23[4], best_p_23[5]
    else:
        # Strict OOF abstention (no magic constants): if no OOF grid point qualifies, never emit 2-3 directive
        tau_abs_top1_param, tau_abs_gap_param = 1.01, 1.01

    return (
        {
            "tau_l1_cliff": tau_l1_cliff,
            "tau_abs_top1_l1": tau_abs_top1_l1,
            "tau_abs_gap_l1": tau_abs_gap_l1,
            "tau_param_cliff": tau_param_cliff,
            "tau_abs_top1_param": tau_abs_top1_param,
            "tau_abs_gap_param": tau_abs_gap_param,
        },
        {
            "l1_triggered_tp_vs_fp": {"tp": best_l1[3], "fp": best_l1[4]},
            "l1_23_fitted": {
                "qualified": bool(best_l1_23[0]),
                "tp_exact": best_l1_23[3],
                "fp_on_pass": best_l1_23[6],
                "wrong_err_type": best_l1_23[7],
                "precision": round(best_l1_23[2], 4),
            },
            "param_slot_triggered": {"tp": best_p[3], "fp_on_ok": best_p[4], "wrong_non_ok_type": best_p[5]},
            "param_23_fitted": {
                "qualified": bool(best_p_23[0]),
                "tp_exact": best_p_23[3],
                "fp_on_ok": best_p_23[6],
                "wrong_non_ok_type": best_p_23[7],
                "precision": round(best_p_23[2], 4),
            },
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate T-036 M04 thresholds strictly on Stage 1 T_dev predictions")
    ap.add_argument(
        "--t035-dir",
        type=Path,
        default=Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2]))) / "experiments/exp-20261125-t035-local-decision-model-arena",
    )
    ap.add_argument(
        "--t035-manifest",
        type=Path,
        default=Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2]))) / "outputs/reports/2026-11-25-t035-local-decision-model-arena/arena_dataset_manifest.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
    )
    args = ap.parse_args()

    manifest = json.loads(args.t035_manifest.read_text(encoding="utf-8"))
    if manifest.get("zero_tgate_overlap_verified") is not True:
        raise RuntimeError(f"REFUSING_CALIBRATION: zero_tgate_overlap_verified={manifest.get('zero_tgate_overlap_verified')}")

    ds_path = args.t035_dir / "artifacts" / "arena_dataset.jsonl"
    ds_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    if ds_sha != manifest.get("dataset_sha256"):
        raise RuntimeError(f"DATASET_SHA_MISMATCH: actual={ds_sha} expected={manifest.get('dataset_sha256')}")

    items_by_id: dict[str, dict[str, Any]] = {}
    with ds_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                items_by_id[obj["item_id"]] = obj

    profiles: dict[str, Any] = {
        "schema_version": "t036-m04-calibration-v1",
        "source_dataset_sha256": ds_sha,
        "source_t_gate_overlap_count": 0,
        "temperature_scaling_enabled": True,
        "models": {},
    }

    for slug in SELECTED_MODELS:
        pred_path = args.t035_dir / "artifacts" / "preds" / f"{slug}.jsonl"
        preds_by_id: dict[str, dict[str, Any]] = {}
        with pred_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row.get("status") == "ok":
                        preds_by_id[row["item_id"]] = row

        # Exam I
        e1_items = [it for it in items_by_id.values() if it["exam"] == "exam1"]
        e1_items.sort(key=lambda x: x["item_id"])
        e1_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e1_items]
        e1_acc = [it["acceptable_answers"] for it in e1_items]
        t_action, e1_oof, e1_cal_stats = fit_cv5_temperature(e1_probs, e1_acc)

        disagree_rows: list[dict[str, Any]] = []
        for it, oof_p in zip(e1_items, e1_oof):
            ranked = sorted_distribution(oof_p)
            top1 = str(ranked[0][0]).strip()
            draft_act = str(it.get("draft_action_label") or "").strip()
            # Exact online agreement predicate (approved_design_spec.md §3.2; zero Q2-B bypass):
            # Tool calls match exact action name; DIRECT_MESSAGE never auto-matches COMPLETE/ASK.
            same_as_draft = (draft_act != "DIRECT_MESSAGE") and (top1 == draft_act)
            if not same_as_draft:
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
        action_thr, action_diag = calibrate_action_thresholds(disagree_rows, m_max=3)

        # Exam II
        e2_items = [it for it in items_by_id.values() if it["exam"] == "exam2"]
        e2_items.sort(key=lambda x: x["item_id"])
        e2_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e2_items]
        e2_acc = [it["acceptable_answers"] for it in e2_items]
        t_l1, e2_oof, e2_cal_stats = fit_cv5_temperature(e2_probs, e2_acc)
        e2_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e2_items, e2_oof)]

        # Exam III (real + controlled)
        e3_items = [it for it in items_by_id.values() if it["exam"] in ("exam3_real", "exam3_controlled")]
        e3_items.sort(key=lambda x: x["item_id"])
        e3_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e3_items]
        e3_acc = [it["acceptable_answers"] for it in e3_items]
        t_param, e3_oof, e3_cal_stats = fit_cv5_temperature(e3_probs, e3_acc)
        e3_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e3_items, e3_oof)]

        l1p_thr, l1p_diag = calibrate_l1_and_param_thresholds(e2_rows, e3_rows)

        # Hard inequality assertions per M04 §3
        assert action_thr["tau_abs_top1"] >= action_thr["tau_mass"]
        assert action_thr["tau_abs_gap"] >= action_thr["tau_cliff"]

        profiles["models"][slug] = {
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profiles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote calibrated routing profiles -> {args.out}")
    for slug, prof in profiles["models"].items():
        print(f"\n=== {slug} ===")
        print("  temps:", prof["temperatures"])
        print("  action_routing:", prof["action_routing"])
        print("  l1_and_param_routing:", prof["l1_and_param_routing"])
        print("  m_max=3 buckets:", prof["diagnostics"]["action"]["m_max_sweep"]["3"])
        print("  l1/param diag:", prof["diagnostics"]["l1_and_param"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
