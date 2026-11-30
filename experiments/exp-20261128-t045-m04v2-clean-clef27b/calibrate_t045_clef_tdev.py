#!/usr/bin/env python3
"""T-045 Offline Zero-Leakage Isomorphic 3-Section `base_state` Calibration for Local `Cloudflare/clef` (27B).

Strictly implements S1.5 approved_design_spec.md (`4556d4b0...`) §3.1:
- Verifies SHA-256 of frozen `T-035` `arena_dataset.jsonl` (0% `T_gate` overlap).
- Strips `### Current 4B Draft (a_0)` from `Exam I` (`220` items across BFCL/ALFWorld/ToolSandbox)
  and `Exam III` (`367` BFCL parameter slot items: 155 real + 212 controlled), rewriting `Exam III`
  question wording via frozen `m04_v2_renderer.rewrite_arena_exam3_instructions` so offline calibration
  is 100% wire-identical to online `M04-v2.3 Clean` requests.
- Groups `Exam III` items sharing identical `base_state` into single `/v1/decide_batch` Clef
  `JointSchemaHead` forward passes (100% isomorphic to online `U-Prog-Clean-Full`).
- Applies native continuous BF16 logit 5-fold CV `calibrate_m04_thresholds.fit_cv5_temperature`
  (`eps=1e-12`, `nll_quantization_floor = 0.0`, NO commercial API `eta_nll=0.005` floor!) to fit
  `T_blind_action` (`T_mt_judge = T_blind_action`) and `T_param`, plus action routing thresholds
  (`m_max=3`, with `Fix E2` terminal equivalence via `is_offline_same_as_draft`) and `Exam III`
  parameter slot thresholds (`tau_param_cliff`, `tau_abs_top1_param`, `tau_abs_gap_param`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
for _p in (str(EXP_DIR), str(T043_DIR), str(T041_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_m04_thresholds as cal  # type: ignore  # noqa: E402
from calibrate_t041_jev_tdev import TERMINAL_ACTIONS, is_offline_same_as_draft  # type: ignore  # noqa: E402
from decision_client import DecisionRequest  # type: ignore  # noqa: E402
from m04_v2_renderer import (  # type: ignore  # noqa: E402
    rewrite_arena_exam3_instructions,
    strip_draft_from_arena_state,
)
from t045_clef_client import LocalClefDecisionClient  # noqa: E402
from t045_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    FROZEN_NLL_QUANT_FLOOR,
    T035_ARENA_DATASET_PATH,
    T035_ARENA_MANIFEST_PATH,
    sha256_file,
    verify_frozen_assets,
)


def collect_or_load_clef_base_state_predictions(
    *,
    items: list[dict[str, Any]],
    preds_path: Path,
    judge_url: str | None,
) -> dict[str, dict[str, Any]]:
    """Load complete base_state predictions or query local Clef-27B server once ($0.00)."""
    target_items = [
        it for it in items if it["exam"] in ("exam1", "exam3_real", "exam3_controlled")
    ]
    existing: dict[str, dict[str, Any]] = {}
    if preds_path.is_file():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("status") == "ok" and obj.get("probabilities"):
                    existing[str(obj["item_id"])] = obj

    # P1-2 FIX: Group ALL Exam III items by identical base_state BEFORE checking cache so resume never
    # alters joint-record group membership or question numbering, and use exact online `cand_0_slot_{j}` IDs.
    e1_missing = sorted(
        (it for it in target_items if it["exam"] == "exam1" and it["item_id"] not in existing),
        key=lambda x: x["item_id"],
    )
    e3_all_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in target_items:
        if it["exam"] in ("exam3_real", "exam3_controlled"):
            bs = strip_draft_from_arena_state(it["state"])
            e3_all_groups[bs].append(it)
    e3_groups: dict[str, list[dict[str, Any]]] = {
        bs: grp
        for bs, grp in e3_all_groups.items()
        if any(
            it["item_id"] not in existing
            or existing[it["item_id"]].get("question_id") != f"cand_0_slot_{idx}"
            or existing[it["item_id"]].get("batch_size") != len(grp)
            for idx, it in enumerate(sorted(grp, key=lambda x: x["item_id"]))
        )
    }
    n_needed = len(e1_missing) + sum(len(g) for g in e3_groups.values())
    if n_needed == 0:
        return existing

    if not judge_url:
        raise RuntimeError(
            f"Missing {n_needed}/{len(target_items)} Clef base_state calibration predictions and --judge-url not supplied"
        )

    client = LocalClefDecisionClient(judge_url)
    health = client.health()
    print(
        f"[T045-CAL] Connected to local Clef-27B: {health.get('model_slug')} "
        f"| mem_gb={health.get('gpu_mem_gb')} | needed={n_needed}/{len(target_items)} "
        f"(e1={len(e1_missing)}, e3_groups={len(e3_groups)})",
        flush=True,
    )

    preds_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with preds_path.open("a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        for r in records:
            existing[str(r["item_id"])] = r

    for idx, it in enumerate(e1_missing, start=1):
        bs = strip_draft_from_arena_state(it["state"])
        q = it["question"]
        req = DecisionRequest(
            state_text=bs,
            instructions=str(q["instructions"]),
            criteria=dict(q["criteria"]),
            question_id="decision",
            metadata={"stage": "t045_cal_blind_exam1", "env": it["env"]},
        )
        resp = client.decide(req)
        if resp.status != "ok" or not resp.probabilities:
            raise RuntimeError(f"Clef calibration Exam I failed on {it['item_id']}: {resp.status} {resp.error}")
        _append(
            [
                {
                    "item_id": it["item_id"],
                    "exam": it["exam"],
                    "env": it["env"],
                    "question_id": "decision",
                    "status": resp.status,
                    "model_slug": resp.model_slug,
                    "choice": resp.choice,
                    "probabilities": resp.probabilities,
                    "raw_logits": resp.raw_logits,
                    "latency_ms": resp.latency_ms,
                }
            ]
        )
        if idx % 25 == 0 or idx == len(e1_missing):
            print(f"[T045-CAL] Blind Exam I: {idx}/{len(e1_missing)} done (last={resp.latency_ms}ms)", flush=True)

    sorted_groups = sorted(e3_groups.items(), key=lambda kv: kv[1][0]["item_id"])
    e3_done = 0
    e3_total = sum(len(g) for _, g in sorted_groups)
    for g_idx, (bs, grp_items) in enumerate(sorted_groups, start=1):
        grp_sorted = sorted(grp_items, key=lambda x: x["item_id"])
        reqs: list[DecisionRequest] = []
        for s_idx, it in enumerate(grp_sorted):
            q = it["question"]
            reqs.append(
                DecisionRequest(
                    state_text=bs,
                    instructions=rewrite_arena_exam3_instructions(str(q["instructions"])),
                    criteria=dict(q["criteria"]),
                    question_id=f"cand_0_slot_{s_idx}",
                    metadata={"stage": "t045_cal_joint_exam3", "env": it["env"]},
                )
            )
        resps = client.decide_batch(reqs)
        out_list: list[dict[str, Any]] = []
        for s_idx, (it, resp) in enumerate(zip(grp_sorted, resps)):
            if resp.status != "ok" or not resp.probabilities:
                raise RuntimeError(
                    f"Clef calibration Exam III failed on {it['item_id']}: {resp.status} {resp.error}"
                )
            out_list.append(
                {
                    "item_id": it["item_id"],
                    "exam": it["exam"],
                    "env": it["env"],
                    "question_id": f"cand_0_slot_{s_idx}",
                    "status": resp.status,
                    "model_slug": resp.model_slug,
                    "choice": resp.choice,
                    "probabilities": resp.probabilities,
                    "raw_logits": resp.raw_logits,
                    "latency_ms": resp.latency_ms,
                    "batch_size": len(grp_sorted),
                }
            )
        _append(out_list)
        e3_done += len(out_list)
        if g_idx % 10 == 0 or g_idx == len(sorted_groups):
            print(
                f"[T045-CAL] Joint Exam III: group {g_idx}/{len(sorted_groups)} "
                f"({e3_done}/{e3_total} slots, last_batch={len(grp_sorted)}, lat={resps[0].latency_ms}ms)",
                flush=True,
            )

    ordered_all = [
        existing[it["item_id"]]
        for it in sorted(target_items, key=lambda x: x["item_id"])
        if it["item_id"] in existing
    ]
    tmp_p = preds_path.with_suffix(".jsonl.tmp")
    tmp_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_all) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_p, preds_path)
    return existing


def calibrate_t045_clef_profile(
    *,
    items: list[dict[str, Any]],
    preds_by_id: Mapping[str, dict[str, Any]],
    dataset_sha256: str,
    preds_sha256: str,
) -> dict[str, Any]:
    items_by_id = {it["item_id"]: it for it in items}

    # 1. Blind Exam I (all 220 items, native continuous BF16 logit 5-fold CV, NO eta_nll floor)
    e1_items = sorted((it for it in items_by_id.values() if it["exam"] == "exam1"), key=lambda x: x["item_id"])
    missing_e1 = [it["item_id"] for it in e1_items if it["item_id"] not in preds_by_id]
    if missing_e1:
        raise RuntimeError(f"CLEF_CAL_MISSING_EXAM1_PREDS: {len(missing_e1)} missing (e.g. {missing_e1[:3]})")
    e1_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e1_items]
    e1_acc = [it["acceptable_answers"] for it in e1_items]
    t_action, e1_oof, e1_cal_stats = cal.fit_cv5_temperature(e1_probs, e1_acc)
    e1_cal_stats["n_arena_total"] = len(e1_items)
    e1_cal_stats["n_ok_used"] = len(e1_items)

    blind_top1_acc = 0
    blind_err_draft_total = 0
    blind_err_draft_top1_gold = 0
    blind_err_tool_echo = 0
    blind_err_tool_total = 0
    disagree_rows: list[dict[str, Any]] = []
    n_terminal_short_circuit = 0

    for it, oof_p in zip(e1_items, e1_oof):
        ranked = cal.sorted_distribution(oof_p)
        top1 = str(ranked[0][0]).strip()
        acc_set = set(it["acceptable_answers"])
        if top1 in acc_set:
            blind_top1_acc += 1
        draft_act = str(it.get("draft_action_label") or "").strip()
        derr = bool(it.get("draft_is_error"))
        if derr:
            blind_err_draft_total += 1
            if top1 in acc_set:
                blind_err_draft_top1_gold += 1
            if draft_act != "DIRECT_MESSAGE":
                blind_err_tool_total += 1
                if top1 == draft_act:
                    blind_err_tool_echo += 1

        if draft_act == "DIRECT_MESSAGE" and top1 in TERMINAL_ACTIONS:
            n_terminal_short_circuit += 1
        if not is_offline_same_as_draft(draft_act, top1):
            disagree_rows.append(
                {
                    "item_id": it["item_id"],
                    "env": it["env"],
                    "oof_probs": oof_p,
                    "acceptable": acc_set,
                    "top1_ok": top1 in acc_set,
                    "draft_is_error": derr,
                }
            )

    action_thr, action_diag = cal.calibrate_action_thresholds(disagree_rows, m_max=FROZEN_M_MAX)
    action_diag["n_terminal_short_circuit_excluded"] = n_terminal_short_circuit
    action_diag["blind_exam1_top1_acc"] = f"{blind_top1_acc}/{len(e1_items)}"
    action_diag["blind_err_draft_top1_gold"] = f"{blind_err_draft_top1_gold}/{blind_err_draft_total}"
    action_diag["blind_err_tool_coincidental_same"] = f"{blind_err_tool_echo}/{blind_err_tool_total}"

    # 2. Joint Base-State Exam III (all 367 BFCL parameter slots, native continuous BF16 logit 5-fold CV)
    e3_items = sorted(
        (it for it in items_by_id.values() if it["exam"] in ("exam3_real", "exam3_controlled")),
        key=lambda x: x["item_id"],
    )
    missing_e3 = [it["item_id"] for it in e3_items if it["item_id"] not in preds_by_id]
    if missing_e3:
        raise RuntimeError(f"CLEF_CAL_MISSING_EXAM3_PREDS: {len(missing_e3)} missing (e.g. {missing_e3[:3]})")
    e3_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e3_items]
    e3_acc = [it["acceptable_answers"] for it in e3_items]
    t_param, e3_oof, e3_cal_stats = cal.fit_cv5_temperature(e3_probs, e3_acc)
    e3_cal_stats["n_arena_total"] = len(e3_items)
    e3_cal_stats["n_ok_used"] = len(e3_items)
    e3_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e3_items, e3_oof)]

    dummy_e2 = [{"oof_probs": {"PASS": 0.9, "ACTION_ERROR": 0.1}, "gold": "PASS"}]
    l1p_thr, l1p_diag = cal.calibrate_l1_and_param_thresholds(dummy_e2, e3_rows)
    param_thr = {
        "tau_param_cliff": l1p_thr["tau_param_cliff"],
        "tau_abs_top1_param": l1p_thr["tau_abs_top1_param"],
        "tau_abs_gap_param": l1p_thr["tau_abs_gap_param"],
    }

    if float(action_thr["tau_abs_top1"]) < float(action_thr["tau_mass"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_top1 < tau_mass in {action_thr}")
    if float(action_thr["tau_abs_gap"]) < float(action_thr["tau_cliff"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_gap < tau_cliff in {action_thr}")

    return {
        "schema_version": "t045-m04v2-clef27b-base-state-calibration-v1",
        "source_dataset_sha256": dataset_sha256,
        "source_preds_sha256": preds_sha256,
        "source_t_gate_overlap_count": 0,
        "temperature_scaling_enabled": True,
        "calibration_method": "continuous_bf16_logit_cv5_eps1e12",
        "nll_quantization_floor": FROZEN_NLL_QUANT_FLOOR,
        "wire_isomorphic_base_state": True,
        "exam3_joint_schema_batched": True,
        "models": {
            FROZEN_JUDGE_SLUG: {
                "temperatures": {
                    "action": t_action,
                    "param": t_param,
                    "mt_judge": t_action,
                },
                "action_routing": action_thr,
                "param_routing": param_thr,
                "calibration_stats": {
                    "blind_exam1_action": e1_cal_stats,
                    "joint_exam3_param": e3_cal_stats,
                },
                "action_diagnostics": action_diag,
                "param_diagnostics": l1p_diag.get("param", l1p_diag),
            }
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Calibrate T-045 M04-v2.3 Clef-27B profile on 3-section base_state T_dev Arena ($0.00)"
    )
    ap.add_argument("--judge-url", default=None)
    ap.add_argument(
        "--preds-jsonl",
        type=Path,
        default=EXP_DIR / "artifacts" / "tdev_calibration" / "clef27b_base_state_preds.jsonl",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=EXP_DIR / "t045_clef27b_calibrated_profile.json",
    )
    args = ap.parse_args()

    verified = verify_frozen_assets(require_arena_dataset=True)
    manifest = json.loads(T035_ARENA_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("zero_tgate_overlap_verified") is not True:
        raise RuntimeError(
            f"ARENA_MANIFEST_NOT_ZERO_TGATE_VERIFIED: {manifest.get('zero_tgate_overlap_verified')!r}"
        )

    items = [
        json.loads(line)
        for line in T035_ARENA_DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    preds_by_id = collect_or_load_clef_base_state_predictions(
        items=items,
        preds_path=args.preds_jsonl,
        judge_url=args.judge_url,
    )
    preds_sha = sha256_file(args.preds_jsonl)

    profile = calibrate_t045_clef_profile(
        items=items,
        preds_by_id=preds_by_id,
        dataset_sha256=verified["t035_arena_dataset"],
        preds_sha256=preds_sha,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    out_sha = sha256_file(args.out_json)
    p_m = profile["models"][FROZEN_JUDGE_SLUG]
    print(
        json.dumps(
            {
                "status": "ok",
                "out_json": str(args.out_json),
                "profile_sha256": out_sha,
                "temperatures": p_m["temperatures"],
                "action_routing": p_m["action_routing"],
                "param_routing": p_m["param_routing"],
                "calibration_stats": p_m["calibration_stats"],
                "action_diagnostics": p_m["action_diagnostics"],
                "param_diagnostics": p_m["param_diagnostics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
