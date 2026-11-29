#!/usr/bin/env python3
"""T-043 Stage 1A: Offline isomorphic 3-section `base_state` calibration on frozen `T_dev` Arena.

Strictly implements S1.5 approved_design_spec.md (1326b857...) §3.1:
- Verifies SHA-256 of frozen `arena_dataset.jsonl` (0% T_gate overlap).
- Strips `### Current 4B Draft (a_0)` from `Exam I` (220 items across BFCL/ALFWorld/ToolSandbox)
  and `Exam III` (367 BFCL parameter slot items: 155 real + 212 controlled), mapping `Exam III`
  question wording via `rewrite_arena_exam3_instructions` so offline calibration is 100% wire-identical
  to online `M04-v2` requests.
- Groups `Exam III` items sharing identical `base_state` into single `/v1/decide_batch` calls!
- Applies `Fix E1` quantization-aware 5-fold CV (`eta_nll = 0.005`) to fit `T_blind_action`, `T_param`,
  `T_mt_judge = T_blind_action`, action 3-state routing thresholds on true disagreements, and parameter
  slot thresholds (`tau_param_cliff`, `tau_abs_top1_param`, `tau_abs_gap_param`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
for _p in (str(EXP_DIR), str(T041_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_m04_thresholds as cal  # type: ignore  # noqa: E402
from calibrate_t041_jev_tdev import (  # type: ignore  # noqa: E402
    TERMINAL_ACTIONS,
    fit_cv5_temperature_quantized,
    is_offline_same_as_draft,
)
from decision_client import DecisionRequest  # type: ignore  # noqa: E402
from m04_v2_renderer import (  # noqa: E402
    rewrite_arena_exam3_instructions,
    strip_draft_from_arena_state,
)
from t043_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    QUANT_HALF_STEP_NLL_FLOOR,
    T035_ARENA_DATASET_PATH,
    T035_ARENA_MANIFEST_PATH,
    sha256_file,
    verify_frozen_assets,
)
from typesafe_jev_gateway import GatewayJevDecisionClient  # type: ignore  # noqa: E402


def _load_held_calibration_item_ids(unknown_holds_path: Path | None) -> set[str]:
    held_items: set[str] = set()
    if unknown_holds_path is not None and unknown_holds_path.is_file():
        for line in unknown_holds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            sid = str(rec.get("slot_id") or "")
            if sid.startswith("tdev_cal::"):
                held_items.add(sid.split("tdev_cal::", 1)[1])
    return held_items


def collect_or_load_base_state_predictions(
    *,
    items: list[dict[str, Any]],
    preds_path: Path,
    judge_url: str | None,
    unknown_holds_path: Path | None = None,
    concurrency: int = 8,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load existing complete `base_state` predictions or query gateway once (never re-sending held IDs)."""
    target_items = [
        it for it in items if it["exam"] in ("exam1", "exam3_real", "exam3_controlled")
    ]
    held_item_ids = _load_held_calibration_item_ids(unknown_holds_path)
    existing: dict[str, dict[str, Any]] = {}
    if preds_path.is_file():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("status") == "ok" and obj.get("probabilities"):
                    existing[str(obj["item_id"])] = obj

    missing = [
        it
        for it in target_items
        if it["item_id"] not in existing and it["item_id"] not in held_item_ids
    ]
    if not missing:
        return existing, sorted(held_item_ids)

    if not judge_url:
        raise RuntimeError(
            f"Missing {len(missing)}/{len(target_items)} base_state calibration predictions and --judge-url not supplied"
        )

    client = GatewayJevDecisionClient(judge_url)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()

    def _append_Incremental(records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with write_lock:
            with preds_path.open("a", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            for r in records:
                existing[str(r["item_id"])] = r

    # Separate Exam I (single question per base_state) vs Exam III (group by identical base_state!)
    e1_missing = [it for it in missing if it["exam"] == "exam1"]
    e3_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in missing:
        if it["exam"] in ("exam3_real", "exam3_controlled"):
            bs = strip_draft_from_arena_state(it["state"])
            e3_groups[bs].append(it)

    def _run_e1(it: dict[str, Any]) -> None:
        bs = strip_draft_from_arena_state(it["state"])
        q = it["question"]
        req = DecisionRequest(
            state_text=bs,
            instructions=str(q["instructions"]),
            criteria=dict(q["criteria"]),
            question_id="decision",
            metadata={"stage": "t043_cal_blind_exam1", "env": it["env"]},
        )
        resp = client.decide(
            req,
            context_meta={
                "slot_id": f"tdev_cal::{it['item_id']}",
                "arm": "T043_CAL",
                "step_idx": 0,
                "stage": "t043_cal_blind_exam1",
            },
        )
        if resp.status == "unknown_hold":
            with write_lock:
                held_item_ids.add(str(it["item_id"]))
            return
        if resp.status != "ok" or not resp.probabilities:
            raise RuntimeError(f"Calibration Exam I failed on {it['item_id']}: {resp.status} {resp.error}")
        _append_Incremental(
            [
                {
                    "item_id": it["item_id"],
                    "exam": it["exam"],
                    "env": it["env"],
                    "status": resp.status,
                    "model_slug": resp.model_slug,
                    "choice": resp.choice,
                    "probabilities": resp.probabilities,
                    "latency_ms": resp.latency_ms,
                }
            ]
        )

    def _run_e3_batch(group_idx: int, bs: str, grp_items: list[dict[str, Any]]) -> None:
        grp_sorted = sorted(grp_items, key=lambda x: x["item_id"])
        reqs: list[DecisionRequest] = []
        for idx, it in enumerate(grp_sorted):
            q = it["question"]
            reqs.append(
                DecisionRequest(
                    state_text=bs,
                    instructions=rewrite_arena_exam3_instructions(str(q["instructions"])),
                    criteria=dict(q["criteria"]),
                    question_id=f"cal_slot_{idx}",
                    metadata={"stage": "t043_cal_joint_exam3", "env": it["env"]},
                )
            )
        resps = client.decide_batch(
            reqs,
            context_meta={
                "slot_id": f"tdev_cal_e3_grp::{group_idx}::{grp_sorted[0]['item_id']}",
                "arm": "T043_CAL",
                "step_idx": 0,
                "stage": "t043_cal_joint_exam3",
            },
        )
        out_list: list[dict[str, Any]] = []
        for it, resp in zip(grp_sorted, resps):
            if resp.status == "unknown_hold":
                with write_lock:
                    held_item_ids.add(str(it["item_id"]))
                continue
            if resp.status != "ok" or not resp.probabilities:
                raise RuntimeError(f"Calibration Exam III failed on {it['item_id']}: {resp.status} {resp.error}")
            out_list.append(
                {
                    "item_id": it["item_id"],
                    "exam": it["exam"],
                    "env": it["env"],
                    "status": resp.status,
                    "model_slug": resp.model_slug,
                    "choice": resp.choice,
                    "probabilities": resp.probabilities,
                    "latency_ms": resp.latency_ms,
                    "batch_size": len(grp_sorted),
                }
            )
        _append_Incremental(out_list)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs_e1 = [pool.submit(_run_e1, it) for it in e1_missing]
        futs_e3 = [
            pool.submit(_run_e3_batch, g_idx, bs, grp)
            for g_idx, (bs, grp) in enumerate(sorted(e3_groups.items(), key=lambda kv: kv[1][0]["item_id"]))
        ]
        for f in as_completed(futs_e1):
            f.result()
        for f in as_completed(futs_e3):
            f.result()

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
    return existing, sorted(held_item_ids)


def calibrate_t043_profile(
    *,
    items: list[dict[str, Any]],
    preds_by_id: Mapping[str, dict[str, Any]],
    held_item_ids: list[str],
    dataset_sha256: str,
    preds_sha256: str,
    eta_nll: float = QUANT_HALF_STEP_NLL_FLOOR,
) -> dict[str, Any]:
    items_by_id = {it["item_id"]: it for it in items}

    # 1. Blind Exam I (3-section base_state, excluding any unknown_hold isolated items per §3.3)
    e1_all = sorted((it for it in items_by_id.values() if it["exam"] == "exam1"), key=lambda x: x["item_id"])
    e1_items = [it for it in e1_all if it["item_id"] in preds_by_id]
    e1_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e1_items]
    e1_acc = [it["acceptable_answers"] for it in e1_items]
    t_action, e1_oof, e1_cal_stats = fit_cv5_temperature_quantized(e1_probs, e1_acc, eta_nll=eta_nll)
    e1_cal_stats["n_arena_total"] = len(e1_all)
    e1_cal_stats["n_ok_used"] = len(e1_items)
    e1_cal_stats["n_unknown_hold_isolated"] = len(e1_all) - len(e1_items)

    # Compute blind accuracy & anti-sycophancy diagnostic on error drafts!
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

    # 2. Joint Base-State Exam III (367 BFCL parameter slot items)
    e3_all = sorted(
        (it for it in items_by_id.values() if it["exam"] in ("exam3_real", "exam3_controlled")),
        key=lambda x: x["item_id"],
    )
    e3_items = [it for it in e3_all if it["item_id"] in preds_by_id]
    e3_probs = [preds_by_id[it["item_id"]]["probabilities"] for it in e3_items]
    e3_acc = [it["acceptable_answers"] for it in e3_items]
    t_param, e3_oof, e3_cal_stats = fit_cv5_temperature_quantized(e3_probs, e3_acc, eta_nll=eta_nll)
    e3_cal_stats["n_arena_total"] = len(e3_all)
    e3_cal_stats["n_ok_used"] = len(e3_items)
    e3_cal_stats["n_unknown_hold_isolated"] = len(e3_all) - len(e3_items)
    e3_rows = [{"oof_probs": p, "gold": it["acceptable_answers"][0]} for it, p in zip(e3_items, e3_oof)]

    # Reuse exact T-036 parameter slot threshold grid via dummy non-empty e2_rows placeholder (L1 unused in M04-v2)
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
        "schema_version": "t043-m04v2-jev-base-state-calibration-v1",
        "source_dataset_sha256": dataset_sha256,
        "source_preds_sha256": preds_sha256,
        "source_t_gate_overlap_count": 0,
        "temperature_scaling_enabled": True,
        "nll_quantization_floor": eta_nll,
        "wire_isomorphic_base_state": True,
        "held_unknown_items": held_item_ids,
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
    ap = argparse.ArgumentParser(description="Calibrate T-043 M04-v2 Jev profile on 3-section base_state T_dev Arena")
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument(
        "--unknown-holds-jsonl",
        type=Path,
        default=EXP_DIR / "artifacts" / "online_ledger" / "jev_unknown_holds.jsonl",
    )
    ap.add_argument(
        "--preds-jsonl",
        type=Path,
        default=EXP_DIR / "artifacts" / "tdev_calibration" / "jev_1_14_base_state_preds.jsonl",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=EXP_DIR / "t043_jev_calibrated_profile.json",
    )
    args = ap.parse_args()

    verified = verify_frozen_assets(require_arena_dataset=True)
    manifest = json.loads(T035_ARENA_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("zero_tgate_overlap_verified") is not True:
        raise RuntimeError(f"ARENA_MANIFEST_NOT_ZERO_TGATE_VERIFIED: {manifest.get('zero_tgate_overlap_verified')!r}")

    items = [
        json.loads(line)
        for line in T035_ARENA_DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    preds_by_id, held_item_ids = collect_or_load_base_state_predictions(
        items=items,
        preds_path=args.preds_jsonl,
        judge_url=args.judge_url,
        unknown_holds_path=args.unknown_holds_jsonl,
        concurrency=args.concurrency,
    )
    preds_sha = sha256_file(args.preds_jsonl)

    profile = calibrate_t043_profile(
        items=items,
        preds_by_id=preds_by_id,
        held_item_ids=held_item_ids,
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
                "action_diagnostics": p_m["action_diagnostics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
