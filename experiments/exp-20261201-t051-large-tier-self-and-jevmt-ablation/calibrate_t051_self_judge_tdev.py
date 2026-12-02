#!/usr/bin/env python3
"""T-051 Offline Zero-Leakage Isomorphic 3-Section `base_state` Calibration (`Method 1A` on `35B-A3B` & `27B`).

Strictly implements S1.5 `approved_design_spec.md` (`d16948ec...`) §2.2.1:
- Verifies SHA-256 of frozen `T-035` `arena_dataset.jsonl` and `arena_dataset_manifest.json` (`0%` `T_gate` overlap).
- Strips `### Current 4B Draft (a_0)` from the `220` `exam1` items via frozen `m04_v2_renderer.strip_draft_from_arena_state`
  so offline calibration is `100%` wire-isomorphic to online `Blind Exam I`.
- Queries frozen `VLLMMethod1ADecisionClient` for each large tier `executor_slug` in `("qwen3.5-35b-a3b-awq", "qwen3.5-27b-awq")`,
  persisting raw predictions under `artifacts/calibration/<executor_slug>_base_state_exam1.jsonl` (`$0.00` external API).
- Fits 5-fold OOF continuous temperature `T_action` (`T_mt_judge = T_action`, `eps=1e-12`, `nll_quantization_floor = 0.0`)
  and M04 §3 mutually exclusive 3-state routing thresholds (`m_max=3`, `tau_abs_top1 >= tau_mass`, `tau_abs_gap >= tau_cliff`)
  via frozen `calibrate_m04_thresholds`, writing deterministic `t051_large_tier_self_judge_profiles.json`.
"""

from __future__ import annotations

import argparse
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
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
for _p in (str(EXP_DIR), str(T050_DIR), str(T043_DIR), str(T041_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_m04_thresholds as cal  # type: ignore  # noqa: E402
from calibrate_t041_jev_tdev import TERMINAL_ACTIONS, is_offline_same_as_draft  # type: ignore  # noqa: E402
from decision_client import DecisionRequest  # type: ignore  # noqa: E402
from m04_v2_renderer import strip_draft_from_arena_state  # type: ignore  # noqa: E402
from t051_frozen_guard import (  # noqa: E402
    DEFAULT_SELF_CALIBRATION_PATH,
    FROZEN_M_MAX,
    T035_ARENA_DATASET_PATH,
    T035_ARENA_MANIFEST_PATH,
    T051_TIERS,
    get_t051_runnable_spec,
    load_tgate_bfcl_manifest,
    sha256_file,
    verify_frozen_assets,
)
from vllm_method1a_client import VLLMMethod1ADecisionClient  # type: ignore  # noqa: E402

DEFAULT_CAL_PREDS_DIR = EXP_DIR / "artifacts" / "calibration"


def verify_arena_zero_tgate_overlap() -> list[dict[str, Any]]:
    verify_frozen_assets()
    manifest = json.loads(T035_ARENA_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("zero_tgate_overlap_verified") is not True:
        raise RuntimeError(f"ARENA_TGATE_OVERLAP_NOT_VERIFIED: {manifest.get('zero_tgate_overlap_verified')!r}")
    items = [json.loads(ln) for ln in T035_ARENA_DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    e1_items = sorted((it for it in items if it.get("exam") == "exam1"), key=lambda x: str(x["item_id"]))
    if len(e1_items) != 220:
        raise RuntimeError(f"Expected 220 exam1 items in arena_dataset.jsonl, got {len(e1_items)}")
    _, tg_bfcl = load_tgate_bfcl_manifest()
    tg_task_ids = {str(s["task_id"]) for s in tg_bfcl}
    for it in e1_items:
        if it.get("env") == "bfcl":
            parts = str(it["item_id"]).split("__")
            if len(parts) >= 3 and parts[2] in tg_task_ids:
                raise RuntimeError(f"ARENA_BFCL_TGATE_LEAKAGE: {it['item_id']}")
    return e1_items


def collect_or_load_tier_exam1_predictions(
    *,
    executor_slug: str,
    e1_items: list[dict[str, Any]],
    preds_path: Path,
    vllm_urls: list[str] | None,
    concurrency: int = 8,
) -> dict[str, dict[str, Any]]:
    spec = get_t051_runnable_spec(executor_slug)
    served_name = str(spec["served_model_name"])

    existing: dict[str, dict[str, Any]] = {}
    if preds_path.is_file():
        for ln in preds_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if (
                    obj.get("status") == "ok"
                    and obj.get("model_slug") == executor_slug
                    and obj.get("served_model_name") == served_name
                    and obj.get("probabilities")
                ):
                    existing[str(obj["item_id"])] = obj

    missing = [it for it in e1_items if str(it["item_id"]) not in existing]
    if missing:
        if not vllm_urls:
            raise RuntimeError(
                f"Missing {len(missing)}/{len(e1_items)} calibration predictions for {executor_slug} and --vllm-urls not given"
            )
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        write_lock = threading.Lock()
        clients = [
            VLLMMethod1ADecisionClient(
                vllm_urls,
                pinned_endpoint_idx=i,
                executor_slug=executor_slug,
                served_model_name=served_name,
            )
            for i in range(max(1, len(vllm_urls)))
        ]

        def _eval_one(idx: int, it: dict[str, Any]) -> dict[str, Any]:
            bs = strip_draft_from_arena_state(str(it["state"]))
            if "### Current 4B Draft" in bs or "### Current Draft" in bs:
                raise RuntimeError(f"DRAFT_STRIP_FAILED on {it['item_id']}")
            q = it["question"]
            req = DecisionRequest(
                state_text=bs,
                instructions=str(q["instructions"]),
                criteria=dict(q["criteria"]),
                question_id="decision",
                metadata={"stage": "t051_cal_blind_exam1", "env": it["env"]},
            )
            cl = clients[idx % len(clients)]
            resp = cl.decide(req, capture_wire=False)
            if resp.status != "ok" or not resp.probabilities:
                raise RuntimeError(f"Calibration Method 1A failed on {executor_slug} {it['item_id']}: {resp.status} {resp.error}")
            rec = {
                "item_id": str(it["item_id"]),
                "exam": str(it["exam"]),
                "env": str(it["env"]),
                "question_id": "decision",
                "status": "ok",
                "model_slug": executor_slug,
                "served_model_name": served_name,
                "choice": resp.choice,
                "probabilities": resp.probabilities,
                "raw_logits": resp.raw_logits,
                "latency_ms": resp.latency_ms,
            }
            with write_lock:
                with preds_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
            return rec

        print(
            f"[T051-CAL] Running {len(missing)}/{len(e1_items)} draftless Exam I items on {executor_slug} ({served_name})...",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futs = {pool.submit(_eval_one, i, it): it["item_id"] for i, it in enumerate(missing)}
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                existing[rec["item_id"]] = rec
                done += 1
                if done % 55 == 0 or done == len(missing):
                    print(f"[T051-CAL] {executor_slug}: {done}/{len(missing)} done", flush=True)

    if len(existing) != len(e1_items):
        raise RuntimeError(f"Incomplete calibration predictions for {executor_slug}: {len(existing)}/{len(e1_items)}")

    ordered = [existing[str(it["item_id"])] for it in e1_items]
    tmp_p = preds_path.with_suffix(".jsonl.tmp")
    tmp_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
    os.replace(tmp_p, preds_path)
    return existing


def fit_single_tier_profile(
    *,
    executor_slug: str,
    e1_items: list[dict[str, Any]],
    preds_by_id: Mapping[str, dict[str, Any]],
    preds_sha256: str,
) -> dict[str, Any]:
    e1_probs = [preds_by_id[str(it["item_id"])]["probabilities"] for it in e1_items]
    e1_acc = [list(it["acceptable_answers"]) for it in e1_items]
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

    if float(action_thr["tau_abs_top1"]) < float(action_thr["tau_mass"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_top1 < tau_mass in {executor_slug} {action_thr}")
    if float(action_thr["tau_abs_gap"]) < float(action_thr["tau_cliff"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_gap < tau_cliff in {executor_slug} {action_thr}")

    return {
        "executor_slug": executor_slug,
        "source_preds_sha256": preds_sha256,
        "temperatures": {
            "action": t_action,
            "mt_judge": t_action,
        },
        "action_routing": action_thr,
        "calibration_stats": {
            "blind_exam1_action": e1_cal_stats,
        },
        "action_diagnostics": action_diag,
    }


def calibrate_tier_into_file(
    *,
    executor_slug: str,
    vllm_urls: list[str] | None,
    preds_dir: Path = DEFAULT_CAL_PREDS_DIR,
    out_json: Path = DEFAULT_SELF_CALIBRATION_PATH,
    concurrency: int = 8,
) -> dict[str, Any]:
    get_t051_runnable_spec(executor_slug)
    e1_items = verify_arena_zero_tgate_overlap()
    dataset_sha = sha256_file(T035_ARENA_DATASET_PATH)
    preds_path = preds_dir / f"{executor_slug}_base_state_exam1.jsonl"
    preds_by_id = collect_or_load_tier_exam1_predictions(
        executor_slug=executor_slug,
        e1_items=e1_items,
        preds_path=preds_path,
        vllm_urls=vllm_urls,
        concurrency=concurrency,
    )
    preds_sha = sha256_file(preds_path)
    tier_prof = fit_single_tier_profile(
        executor_slug=executor_slug,
        e1_items=e1_items,
        preds_by_id=preds_by_id,
        preds_sha256=preds_sha,
    )

    doc: dict[str, Any] = {
        "schema_version": "t051-m04v23-large-tier-self-judge-method1a-base-state-calibration-v1",
        "source_dataset_sha256": dataset_sha,
        "source_t_gate_overlap_count": 0,
        "temperature_scaling_enabled": True,
        "calibration_method": "continuous_awq_method1a_logit_cv5_eps1e12",
        "nll_quantization_floor": 0.0,
        "wire_isomorphic_base_state": True,
        "models": {},
    }
    if out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        if isinstance(prev.get("models"), dict):
            doc["models"].update(prev["models"])

    doc["models"][executor_slug] = tier_prof
    ordered_models = {k: doc["models"][k] for k in T051_TIERS if k in doc["models"]}
    for k, v in doc["models"].items():
        if k not in ordered_models:
            ordered_models[k] = v
    doc["models"] = ordered_models

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_json)
    print(
        f"[T051-CAL] Saved {executor_slug} -> {out_json} | T_action={tier_prof['temperatures']['action']} "
        f"| routing={tier_prof['action_routing']} | top1={tier_prof['action_diagnostics']['blind_exam1_top1_acc']}",
        flush=True,
    )
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate T-051 Method 1A Self-Judge profile(s) on T_dev Arena")
    ap.add_argument("--executor-slug", required=True, choices=[*T051_TIERS, "from_cached_all"])
    ap.add_argument("--vllm-urls", default="")
    ap.add_argument("--preds-dir", type=Path, default=DEFAULT_CAL_PREDS_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_SELF_CALIBRATION_PATH)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()] or None
    if args.executor_slug == "from_cached_all":
        for tier in T051_TIERS:
            calibrate_tier_into_file(
                executor_slug=tier,
                vllm_urls=None,
                preds_dir=args.preds_dir,
                out_json=args.out_json,
                concurrency=args.concurrency,
            )
    else:
        calibrate_tier_into_file(
            executor_slug=args.executor_slug,
            vllm_urls=urls,
            preds_dir=args.preds_dir,
            out_json=args.out_json,
            concurrency=args.concurrency,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
