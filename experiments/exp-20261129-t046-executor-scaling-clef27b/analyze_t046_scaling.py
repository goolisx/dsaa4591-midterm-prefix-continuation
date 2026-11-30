#!/usr/bin/env python3
"""Statistical & Mechanism Analyzer for T-046 (6-Tier Qwen3.5 Executor Scaling under M04-v2.3 Clean + Clef-27B).

Strictly implements S1.5 approved_design_spec.md (`93cc0212...`) §5.2 & S3 Round 1 + Independent Reviewer CP1 fixes:
- Fail-closed full-matrix completion gate across all 5 newly executed tiers (`0.8b`, `2b`, `9b`,
  `35b-a3b-awq`, `27b-awq`) x 2 arms (`N0`, `U-Prog-Clean-NoE3`) x `868` slots (`8,680` new slots)
  plus strict verified read-only `4B` anchors (`T-037 N0 868 = 362/868` + `T-045 Clean-NoE3 600+268`).
- Independent path/manifest identity checks on every loaded slot (`P1-5`, `P1-6`).
- Primary cluster sign-flip p-value flips whole-cluster slot sums aligned to ITT `net_slots`/`net_pp`,
  reporting equal-task cluster-mean effect & p-value alongside (`P1-7`).
- Full float precision preserved through 6-tier Holm-Bonferroni (`P2-2`), all 15 cross-tier leapfrog
  pairs + fail-closed `T-023` `SC5/ER` head-to-head contrasts (`P2-3`), pre-dedup microtree entry &
  executed sandbox error filter rates (`P2-1`), and split candidate vs executed `miss_func 150`
  wakeup/residual-refusal rates across all traced slots (`P1-8`).
"""

from __future__ import annotations
import os

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
SSD_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data"))
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
for _p in (str(EXP_DIR), str(T043_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_t043_results as a43  # type: ignore  # noqa: E402
from t046_frozen_guard import (  # noqa: E402
    EXECUTOR_REGISTRY,
    EXECUTOR_TIER_ORDER,
    FROZEN_JUDGE_SLUG,
    MISS_FUNC_HELDOUT_TOOLS_PATH,
    MISS_FUNC_HELDOUT_TOOLS_SHA256,
    NEW_EXECUTOR_TIERS,
    T023_BFCL600_REF_PATH,
    T023_BFCL600_REF_SHA256,
    T045_CALIBRATED_PROFILE_SHA256,
    load_tgate_manifest,
    sha256_file,
    validate_slot_record_identity,
    verify_frozen_assets,
)

T037_RUNS = SSD_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm" / "artifacts" / "runs"
T043_RUNS = SSD_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04" / "artifacts" / "runs"
T045_RUNS = SSD_ROOT / "experiments" / "exp-20261128-t045-m04v2-clean-clef27b" / "artifacts" / "runs"
DEFAULT_T046_RUNS = EXP_DIR / "artifacts" / "runs"
FROZEN_T037_4B_N0_PASS_COUNT = 362

BFCL_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)


def holm_bonferroni(p_map: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni multiplicity adjustment preserving monotonicity & full IEEE-754 precision."""
    items = sorted(p_map.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(items):
        adj = min(1.0, float(p_raw) * float(m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = float(running_max)
    return adjusted


def load_verified_miss_func_heldout_tools(
    path: Path = MISS_FUNC_HELDOUT_TOOLS_PATH,
    *,
    expected_sha256: str | None = MISS_FUNC_HELDOUT_TOOLS_SHA256,
) -> dict[str, set[str]]:
    if not path.is_file():
        raise RuntimeError(f"MISS_FUNC_HELDOUT_TOOLS_MISSING: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(
            f"MISS_FUNC_HELDOUT_TOOLS_TAMPERED: {path} sha256={actual_sha} != expected {expected_sha256}"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not raw:
        raise RuntimeError(f"MISS_FUNC_HELDOUT_TOOLS_CORRUPT: {path}")
    out: dict[str, set[str]] = {}
    for tid, tools in raw.items():
        s = {str(t) for t in (tools or []) if str(t)}
        if not s:
            raise RuntimeError(f"MISS_FUNC_HELDOUT_TOOLS_EMPTY_ENTRY: task_id={tid!r}")
        out[str(tid)] = s
    return out


def load_verified_t023_reference(
    path: Path = T023_BFCL600_REF_PATH,
    *,
    expected_sha256: str | None = T023_BFCL600_REF_SHA256,
) -> dict[str, Any]:
    """Fail-closed loader for pinned T-023 BFCL 600 SC(K=5) & ER historical reference."""
    if not path.is_file():
        raise RuntimeError(f"T023_REFERENCE_MISSING: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(
            f"T023_REFERENCE_TAMPERED: {path} sha256={actual_sha} != expected {expected_sha256}"
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    arms_ov = doc.get("arms_overview")
    if not isinstance(arms_ov, Mapping) or not arms_ov:
        raise RuntimeError(f"T023_REFERENCE_BAD_SCHEMA: missing non-empty 'arms_overview' in {path}")
    by_tier: dict[str, dict[str, Any]] = {}
    for tier in EXECUTOR_TIER_ORDER:
        t_entry: dict[str, Any] = {}
        for method in ("N0", "SC", "ER"):
            k = f"{tier}::{method}"
            if k not in arms_ov or not isinstance(arms_ov[k], Mapping):
                raise RuntimeError(f"T023_REFERENCE_MISSING_ARM: {k!r}")
            row = arms_ov[k]
            t_entry[method] = {
                "passed": int(row["passed"]),
                "itt_pass_pct": float(row["itt_pass_rate_pct"]),
            }
        by_tier[tier] = t_entry
    return {
        "source_sha256": actual_sha,
        "decoding_note": "Historical T-023 BFCL 600 (presence_penalty=1.5, max_tokens=4096, K=5 for SC)",
        "by_tier": by_tier,
    }


def compute_paired_itt_t046(
    slots_a: Mapping[str, Mapping[str, Any]],
    slots_b: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    seed: int = 20261129,
) -> dict[str, Any]:
    win_a = 0
    win_b = 0
    both_pass = 0
    both_fail = 0
    buckets_a: Counter[str] = Counter()
    buckets_b: Counter[str] = Counter()
    n_both_scored = 0
    by_cluster: dict[str, list[float]] = {}

    for k in planned_keys:
        ra = slots_a.get(k)
        rb = slots_b.get(k)
        sa, ba = a43._slot_outcome_bucket(ra)
        sb, bb = a43._slot_outcome_bucket(rb)
        buckets_a[ba] += 1
        buckets_b[bb] += 1
        if ba in ("pass", "scored_fail") and bb in ("pass", "scored_fail"):
            n_both_scored += 1
        if sa and sb:
            both_pass += 1
        elif sa and not sb:
            win_a += 1
        elif sb and not sa:
            win_b += 1
        else:
            both_fail += 1
        ck = a43._cluster_key(k, ra or rb)
        by_cluster.setdefault(ck, []).append(float(int(sa) - int(sb)))

    # Primary cluster sign-flip p flips whole-cluster slot sums so null matches slot-level `net_slots` / `net_pp` (`P1-7`)
    cluster_sums = [sum(v) for v in by_cluster.values()]
    cluster_means = [sum(v) / len(v) for v in by_cluster.values()]
    n_plan = len(planned_keys)
    n_clusters = len(by_cluster)
    return {
        "n_planned": n_plan,
        "n_clusters": n_clusters,
        "n_both_scored": n_both_scored,
        "a_pass": both_pass + win_a,
        "b_pass": both_pass + win_b,
        "a_buckets": dict(buckets_a),
        "b_buckets": dict(buckets_b),
        "net_slots": win_a - win_b,
        "net_pp": round((win_a - win_b) / max(1, n_plan) * 100.0, 2),
        "win_a_only": win_a,
        "win_b_only": win_b,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_p_two_sided": float(a43.exact_mcnemar_two_sided(win_a, win_b)),
        "cluster_sign_flip_p": float(a43.cluster_sign_flip_p(cluster_sums, n_perm=20000, seed=seed)),
        "equal_task_mean_pp": round((sum(cluster_means) / max(1, n_clusters)) * 100.0, 2),
        "equal_task_cluster_sign_flip_p": float(a43.cluster_sign_flip_p(cluster_means, n_perm=20000, seed=seed)),
    }


def load_t046_tier_arm_slots(
    runs_root: Path,
    *,
    executor_slug: str,
    arm: str,
    allowed_planned_keys: set[str],
) -> dict[str, dict[str, Any]]:
    """Collect verified T-046 slot JSONs using independent path/manifest identity (`P1-6`)."""
    spec = EXECUTOR_REGISTRY[executor_slug]
    served_name = str(spec["served_model_name"])
    expected_cal = "none" if arm == "N0" else T045_CALIBRATED_PROFILE_SHA256
    arm_dir = arm.replace("+", "_")
    out: dict[str, dict[str, Any]] = {}
    if not runs_root.is_dir():
        return out
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith(("wire_", "pilot_", "s25_")):
            continue
        slot_base = run_dir / "slots" / executor_slug / arm_dir
        if not slot_base.is_dir():
            continue
        for fp in sorted(slot_base.rglob("*.json")):
            if ".attempt_" in fp.name or ".err_" in fp.name:
                continue
            expected_env = fp.parent.name
            expected_sid = fp.stem
            key = f"{expected_env}::{expected_sid}"
            if key not in allowed_planned_keys:
                raise RuntimeError(f"UNPLANNED_T046_SLOT_PATH ({fp}): {key!r} not in T_gate 868")
            rec = json.loads(fp.read_text(encoding="utf-8"))
            ok, err = validate_slot_record_identity(
                rec,
                expected_slot_id=expected_sid,
                expected_env=expected_env,
                expected_arm=arm,
                expected_executor_slug=executor_slug,
                expected_served_model_name=served_name,
                expected_calibration_sha256=expected_cal,
            )
            if not ok:
                raise RuntimeError(f"T046_SLOT_IDENTITY_INVALID ({fp}): {err}")
            if key in out:
                raise RuntimeError(f"DUPLICATE_T046_SLOT_ACROSS_RUNS: {executor_slug} {arm} {key} ({fp})")
            out[key] = dict(rec)
    return out


def load_verified_4b_historical_run(
    run_dir: Path,
    *,
    expected_arm: str,
    allowed_keys: set[str],
    expected_judge_slug: str | None,
    expected_calibration_sha256: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fail-closed loader for read-only 4B anchor runs (`T-037 N0` & `T-045 Wave 1/2`, `P1-5`)."""
    out: dict[str, dict[str, Any]] = {}
    if not run_dir.is_dir():
        return out
    arm_dir = expected_arm.replace("+", "_")
    candidates: list[Path] = []
    # Support both `slots/<arm>/<env>/<slot>.json` (T-037/T-045) and `slots/qwen3.5-4b/<arm>/<env>/<slot>.json`
    for base in (run_dir / "slots" / arm_dir, run_dir / "slots" / "qwen3.5-4b" / arm_dir):
        if base.is_dir():
            candidates.extend(sorted(base.rglob("*.json")))
    for fp in candidates:
        if ".attempt_" in fp.name or ".err_" in fp.name:
            continue
        exp_env = fp.parent.name
        if expected_arm == "N0" and exp_env == "toolsandbox":
            # T-037 wave0_n0 also contains historical ToolSandbox slots outside T-046's BFCL+ALFWorld 868 scope
            continue
        exp_sid = fp.stem
        key = f"{exp_env}::{exp_sid}"
        if key not in allowed_keys:
            raise RuntimeError(
                f"4B_ANCHOR_PARTITION_VIOLATION ({fp}): {key!r} outside allowed wave partition"
            )
        rec = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(rec, Mapping):
            raise RuntimeError(f"4B_ANCHOR_NOT_OBJECT ({fp})")
        if str(rec.get("slot_id") or "") != exp_sid or str(rec.get("env") or "") != exp_env:
            raise RuntimeError(
                f"4B_ANCHOR_SLOT_MISMATCH ({fp}): got {rec.get('env')!r}::{rec.get('slot_id')!r}"
            )
        if str(rec.get("arm") or "") != expected_arm:
            raise RuntimeError(
                f"4B_ANCHOR_ARM_MISMATCH ({fp}): got {rec.get('arm')!r} != {expected_arm!r}"
            )
        if expected_arm == "N0":
            j_slug = str(rec.get("judge_slug") or "none")
            if j_slug not in ("none", ""):
                raise RuntimeError(f"4B_N0_UNEXPECTED_JUDGE ({fp}): judge_slug={j_slug!r}")
            if int(rec.get("judge_calls_total") or 0) != 0 or int(rec.get("interventions") or 0) != 0:
                raise RuntimeError(f"4B_N0_NONZERO_INTERVENTION ({fp})")
        else:
            if expected_judge_slug and str(rec.get("judge_slug") or "") != expected_judge_slug:
                raise RuntimeError(
                    f"4B_CLEAN_JUDGE_MISMATCH ({fp}): got {rec.get('judge_slug')!r} != {expected_judge_slug!r}"
                )
            if expected_calibration_sha256 and str(rec.get("calibration_sha256") or "") != expected_calibration_sha256:
                raise RuntimeError(
                    f"4B_CLEAN_CALIBRATION_MISMATCH ({fp}): got {rec.get('calibration_sha256')!r}"
                )
        if key in out:
            raise RuntimeError(f"4B_ANCHOR_DUPLICATE_KEY ({fp}): {key!r}")
        out[key] = dict(rec)
    return out


def assert_cohort_complete(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    cohort_name: str,
    allow_partial: bool = False,
) -> dict[str, int]:
    present = sum(1 for k in planned_keys if k in slots)
    missing = len(planned_keys) - present
    if missing > 0 and not allow_partial:
        raise RuntimeError(
            f"INCOMPLETE_COHORT ({cohort_name}): {present}/{len(planned_keys)} present ({missing} missing). "
            "Pass --allow-partial only for interim inspection."
        )
    return {"planned": len(planned_keys), "present": present, "missing": missing}


def summarize_cohort(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    is_newly_executed_t046: bool,
) -> dict[str, Any]:
    n_plan = len(planned_keys)
    n_present = 0
    n_ok = 0
    n_pass = 0
    n_mce = 0
    n_err = 0
    scored_wall: list[float] = []
    scored_steps: list[int] = []
    sum_vllm_req_sec = 0.0
    sum_judge_http_req_sec = 0.0
    sum_judge_server_infer_sec = 0.0
    sum_judge_queue_wait_sec = 0.0
    sum_sandbox_sec = 0.0
    sum_prompt_tok = 0
    sum_comp_tok = 0
    sum_steps_attempted = 0
    sum_interventions = 0
    sum_mt_entered_steps = 0
    sum_mt_probed_steps = 0
    sum_judge_http_calls = 0
    sum_sandbox_probes = 0
    sum_sandbox_err_probes = 0
    sum_sandbox_err_filtered_probes = 0
    sum_sandbox_err_filtered_steps = 0
    sum_v23_skipped = 0
    verified_api_cost = 0.0

    for k in planned_keys:
        rec = slots.get(k)
        if rec is None:
            continue
        n_present += 1
        st = str(rec.get("status") or "")
        if st == "ok" and bool(rec.get("scored")):
            n_ok += 1
            if bool(rec.get("task_success")):
                n_pass += 1
            scored_wall.append(float((rec.get("timing") or {}).get("wall_sec") or 0.0))
            scored_steps.append(int(rec.get("steps") or 0))
        elif st == "model_contract_error":
            n_mce += 1
        else:
            n_err += 1

        tm = rec.get("timing") or {}
        sum_vllm_req_sec += float(tm.get("vllm_sum_req_sec", tm.get("vllm_sec", 0.0)) or 0.0)
        j_req = tm.get("judge_http_req_sec")
        if j_req is None:
            j_req = tm.get("judge_sec", 0.0)
        sum_judge_http_req_sec += float(j_req or 0.0)
        sum_judge_server_infer_sec += float(tm.get("judge_server_infer_sec") or 0.0)
        sum_judge_queue_wait_sec += float(tm.get("judge_queue_wait_sec") or 0.0)
        sum_sandbox_sec += float(tm.get("sandbox_sec") or 0.0)

        tok = rec.get("tokens") or {}
        sum_prompt_tok += int(tok.get("vllm_prompt_tokens") or 0)
        sum_comp_tok += int(tok.get("vllm_completion_tokens") or 0)
        sum_steps_attempted += int(rec.get("steps") or 0)
        sum_interventions += int(rec.get("interventions") or 0)
        sum_judge_http_calls += int(rec.get("judge_http_calls_total") or 0)
        sum_sandbox_probes += int(rec.get("sandbox_probes_total") or 0)
        sum_v23_skipped += int(rec.get("v23_skipped_non_allowed_elites") or 0)

        for tr in rec.get("step_traces") or []:
            has_rc = bool(tr.get("regen_calls"))
            s_probes = list(tr.get("sandbox_probes") or [])
            if has_rc or s_probes:
                sum_mt_entered_steps += 1
            if s_probes:
                sum_mt_probed_steps += 1
                chosen_sig = str(tr.get("chosen_sig") or "")
                err_probes_step = [sp for sp in s_probes if sp.get("had_error")]
                sum_sandbox_err_probes += len(err_probes_step)
                filtered_here = sum(1 for sp in err_probes_step if str(sp.get("action_sig") or "") != chosen_sig)
                sum_sandbox_err_filtered_probes += filtered_here
                chosen_had_err = any(
                    bool(sp.get("had_error")) and str(sp.get("action_sig") or "") == chosen_sig
                    for sp in s_probes
                )
                if err_probes_step and not chosen_had_err:
                    sum_sandbox_err_filtered_steps += 1

        if is_newly_executed_t046:
            c_val = rec.get("external_api_cost_usd")
            if isinstance(c_val, bool) or c_val is None or float(c_val) != 0.0:
                raise RuntimeError(f"NON_ZERO_OR_MISSING_API_COST in T-046 slot {k}: {c_val!r}")
            verified_api_cost += float(c_val)

    ci_lo, ci_hi = a43.clopper_pearson_95(n_pass, n_plan)
    return {
        "n_planned": n_plan,
        "n_present": n_present,
        "n_scored_ok": n_ok,
        "n_pass": n_pass,
        "itt_pass_pct": round(n_pass / max(1, n_plan) * 100.0, 2),
        "ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "n_model_contract_error": n_mce,
        "n_error": n_err,
        "mean_scored_wall_sec": round(sum(scored_wall) / len(scored_wall), 2) if scored_wall else None,
        "mean_scored_steps": round(sum(scored_steps) / len(scored_steps), 2) if scored_steps else None,
        "attempted_totals": {
            "steps": sum_steps_attempted,
            "interventions": sum_interventions,
            "intervention_step_rate_pct": round(sum_interventions / max(1, sum_steps_attempted) * 100.0, 2),
            "microtree_entered_steps": sum_mt_entered_steps,
            "microtree_trigger_step_rate_pct": round(
                sum_mt_entered_steps / max(1, sum_steps_attempted) * 100.0, 2
            ),
            "microtree_probed_steps": sum_mt_probed_steps,
            "microtree_step_rate_pct": round(sum_mt_probed_steps / max(1, sum_steps_attempted) * 100.0, 2),
            "judge_http_calls": sum_judge_http_calls,
            "sandbox_probes": sum_sandbox_probes,
            "sandbox_error_probes": sum_sandbox_err_probes,
            "sandbox_error_probe_rate_pct": round(
                sum_sandbox_err_probes / max(1, sum_sandbox_probes) * 100.0, 2
            ),
            "sandbox_error_candidates_filtered": sum_sandbox_err_filtered_probes,
            "sandbox_error_filter_rate_pct": (
                round(sum_sandbox_err_filtered_probes / sum_sandbox_err_probes * 100.0, 2)
                if sum_sandbox_err_probes > 0
                else None
            ),
            "sandbox_error_filtered_steps": sum_sandbox_err_filtered_steps,
            "v23_skipped_non_allowed_elites": sum_v23_skipped,
            "vllm_prompt_tokens": sum_prompt_tok,
            "vllm_completion_tokens": sum_comp_tok,
            "vllm_sum_req_sec": round(sum_vllm_req_sec, 2),
            "judge_http_req_sec": round(sum_judge_http_req_sec, 2),
            "judge_server_infer_sec": round(sum_judge_server_infer_sec, 2) if is_newly_executed_t046 else None,
            "judge_queue_wait_sec": round(sum_judge_queue_wait_sec, 2) if is_newly_executed_t046 else None,
            "sandbox_sec": round(sum_sandbox_sec, 2),
        },
        "external_api_cost_usd": round(verified_api_cost, 6) if is_newly_executed_t046 else None,
    }


def summarize_full_split(
    slots: Mapping[str, Mapping[str, Any]],
    *,
    bfcl_600: Sequence[str],
    alf_268: Sequence[str],
    bfcl_506: Sequence[str],
    bfcl_372: Sequence[str],
    alf_162: Sequence[str],
    is_newly_executed_t046: bool,
) -> dict[str, Any]:
    all_868 = list(bfcl_600) + list(alf_268)
    subsets = {
        cat: summarize_cohort(
            slots,
            [k for k in bfcl_600 if k.startswith(f"bfcl::{cat}__")],
            is_newly_executed_t046=is_newly_executed_t046,
        )
        for cat in BFCL_CATEGORIES
    }
    return {
        "combined_868": summarize_cohort(slots, all_868, is_newly_executed_t046=is_newly_executed_t046),
        "bfcl_600": summarize_cohort(slots, bfcl_600, is_newly_executed_t046=is_newly_executed_t046),
        "bfcl_subsets": subsets,
        "bfcl_506_zero_task_overlap": summarize_cohort(
            slots, bfcl_506, is_newly_executed_t046=is_newly_executed_t046
        ),
        "bfcl_372_zero_scenario_overlap": summarize_cohort(
            slots, bfcl_372, is_newly_executed_t046=is_newly_executed_t046
        ),
        "alfworld_268": summarize_cohort(slots, alf_268, is_newly_executed_t046=is_newly_executed_t046),
        "alfworld_162_zero_historical_touch": summarize_cohort(
            slots, alf_162, is_newly_executed_t046=is_newly_executed_t046
        ),
    }


def analyze_t046_miss_func_wakeup(
    clean_slots_by_label: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    heldout_tools_by_task_id: Mapping[str, set[str]],
    planned_mf_keys: Sequence[str],
) -> dict[str, Any]:
    """Fail-closed `miss_func 150` wakeup & executed residual-refusal diagnostic (`P1-8`)."""
    if not heldout_tools_by_task_id:
        raise RuntimeError("MISSING_MISS_FUNC_HELDOUT_TOOLS: heldout_tools_by_task_id must be non-empty")

    out_by_label: dict[str, Any] = {}
    for label, slot_map in clean_slots_by_label.items():
        n_planned = len(planned_mf_keys)
        n_present = 0
        n_scored = 0
        n_pass = 0
        n_traced = 0

        unlock_turns_total = 0
        a0_spontaneous_tool = 0
        a0_spontaneous_unlocked_tool = 0
        a0_refusal_dm = 0

        judge_detected_any_tool = 0
        judge_detected_newly_unlocked_tool = 0
        judge_infected_terminal_or_flat = 0

        cand_llm_tool_generated = 0
        cand_zero_arg_synthesized_only = 0
        cand_stayed_text_only = 0

        exec_tool_selected = 0
        exec_unlocked_tool_selected = 0
        exec_residual_text_refusal = 0
        exec_aborted_before_choice = 0

        unlock_first_step_selected_unlocked_tool = 0
        unlock_turn_any_step_selected_unlocked_tool = 0

        for k in planned_mf_keys:
            rec = slot_map.get(k)
            if rec is None:
                continue
            n_present += 1
            if rec.get("status") == "ok" and bool(rec.get("scored")):
                n_scored += 1
                if bool(rec.get("task_success")):
                    n_pass += 1

            traces = list(rec.get("step_traces") or [])
            if not traces:
                continue
            n_traced += 1

            tid = str(rec.get("task_id") or k.split("__", 2)[-1])
            heldout_set = heldout_tools_by_task_id.get(tid)
            if not heldout_set:
                raise RuntimeError(
                    f"MISSING_MISS_FUNC_TASK_ANNOTATION: task_id={tid!r} missing from heldout_tools_by_task_id"
                )

            turns_grouped: list[list[Mapping[str, Any]]] = []
            cur_u: int | None = None
            for tr in traces:
                u_cnt = tr.get("user_turn_count")
                if u_cnt is not None:
                    if cur_u != int(u_cnt):
                        turns_grouped.append([tr])
                        cur_u = int(u_cnt)
                    else:
                        turns_grouped[-1].append(tr)
                else:
                    if not turns_grouped or not a43._extract_step_chosen_tools(turns_grouped[-1][-1]):
                        turns_grouped.append([tr])
                    else:
                        turns_grouped[-1].append(tr)

            seen_tools: set[str] = set()
            for t_idx, t_steps in enumerate(turns_grouped):
                cur_tools = a43._extract_step_menu_tools(t_steps[0])
                if t_idx == 0:
                    seen_tools |= cur_tools
                    continue
                delta_tools = cur_tools - seen_tools
                seen_tools |= cur_tools
                newly_unlocked = delta_tools & set(heldout_set)
                if not newly_unlocked:
                    continue

                unlock_turns_total += 1
                tr0 = t_steps[0]
                chosen0_tools = a43._extract_step_chosen_tools(tr0)
                if chosen0_tools & newly_unlocked:
                    unlock_first_step_selected_unlocked_tool += 1
                if any(bool(a43._extract_step_chosen_tools(st_i) & newly_unlocked) for st_i in t_steps):
                    unlock_turn_any_step_selected_unlocked_tool += 1

                if tr0.get("draft_a0_kind") == "tool_call":
                    a0_spontaneous_tool += 1
                    a0_tools = a43._parse_sig_tools(str(tr0.get("draft_a0_sig") or ""))
                    if tr0.get("draft_a0_tool"):
                        a0_tools.add(str(tr0["draft_a0_tool"]))
                    if a0_tools & newly_unlocked:
                        a0_spontaneous_unlocked_tool += 1
                    continue

                a0_refusal_dm += 1
                ar = tr0.get("action_routing") or {}
                top1 = str(ar.get("top1") or "")
                regime = str(ar.get("regime") or "")
                elites = list(ar.get("active_elites") or ar.get("elites") or [])
                routed_acts = [top1] if regime in ("2-3_force", "2-2_mt_m1_hard_soft") else elites
                routed_tools = [e for e in routed_acts if e not in ("COMPLETE", "ASK", "")]

                if regime == "2-1_pass" or not routed_tools:
                    judge_infected_terminal_or_flat += 1
                else:
                    judge_detected_any_tool += 1
                    if any(e in newly_unlocked for e in routed_tools):
                        judge_detected_newly_unlocked_tool += 1

                    # 1. Candidate generation wakeup (before MT-Judge selection)
                    rcalls = tr0.get("regen_calls") or []
                    llm_gen_tool = False
                    synth_0arg_tool = False
                    for rc in rcalls:
                        sig_s = str(rc.get("sig") or "")
                        is_tool_sig = ('"tool":' in sig_s) or ('"tool_calls":' in sig_s)
                        is_synth = bool(rc.get("synthesized_empty_direct")) or (
                            rc.get("mode") == "empty_param_direct"
                        )
                        if is_tool_sig and not is_synth:
                            llm_gen_tool = True
                        elif is_tool_sig and is_synth:
                            synth_0arg_tool = True
                    if llm_gen_tool:
                        cand_llm_tool_generated += 1
                    elif synth_0arg_tool:
                        cand_zero_arg_synthesized_only += 1
                    else:
                        cand_stayed_text_only += 1

                    # 2. Executed action wakeup vs residual text refusal (exclude aborted steps without chosen_kind, `P1-6`)
                    if tr0.get("chosen_kind") is None:
                        exec_aborted_before_choice += 1
                    elif chosen0_tools:
                        exec_tool_selected += 1
                        if chosen0_tools & newly_unlocked:
                            exec_unlocked_tool_selected += 1
                    else:
                        exec_residual_text_refusal += 1

        exec_denom = judge_detected_any_tool - exec_aborted_before_choice
        out_by_label[label] = {
            "n_miss_func_planned_slots": n_planned,
            "n_miss_func_present_slots": n_present,
            "n_miss_func_scored_slots": n_scored,
            "n_miss_func_traced_slots": n_traced,
            "n_miss_func_pass": n_pass,
            "itt_miss_func_pass_rate": round(n_pass / max(1, n_planned), 4),
            "unlock_turns_total": unlock_turns_total,
            "a0_spontaneous_tool_calls": a0_spontaneous_tool,
            "a0_spontaneous_unlocked_tool_calls": a0_spontaneous_unlocked_tool,
            "a0_refusal_direct_message_steps": a0_refusal_dm,
            "a0_refusal_rate_on_unlock": (
                round(a0_refusal_dm / unlock_turns_total, 4) if unlock_turns_total > 0 else None
            ),
            "when_a0_refused": {
                "judge_detected_any_tool": judge_detected_any_tool,
                "judge_detected_newly_unlocked_tool": judge_detected_newly_unlocked_tool,
                "judge_infected_by_refusal_or_flat": judge_infected_terminal_or_flat,
                "organic_unlocked_detection_rate": (
                    round(judge_detected_newly_unlocked_tool / a0_refusal_dm, 4) if a0_refusal_dm > 0 else None
                ),
                "refusal_infection_rate": (
                    round(judge_infected_terminal_or_flat / a0_refusal_dm, 4) if a0_refusal_dm > 0 else None
                ),
                "candidate_llm_tool_generated": cand_llm_tool_generated,
                "candidate_zero_arg_synthesized_only": cand_zero_arg_synthesized_only,
                "candidate_stayed_text_only": cand_stayed_text_only,
                "candidate_llm_wakeup_rate_given_tool_guidance": (
                    round(cand_llm_tool_generated / judge_detected_any_tool, 4)
                    if judge_detected_any_tool > 0
                    else None
                ),
                "aborted_before_execution_given_tool_guidance": exec_aborted_before_choice,
                "executed_action_denominator_given_tool_guidance": exec_denom,
                "executed_tool_selected_given_tool_guidance": exec_tool_selected,
                "executed_unlocked_tool_selected_given_tool_guidance": exec_unlocked_tool_selected,
                "executed_residual_text_refusal_given_tool_guidance": exec_residual_text_refusal,
                "executed_residual_text_refusal_rate_given_tool_guidance": (
                    round(exec_residual_text_refusal / exec_denom, 4)
                    if exec_denom > 0
                    else None
                ),
            },
            "unlock_first_step_selected_unlocked_tool": unlock_first_step_selected_unlocked_tool,
            "unlock_turn_any_step_selected_unlocked_tool": unlock_turn_any_step_selected_unlocked_tool,
        }
    return out_by_label


def analyze_t046(
    *,
    t046_runs_root: Path,
    t045_wave1_dir: Path,
    t045_wave2_dir: Path,
    t037_n0_dir: Path,
    allow_partial: bool = False,
    heldout_tools_override: Mapping[str, set[str]] | None = None,
    t023_ref_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    frozen_hashes = verify_frozen_assets()
    tg = load_tgate_manifest()
    bfcl_entries = list(tg["environments"]["bfcl"]["slots"])
    alf_entries = list(tg["environments"]["alfworld"]["slots"])

    bfcl_600 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries]
    bfcl_506 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries if s.get("in_bfcl_506")]
    bfcl_372 = [f"bfcl::{s['slot_id']}" for s in bfcl_entries if s.get("in_bfcl_372")]
    alf_268 = [f"alfworld::{s['slot_id']}" for s in alf_entries]
    alf_162 = [f"alfworld::{s['slot_id']}" for s in alf_entries if s.get("in_zero_historical_touch_81")]
    all_868 = bfcl_600 + alf_268
    all_868_set = set(all_868)
    bfcl_600_set = set(bfcl_600)
    alf_268_set = set(alf_268)
    mf_150 = [k for k in bfcl_600 if k.startswith("bfcl::multi_turn_miss_func__")]

    completeness: dict[str, Any] = {}
    slots_by_tier_arm: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for tier in NEW_EXECUTOR_TIERS:
        for arm in ("N0", "U-Prog-Clean-NoE3"):
            s_map = load_t046_tier_arm_slots(
                t046_runs_root, executor_slug=tier, arm=arm, allowed_planned_keys=all_868_set
            )
            completeness[f"{tier}::{arm}"] = assert_cohort_complete(
                s_map, all_868, cohort_name=f"{tier}::{arm}", allow_partial=allow_partial
            )
            slots_by_tier_arm[(tier, arm)] = s_map

    # Strictly verified read-only 4B anchors (`P1-5`)
    ref_4b_n0 = load_verified_4b_historical_run(
        t037_n0_dir,
        expected_arm="N0",
        allowed_keys=all_868_set,
        expected_judge_slug=None,
    )
    completeness["qwen3.5-4b::N0_reused_T037"] = assert_cohort_complete(
        ref_4b_n0, all_868, cohort_name="qwen3.5-4b::N0_reused_T037", allow_partial=allow_partial
    )
    if len(ref_4b_n0) == len(all_868):
        n0_4b_passes = sum(
            1 for k in all_868 if ref_4b_n0[k].get("status") == "ok" and bool(ref_4b_n0[k].get("scored")) and bool(ref_4b_n0[k].get("task_success"))
        )
        if n0_4b_passes != FROZEN_T037_4B_N0_PASS_COUNT:
            raise RuntimeError(
                f"4B_N0_ANCHOR_PASS_MISMATCH: expected {FROZEN_T037_4B_N0_PASS_COUNT}/868, got {n0_4b_passes}/868"
            )

    ref_4b_noe3_bfcl = load_verified_4b_historical_run(
        t045_wave1_dir,
        expected_arm="U-Prog-Clean-NoE3",
        allowed_keys=bfcl_600_set,
        expected_judge_slug=FROZEN_JUDGE_SLUG,
        expected_calibration_sha256=T045_CALIBRATED_PROFILE_SHA256,
    )
    ref_4b_noe3_alf = load_verified_4b_historical_run(
        t045_wave2_dir,
        expected_arm="U-Prog-Clean-NoE3",
        allowed_keys=alf_268_set,
        expected_judge_slug=FROZEN_JUDGE_SLUG,
        expected_calibration_sha256=T045_CALIBRATED_PROFILE_SHA256,
    )
    completeness["qwen3.5-4b::U-Prog-Clean-NoE3_wave1_bfcl600"] = assert_cohort_complete(
        ref_4b_noe3_bfcl, bfcl_600, cohort_name="qwen3.5-4b::U-Prog-Clean-NoE3_wave1_bfcl600", allow_partial=allow_partial
    )
    completeness["qwen3.5-4b::U-Prog-Clean-NoE3_wave2_alf268"] = assert_cohort_complete(
        ref_4b_noe3_alf, alf_268, cohort_name="qwen3.5-4b::U-Prog-Clean-NoE3_wave2_alf268", allow_partial=allow_partial
    )
    overlap_w1_w2 = set(ref_4b_noe3_bfcl.keys()) & set(ref_4b_noe3_alf.keys())
    if overlap_w1_w2:
        raise RuntimeError(f"4B_CLEAN_WAVE_OVERLAP: {sorted(overlap_w1_w2)}")
    ref_4b_noe3 = {**ref_4b_noe3_bfcl, **ref_4b_noe3_alf}
    completeness["qwen3.5-4b::U-Prog-Clean-NoE3_reused_T045"] = assert_cohort_complete(
        ref_4b_noe3, all_868, cohort_name="qwen3.5-4b::U-Prog-Clean-NoE3_reused_T045", allow_partial=allow_partial
    )
    slots_by_tier_arm[("qwen3.5-4b", "N0")] = ref_4b_n0
    slots_by_tier_arm[("qwen3.5-4b", "U-Prog-Clean-NoE3")] = ref_4b_noe3

    tier_summaries: dict[str, Any] = {}
    within_tier_contrasts: dict[str, dict[str, Any]] = {}
    raw_p_comb_cluster: dict[str, float] = {}
    raw_p_comb_mcnemar: dict[str, float] = {}
    raw_p_bfcl_cluster: dict[str, float] = {}
    raw_p_alf_cluster: dict[str, float] = {}

    for tier in EXECUTOR_TIER_ORDER:
        is_new = tier in NEW_EXECUTOR_TIERS
        n0_map = slots_by_tier_arm[(tier, "N0")]
        cl_map = slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")]
        tier_summaries[tier] = {
            "executor_spec": dict(EXECUTOR_REGISTRY[tier]),
            "N0": summarize_full_split(
                n0_map,
                bfcl_600=bfcl_600,
                alf_268=alf_268,
                bfcl_506=bfcl_506,
                bfcl_372=bfcl_372,
                alf_162=alf_162,
                is_newly_executed_t046=is_new,
            ),
            "U-Prog-Clean-NoE3": summarize_full_split(
                cl_map,
                bfcl_600=bfcl_600,
                alf_268=alf_268,
                bfcl_506=bfcl_506,
                bfcl_372=bfcl_372,
                alf_162=alf_162,
                is_newly_executed_t046=is_new,
            ),
        }
        c_comb = compute_paired_itt_t046(cl_map, n0_map, all_868)
        c_bfcl = compute_paired_itt_t046(cl_map, n0_map, bfcl_600)
        c_alf = compute_paired_itt_t046(cl_map, n0_map, alf_268)
        c_mf = compute_paired_itt_t046(cl_map, n0_map, mf_150)
        within_tier_contrasts[tier] = {
            "combined_868": c_comb,
            "bfcl_600": c_bfcl,
            "alfworld_268": c_alf,
            "bfcl_miss_func_150": c_mf,
            "bfcl_subsets": {
                cat: compute_paired_itt_t046(
                    cl_map, n0_map, [k for k in bfcl_600 if k.startswith(f"bfcl::{cat}__")]
                )
                for cat in BFCL_CATEGORIES
            },
        }
        raw_p_comb_cluster[tier] = float(c_comb["cluster_sign_flip_p"])
        raw_p_comb_mcnemar[tier] = float(c_comb["mcnemar_p_two_sided"])
        raw_p_bfcl_cluster[tier] = float(c_bfcl["cluster_sign_flip_p"])
        raw_p_alf_cluster[tier] = float(c_alf["cluster_sign_flip_p"])

    holm_6tier = {
        "combined_868_cluster_holm_p": holm_bonferroni(raw_p_comb_cluster),
        "combined_868_mcnemar_holm_p": holm_bonferroni(raw_p_comb_mcnemar),
        "bfcl_600_cluster_holm_p": holm_bonferroni(raw_p_bfcl_cluster),
        "alfworld_268_cluster_holm_p": holm_bonferroni(raw_p_alf_cluster),
    }
    for tier in EXECUTOR_TIER_ORDER:
        within_tier_contrasts[tier]["combined_868"]["holm_6tier_cluster_p"] = holm_6tier[
            "combined_868_cluster_holm_p"
        ][tier]
        within_tier_contrasts[tier]["combined_868"]["holm_6tier_mcnemar_p"] = holm_6tier[
            "combined_868_mcnemar_holm_p"
        ][tier]
        within_tier_contrasts[tier]["bfcl_600"]["holm_6tier_cluster_p"] = holm_6tier[
            "bfcl_600_cluster_holm_p"
        ][tier]
        within_tier_contrasts[tier]["alfworld_268"]["holm_6tier_cluster_p"] = holm_6tier[
            "alfworld_268_cluster_holm_p"
        ][tier]

    adjacent_n0_ladder: dict[str, Any] = {}
    ladder_pairs = [
        ("qwen3.5-2b", "qwen3.5-0.8b"),
        ("qwen3.5-4b", "qwen3.5-2b"),
        ("qwen3.5-9b", "qwen3.5-4b"),
        ("qwen3.5-35b-a3b-awq", "qwen3.5-9b"),
        ("qwen3.5-27b-awq", "qwen3.5-9b"),
        ("qwen3.5-27b-awq", "qwen3.5-35b-a3b-awq"),
    ]
    for hi_t, lo_t in ladder_pairs:
        adjacent_n0_ladder[f"{hi_t}::N0_minus_{lo_t}::N0"] = {
            "combined_868": compute_paired_itt_t046(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], all_868
            ),
            "bfcl_600": compute_paired_itt_t046(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], bfcl_600
            ),
            "alfworld_268": compute_paired_itt_t046(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], alf_268
            ),
        }

    # Complete upper-triangle (all 15 ordered cross-tier pairs: smaller Clean-NoE3 vs larger N0, `P2-3`)
    cross_tier_leapfrog: dict[str, Any] = {}
    for i in range(len(EXECUTOR_TIER_ORDER)):
        for j in range(i + 1, len(EXECUTOR_TIER_ORDER)):
            sm_t = EXECUTOR_TIER_ORDER[i]
            lg_t = EXECUTOR_TIER_ORDER[j]
            cross_tier_leapfrog[f"{sm_t}::CleanNoE3_minus_{lg_t}::N0"] = {
                "combined_868": compute_paired_itt_t046(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    all_868,
                ),
                "bfcl_600": compute_paired_itt_t046(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    bfcl_600,
                ),
                "alfworld_268": compute_paired_itt_t046(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    alf_268,
                ),
            }

    # Fail-closed T-023 BFCL 600 SC(K=5) & ER reference + head-to-head contrasts (`P2-3`)
    t023_ref = dict(t023_ref_override) if t023_ref_override is not None else load_verified_t023_reference()
    t023_head_to_head: dict[str, Any] = {}
    for tier in EXECUTOR_TIER_ORDER:
        cl_bfcl_present = tier_summaries[tier]["U-Prog-Clean-NoE3"]["bfcl_600"]["n_present"]
        cl_bfcl_pass = tier_summaries[tier]["U-Prog-Clean-NoE3"]["bfcl_600"]["n_pass"]
        cl_bfcl_pct = tier_summaries[tier]["U-Prog-Clean-NoE3"]["bfcl_600"]["itt_pass_pct"]
        n0_bfcl_pass = tier_summaries[tier]["N0"]["bfcl_600"]["n_pass"]
        n0_bfcl_pct = tier_summaries[tier]["N0"]["bfcl_600"]["itt_pass_pct"]
        ref_t = t023_ref["by_tier"][tier]
        sc_pass = int(ref_t["SC"]["passed"])
        er_pass = int(ref_t["ER"]["passed"])
        t23_n0_pass = int(ref_t["N0"]["passed"])
        t023_head_to_head[tier] = {
            "t046_bfcl600_present": cl_bfcl_present,
            "t046_profile_n_n0_pass": n0_bfcl_pass,
            "t046_profile_n_n0_pct": n0_bfcl_pct,
            "t046_clean_noe3_pass": cl_bfcl_pass,
            "t046_clean_noe3_pct": cl_bfcl_pct,
            "t023_n0_pass": t23_n0_pass,
            "t023_sc5_pass": sc_pass,
            "t023_sc5_pct": float(ref_t["SC"]["itt_pass_pct"]),
            "t023_er_pass": er_pass,
            "t023_er_pct": float(ref_t["ER"]["itt_pass_pct"]),
            "clean_noe3_minus_t023_sc5_slots": (cl_bfcl_pass - sc_pass) if cl_bfcl_present == 600 else None,
            "clean_noe3_minus_t023_sc5_pp": (
                round((cl_bfcl_pass - sc_pass) / 600.0 * 100.0, 2) if cl_bfcl_present == 600 else None
            ),
            "clean_noe3_minus_t023_er_slots": (cl_bfcl_pass - er_pass) if cl_bfcl_present == 600 else None,
            "clean_noe3_minus_t023_er_pp": (
                round((cl_bfcl_pass - er_pass) / 600.0 * 100.0, 2) if cl_bfcl_present == 600 else None
            ),
        }

    ref_contrasts: dict[str, Any] = {}
    think_dir = T043_RUNS / "stage0_tgate_868_main"
    jev_dir = T043_RUNS / "stage2_tgate_1468_main"
    if think_dir.is_dir():
        ref_think = a43._load_arm_slots_from_run(think_dir, "B4-Think-T1")
        if len(ref_think) == len(all_868):
            for tier in EXECUTOR_TIER_ORDER:
                ref_contrasts[f"{tier}::CleanNoE3_minus_4B_Thinking_T1"] = compute_paired_itt_t046(
                    slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")], ref_think, all_868
                )
    if jev_dir.is_dir():
        ref_jev = a43._load_arm_slots_from_run(jev_dir, "U-Prog-Clean-NoE3")
        if len(ref_jev) == len(all_868):
            for tier in EXECUTOR_TIER_ORDER:
                ref_contrasts[f"{tier}::Clef_CleanNoE3_minus_4B_Jev_CleanNoE3"] = compute_paired_itt_t046(
                    slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")], ref_jev, all_868
                )

    eff_heldout = (
        dict(heldout_tools_override)
        if heldout_tools_override is not None
        else load_verified_miss_func_heldout_tools()
    )
    mf_clean_map = {
        f"{tier}::U-Prog-Clean-NoE3": slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")]
        for tier in EXECUTOR_TIER_ORDER
        if slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")]
    }
    mf_wakeup = analyze_t046_miss_func_wakeup(
        mf_clean_map,
        heldout_tools_by_task_id=eff_heldout,
        planned_mf_keys=mf_150,
    )

    return {
        "schema_version": "t046-scaling-analysis-v2",
        "task_id": "T-046",
        "judge_slug": FROZEN_JUDGE_SLUG,
        "calibration_sha256": T045_CALIBRATED_PROFILE_SHA256,
        "allow_partial": bool(allow_partial),
        "newly_executed_t046_external_api_cost_usd": 0.0,
        "frozen_hashes": frozen_hashes,
        "cohort_completeness": completeness,
        "tier_summaries": tier_summaries,
        "within_tier_clean_vs_n0": within_tier_contrasts,
        "holm_bonferroni_6tier": holm_6tier,
        "adjacent_n0_scaling_ladder": adjacent_n0_ladder,
        "cross_tier_leapfrog_contrasts": cross_tier_leapfrog,
        "historical_t023_bfcl600_sc_er_reference": {
            **t023_ref,
            "head_to_head_by_tier": t023_head_to_head,
        },
        "reference_anchor_contrasts": ref_contrasts,
        "miss_func_150_wakeup_by_tier": mf_wakeup,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-046 6-Tier Executor Scaling Results")
    ap.add_argument("--t046-runs-root", type=Path, default=DEFAULT_T046_RUNS)
    ap.add_argument("--t045-wave1-dir", type=Path, default=T045_RUNS / "wave1_tgate_bfcl_noe3_main")
    ap.add_argument("--t045-wave2-dir", type=Path, default=T045_RUNS / "wave2_tgate_alf_noe3_main")
    ap.add_argument("--t037-n0-dir", type=Path, default=T037_RUNS / "wave0_n0")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=WORKTREE_ROOT / "outputs/reports/2026-11-29-t046-executor-scaling-clef27b/t046_scaling_summary.json",
    )
    args = ap.parse_args()

    summary = analyze_t046(
        t046_runs_root=args.t046_runs_root,
        t045_wave1_dir=args.t045_wave1_dir,
        t045_wave2_dir=args.t045_wave2_dir,
        t037_n0_dir=args.t037_n0_dir,
        allow_partial=args.allow_partial,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[T046-ANALYZE] Wrote {args.out_json} (allow_partial={args.allow_partial})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
