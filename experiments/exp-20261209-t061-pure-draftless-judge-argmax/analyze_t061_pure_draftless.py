#!/usr/bin/env python3
"""Paired BFCL 600 analysis for T-061 (Pure Draftless Judge-Argmax -> Constrained Frozen 4B).

Reuses frozen T-054 deterministic 10-leaf replay (with T-055 per-scenario clean resets),
frozen T-059 deterministic 4-state prefix salvageability (D-Q2, SE=0.00%) + 55-cohort C-SOLV,
325-task cluster sign-flip permutation tests (20,000 perms, seed=20261130), and exact 8dp Jev WAL reconciliation.
"""

from __future__ import annotations
import os

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
REPORTS = WORKTREE_ROOT / "outputs/reports"
T057_DIR = EXP_DIR.parent / "exp-20261204-t057-m04v23-component-ablation"
sys.path[:0] = [
    str(EXP_DIR),
    str(T057_DIR),
    str(EXP_DIR.parent / "exp-20261129-t047-executor-scaling-jev"),
    str(EXP_DIR.parent / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"),
    str(REPORTS / "2026-12-02-t054-clean-track-b-bfcl"),
    str(REPORTS / "2026-12-03-t055-multiscale-clean-track-b"),
    str(REPORTS / "2026-12-06-t059-unified-theory-empirics-reconciliation"),
]

from analyze_t047_scaling import (  # type: ignore  # noqa: E402
    _strict_slot_outcome,
    cluster_clopper_pearson_95,
    load_verified_miss_func_heldout_tools,
)
from analyze_t051_full6_ablation import _extract_step_tool_names, compute_paired_contrast  # type: ignore  # noqa: E402
import analyze_t054_clean_track_b as t054  # type: ignore  # noqa: E402
import analyze_t055_multiscale_clean_track_b as t055  # type: ignore  # noqa: E402
import analyze_t057_component_ablation as t057  # type: ignore  # noqa: E402
import analyze_t059_unified_reconciliation as t059  # type: ignore  # noqa: E402
from t061_frozen_guard import (  # noqa: E402
    REPORT_DIR,
    T061_ARM_SPECS,
    build_ledger_slot_id,
    load_tgate_bfcl_manifest,
    verify_frozen_assets,
)

SSD_EXPERIMENTS = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"
T043 = "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T045 = "exp-20261128-t045-m04v2-clean-clef27b"
T057_EXP = "exp-20261204-t057-m04v23-component-ablation"
EXECUTOR = "qwen3.5-4b"
TERMINAL = {"ok", "model_contract_error", "unknown_hold"}
DQ2_STATES = (
    "S_EXEC_CLEAN",
    "S_EXEC_PRIOR_RECONCILABLE_WRITE",
    "U_DOOMED_IRREVERSIBLE",
    "S_ABSTAIN_HOLDOUT",
)

FROZEN_ANCHORS: dict[str, tuple[str, str, int]] = {
    "N0": ("exp-20261126-t037-m04-tgate-confirm", "wave0_n0/slots/N0", 215),
    "B4-Think-T1": (T043, "stage0_tgate_868_main/slots/B4-Think-T1", 281),
    "4B-Bo4-Sandbox": (T057_EXP, f"tgate_5090_4b_bo4_sandbox_main/slots/{EXECUTOR}/4B-Bo4-Sandbox", 263),
    "Jev-Clean-NoMT": (T057_EXP, f"tgate_5090_jev_clean_nomt_main/slots/{EXECUTOR}/Jev-Clean-NoMT", 315),
    "Jev-Clean-MT-NoSandbox": (T057_EXP, f"tgate_5090_jev_clean_mt_nosandbox_main/slots/{EXECUTOR}/Jev-Clean-MT-NoSandbox", 334),
    "Jev-v2.3-ArgmaxNoCliff": (T057_EXP, f"tgate_5090_jev_v2p3_argmaxnocliff_main/slots/{EXECUTOR}/Jev-v2.3-ArgmaxNoCliff", 340),
    "Jev-Clean-NoE3": (T043, "stage2_tgate_1468_main/slots/U-Prog-Clean-NoE3", 334),
    "Jev-Clean-Full": (T043, "stage2_tgate_1468_main/slots/U-Prog-Clean-Full", 333),
    "Clef-Clean-NoMT": (T057_EXP, f"tgate_colab_clef_clean_nomt_main/slots/{EXECUTOR}/Clef-Clean-NoMT", 301),
    "Clef-Clean-MT-NoSandbox": (T057_EXP, f"tgate_colab_clef_clean_mt_nosandbox_main/slots/{EXECUTOR}/Clef-Clean-MT-NoSandbox", 309),
    "Clef-v2.3-ArgmaxNoCliff": (T057_EXP, f"tgate_colab_clef_v2p3_argmaxnocliff_main/slots/{EXECUTOR}/Clef-v2.3-ArgmaxNoCliff", 301),
    "Clef-Clean-NoE3": (T045, "wave1_tgate_bfcl_noe3_main/slots/U-Prog-Clean-NoE3", 313),
    "Clef-Clean-Full": (T045, "wave3_tgate_bfcl_full_main/slots/U-Prog-Clean-Full", 314),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _short_leaf(name: str) -> str:
    return name if name == "E0_UNSCORED" else name.split("_", 1)[0]


def cohort_directories(runs_root: Path, planned: Mapping[str, Any]) -> dict[str, Path]:
    dirs: dict[str, Path] = {}
    for arm, (exp_name, run_arm, _) in FROZEN_ANCHORS.items():
        dirs[arm] = SSD_EXPERIMENTS / exp_name / "artifacts/runs" / run_arm / "bfcl"
    for arm in T061_ARM_SPECS:
        slug = arm.lower().replace(".", "p").replace("-", "_")
        lane = T061_ARM_SPECS[arm]["lane"]
        dirs[arm] = runs_root / f"tgate_{lane}_{slug}_main/slots/{EXECUTOR}/{arm}/bfcl"
    expected = set(planned)
    for arm, directory in dirs.items():
        _require(directory.is_dir(), f"{arm}: missing directory {directory}")
        files = [p for p in directory.glob("*.json") if not p.name.endswith(".attempt.json")]
        keys = {f"bfcl::{p.stem}" for p in files}
        _require(len(keys) == len(files), f"{arm}: duplicate slot")
        _require(keys == expected, f"{arm}: slot count {len(keys)} differs from BFCL 600 manifest")
    return dirs


def load_cohort(arm: str, directory: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith(".attempt.json"):
            continue
        rec = json.loads(path.read_bytes())
        _require(rec["slot_id"] == path.stem, f"Slot ID mismatch: {path}")
        if arm in T061_ARM_SPECS:
            _require(rec["arm"] == arm, f"Arm mismatch: {path}")
            _require(rec["status"] in TERMINAL, f"Non-terminal status in {path}: {rec['status']}")
        records[f"bfcl::{path.stem}"] = rec
    if arm in FROZEN_ANCHORS:
        expected = FROZEN_ANCHORS[arm][2]
        successes = sum(rec["task_success"] is True for rec in records.values())
        _require(successes == expected, f"{arm}: {successes} != expected {expected}")
    return records


def dissect_miss_func_150_draftless(
    slots: Mapping[str, Mapping[str, Any]],
    mf_keys: Sequence[str],
    heldout_by_task: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Draftless miss_func unlock-turn dissection (0 draft_a0 executed; never mislabels None as refusal)."""
    scored_slots = 0
    unlock_turns = 0
    exam1_hit_new = 0
    exam1_terminal_contagion = 0
    chosen_tool_turns = 0
    chosen_new_turns = 0
    unlock_any_step_hit_new = 0
    itt_pass = 0
    for k in mf_keys:
        rec = slots[k]
        if _strict_slot_outcome(rec)[0]:
            itt_pass += 1
        if rec.get("status") != "ok" or not rec.get("scored"):
            continue
        scored_slots += 1
        tid = str(rec.get("task_id") or k.split("__")[-1])
        target_new = heldout_by_task.get(tid, set())
        prev_allowed: set[str] | None = None
        in_unlock = False
        unlock_u = -1
        turn_new: set[str] = set()
        turn_hit = False
        for tr in rec.get("step_traces") or []:
            cur_u = int(tr.get("user_turn_count") or 0)
            allowed = set(tr.get("allowed_actions") or [])
            newly_added = (allowed - prev_allowed) & target_new if prev_allowed is not None else set()
            prev_allowed = allowed
            if in_unlock and cur_u != unlock_u:
                if turn_hit:
                    unlock_any_step_hit_new += 1
                in_unlock = False
                turn_new = set()
                turn_hit = False
            if newly_added:
                if in_unlock and turn_hit:
                    unlock_any_step_hit_new += 1
                in_unlock = True
                unlock_u = cur_u
                turn_new = set(newly_added)
                turn_hit = False
                unlock_turns += 1
                top1 = str((tr.get("action_routing") or {}).get("top1_act") or "")
                if top1 in turn_new:
                    exam1_hit_new += 1
                elif top1 in ("COMPLETE", "ASK"):
                    exam1_terminal_contagion += 1
                if tr.get("chosen_kind") == "tool_call":
                    chosen_tool_turns += 1
                    chosen_tools = _extract_step_tool_names(tr.get("chosen_sig"), tr.get("chosen_tool"))
                    if chosen_tools & turn_new:
                        chosen_new_turns += 1
            if in_unlock and tr.get("chosen_kind") == "tool_call":
                chosen_tools = _extract_step_tool_names(tr.get("chosen_sig"), tr.get("chosen_tool"))
                if chosen_tools & turn_new:
                    turn_hit = True
        if in_unlock and turn_hit:
            unlock_any_step_hit_new += 1
    return {
        "n_planned": len(mf_keys),
        "itt_pass": itt_pass,
        "itt_pass_pct": round(100.0 * itt_pass / max(1, len(mf_keys)), 2),
        "scored_slots": scored_slots,
        "draft_a0_executed_turns": 0,
        "unlock_turns": unlock_turns,
        "exam1_top1_hit_new": exam1_hit_new,
        "exam1_top1_hit_new_pct": round(100.0 * exam1_hit_new / max(1, unlock_turns), 2),
        "exam1_top1_terminal_contagion": exam1_terminal_contagion,
        "chosen_tool_at_unlock_first_step": chosen_tool_turns,
        "chosen_new_at_unlock_first_step": chosen_new_turns,
        "unlock_turn_any_step_hit_new": unlock_any_step_hit_new,
        "unlock_turn_any_step_hit_new_pct": round(100.0 * unlock_any_step_hit_new / max(1, unlock_turns), 2),
    }


def pure_draftless_process_metrics(
    arm: str,
    records: Mapping[str, Mapping[str, Any]],
    mf_keys: Sequence[str],
    heldout: Mapping[str, set[str]],
) -> dict[str, Any]:
    steps = interventions = draft_a0_calls = mt_calls = probes = action_http = vllm_calls = 0
    guided = compliant = temp_order_mismatches = 0
    exec_modes = Counter()
    route_paths = Counter()
    infer_ms = wall = 0.0
    cost = Decimal(0)
    for rec in records.values():
        steps += int(rec.get("steps") or 0)
        interventions += int(rec.get("interventions") or 0)
        draft_a0_calls += int(rec.get("draft_a0_calls_total") or 0)
        vllm_calls += int(rec.get("vllm_calls_total") or 0)
        wall += float(rec["timing"]["wall_sec"])
        if arm.startswith("Jev-"):
            cost += Decimal(rec["external_api_cost_usd_str"])
        for tr in rec.get("step_traces") or []:
            _require(int(tr.get("draft_a0_calls") or 0) == 0 and tr.get("draft_a0_kind") is None, f"{arm}: draft_a0 leak")
            sbx = tr.get("sandbox_probes") or []
            _require(len(sbx) == 0, f"{arm}: non-zero sandbox probe")
            probes += len(sbx)
            exec_modes[str(tr.get("execution_mode") or "unknown")] += 1
            route_paths[str(tr.get("route_path") or "unknown")] += 1
            rt = tr.get("action_routing") or {}
            if rt.get("temp_monotone_order_identical") is False:
                temp_order_mismatches += 1
            for jc in tr.get("judge_calls") or []:
                if jc.get("level") == "mt_judge":
                    mt_calls += 1
                elif jc.get("level") == "action" and int(jc.get("batched_call_index") or 0) == 0:
                    action_http += 1
                    if arm.startswith("Clef-"):
                        infer_ms += float(jc.get("server_infer_ms") or 0.0)
            for rc in tr.get("regen_calls") or []:
                hit = t057.guided_tool_result(rc)
                if hit is not None:
                    guided += 1
                    compliant += int(hit)
    _require(draft_a0_calls == 0 and mt_calls == 0 and probes == 0, f"{arm}: pure-draftless invariant breached")
    n = len(records)
    return {
        "steps_total": steps,
        "steps_mean": steps / n,
        "intervened_steps_rate": interventions / max(1, steps),
        "draft_a0_calls_total": draft_a0_calls,
        "action_judge_http_calls_mean": action_http / n,
        "mt_judge_http_calls_mean": mt_calls / n,
        "sandbox_probes_mean": probes / n,
        "vllm_calls_mean": vllm_calls / n,
        "guided_tool_calls": guided,
        "guided_tool_compliance_rate": compliant / guided if guided else None,
        "temp_monotone_order_mismatches": temp_order_mismatches,
        "execution_mode_counts": dict(exec_modes),
        "execution_mode_rates": {k: v / max(1, steps) for k, v in exec_modes.items()},
        "route_path_counts": dict(route_paths),
        "miss_func_dissection": dissect_miss_func_150_draftless(records, mf_keys, heldout),
        "wall_sec_mean": wall / n,
        "external_api_cost_usd_total": f"{cost:.8f}",
        "clef_server_infer_sec_total": infer_ms / 1000.0,
    }


def _replay_dq2_job(job: tuple[str, Path]) -> tuple[str, str, dict[str, Any], str | None]:
    arm, path = job
    raw = json.loads(path.read_bytes())
    rec = t059.classify_prefix_salvageability(raw, path.stem, t055._WORKER_ENV, uid_prefix=f"t061_{arm}_{path.stem}")
    cause = None if rec["scored"] else t055._classify_e0_runtime_cause(raw)
    return arm, path.stem, rec, cause


def contrast_pairs() -> dict[str, dict[str, tuple[str, str]]]:
    pairs: dict[str, dict[str, tuple[str, str]]] = {}
    for family in ("Jev", "Clef"):
        pure = f"{family}-Pure-Draftless-Top1"
        nomt = f"{family}-Clean-NoMT"
        static = f"{family}-Clean-MT-NoSandbox"
        argmax = f"{family}-v2.3-ArgmaxNoCliff"
        noe3 = f"{family}-Clean-NoE3"
        pairs[f"{family}_pure_vs_baselines"] = {
            "pure_vs_n0": (pure, "N0"),
            "pure_vs_clean_nomt": (pure, nomt),
            "pure_vs_clean_mt_nosandbox": (pure, static),
            "pure_vs_argmax_nocliff": (pure, argmax),
            "pure_vs_clean_noe3": (pure, noe3),
            "pure_vs_b4_think_t1": (pure, "B4-Think-T1"),
            "pure_vs_bo4_sandbox": (pure, "4B-Bo4-Sandbox"),
        }
        pairs[f"{family}_pure_telescope"] = {
            "hop1_pure_vs_n0": (pure, "N0"),
            "hop2_nomt_vs_pure": (nomt, pure),
            "hop3_mt_nosandbox_vs_nomt": (static, nomt),
            "hop4_noe3_vs_mt_nosandbox": (noe3, static),
            "total_noe3_vs_n0": (noe3, "N0"),
            "direct_argmax_mt_vs_pure": (argmax, pure),
            "total_argmax_vs_n0": (argmax, "N0"),
        }
    pairs["cross_judge"] = {
        "jev_pure_vs_clef_pure": ("Jev-Pure-Draftless-Top1", "Clef-Pure-Draftless-Top1"),
    }
    return pairs


def verify_telescopes(
    contrasts: Mapping[str, tuple[str, str]],
    outcomes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    keys: Sequence[str],
) -> dict[str, int]:
    def delta(pair: tuple[str, str], k: str) -> int:
        a, b = pair
        return int(_strict_slot_outcome(outcomes[a][k])[0]) - int(_strict_slot_outcome(outcomes[b][k])[0])

    main_hops = ("hop1_pure_vs_n0", "hop2_nomt_vs_pure", "hop3_mt_nosandbox_vs_nomt", "hop4_noe3_vs_mt_nosandbox")
    m1 = sum(delta(contrasts["total_noe3_vs_n0"], k) != sum(delta(contrasts[h], k) for h in main_hops) for k in keys)
    argmax_hops = ("hop1_pure_vs_n0", "direct_argmax_mt_vs_pure")
    m2 = sum(delta(contrasts["total_argmax_vs_n0"], k) != sum(delta(contrasts[h], k) for h in argmax_hops) for k in keys)
    _require(m1 == 0 and m2 == 0, f"telescopic_slot_mismatches: main={m1}, argmax={m2}")
    return {"main_4hop_mismatches": m1, "argmax_2hop_mismatches": m2}


def build_c_solv_55(
    t061_dirs: Mapping[str, Path],
    planned_bare_keys: Sequence[str],
) -> dict[str, Any]:
    ref59_dirs = {
        c: t055.SSD_EXP_ROOT / rel for c, _, _, rel in t055.COHORT_SPECS
    }
    # Add T-057 11 new arms + B4-Think-T1 (matching T-059's exact 53 cohorts)
    t057_runs = SSD_EXPERIMENTS / T057_EXP / "artifacts/runs"
    for arm, spec in t057.T057_ARM_SPECS.items():
        slug = arm.lower().replace(".", "p").replace("-", "_")
        lane = spec["lane"]
        ref59_dirs[arm] = t057_runs / f"tgate_{lane}_{slug}_main/slots/{EXECUTOR}/{arm}/bfcl"
    ref59_dirs["B4-Think-T1"] = SSD_EXPERIMENTS / T043 / "artifacts/runs/stage0_tgate_868_main/slots/B4-Think-T1/bfcl"
    _require(len(ref59_dirs) == len({p.resolve() for p in ref59_dirs.values()}) == 53, "Base 53 C-SOLV cohorts mismatch")
    all_dirs = dict(ref59_dirs)
    for arm in T061_ARM_SPECS:
        all_dirs[arm] = t061_dirs[arm]
    _require(len(all_dirs) == len({p.resolve() for p in all_dirs.values()}) == 55, "55 C-SOLV distinct cohorts mismatch")

    slots = Counter(dict.fromkeys(planned_bare_keys, 0))
    tasks = Counter(dict.fromkeys((k.split("__")[-1] for k in planned_bare_keys), 0))
    for name, path in all_dirs.items():
        found = {p.stem for p in path.glob("*.json") if not p.name.endswith(".attempt.json")}
        _require(found == set(planned_bare_keys), f"{name}: C-SOLV manifest mismatch")
        solved_tasks: set[str] = set()
        for key in planned_bare_keys:
            rec = json.loads((path / f"{key}.json").read_bytes())
            if (
                rec.get("official_valid") is True
                and rec.get("scored", True) is True
                and rec.get("task_success", True) is True
                and rec.get("status", "ok") == "ok"
            ):
                slots[key] += 1
                solved_tasks.add(key.split("__")[-1])
        tasks.update(solved_tasks)

    def _fracs(counts: Mapping[str, int]) -> dict[str, float]:
        return {str(k): sum(v >= k for v in counts.values()) / len(counts) for k in (1, 3)}

    return {
        "distinct_cohorts": len(all_dirs),
        "total_slots": len(all_dirs) * len(planned_bare_keys),
        "solved_cohorts_by_slot": dict(slots),
        "solved_cohorts_by_task": dict(tasks),
        "slot_fractions": _fracs(slots),
        "task_fractions": _fracs(tasks),
        "unsolved_task_ids": sorted(k for k, v in tasks.items() if not v),
    }


def analyze(
    *,
    runs_root: Path,
    ledger_path: Path,
    uhold_path: Path,
    workers: int = 8,
) -> dict[str, Any]:
    verify_frozen_assets()
    _, rows = load_tgate_bfcl_manifest()
    entries = {f"bfcl::{e['slot_id']}": e for e in rows}
    bare_keys = sorted(e["slot_id"] for e in rows)
    tasks = {k: e["task_cluster_id"] for k, e in entries.items()}
    scenarios = {k: e["scenario_cluster_id"] for k, e in entries.items()}
    _require((len(set(tasks.values())), len(set(scenarios.values()))) == (325, 183), "Cluster counts differ")

    slices = t057.manifest_slices(entries)
    dirs = cohort_directories(runs_root, entries)
    heldout = load_verified_miss_func_heldout_tools()

    outcomes: dict[str, dict[str, dict[str, Any]]] = {}
    new_process: dict[str, dict[str, Any]] = {}
    slot_costs: dict[str, Decimal] = {}
    for arm, directory in dirs.items():
        records = load_cohort(arm, directory)
        if arm == "Jev-Clean-NoE3":
            slices.update(t057.context_slices(records, entries))
        if arm in T061_ARM_SPECS:
            new_process[arm] = pure_draftless_process_metrics(arm, records, slices["multi_turn_miss_func"], heldout)
            if T061_ARM_SPECS[arm]["judge_kind"] == "jev":
                for rec in records.values():
                    sid = build_ledger_slot_id(arm, rec["slot_id"])
                    _require(rec["ledger_slot_id"] == sid, f"WAL slot identity mismatch: {sid}")
                    slot_costs[sid] = Decimal(rec["external_api_cost_usd_str"])
        outcomes[arm] = {
            k: {field: rec[field] for field in ("status", "scored", "task_success")}
            for k, rec in records.items()
        }
        del records

    wal_raw = t057.reconcile_jev(ledger_path, uhold_path, slot_costs)
    wal = {
        "unmatched_sent": wal_raw["unmatched_sent"],
        "slot_vs_ledger_mismatch_count": wal_raw["slot_vs_ledger_mismatch_count"],
        "tgate_600_usd": wal_raw["tgate_3000_usd"],
        "pilot_wire_tdev_usd": wal_raw["pilot_wire_tdev_usd"],
        "lifetime_total_usd": wal_raw["lifetime_total_usd"],
    }

    cohorts: dict[str, Any] = {}
    for arm, slots_map in outcomes.items():
        by_slice: dict[str, Any] = {}
        for name, keys in slices.items():
            lo, hi, n_tasks, _ = cluster_clopper_pearson_95(slots_map, keys)
            passed = sum(_strict_slot_outcome(slots_map[k])[0] for k in keys)
            by_slice[name] = {
                "n_slots": len(keys),
                "n_task_clusters": n_tasks,
                "itt_pass": passed,
                "itt_pass_rate": passed / len(keys),
                "cluster_ci95": [lo, hi],
            }
        cohorts[arm] = {"slices": by_slice}
        if arm in new_process:
            cohorts[arm]["process"] = new_process[arm]

    pairs = contrast_pairs()
    stats_out: dict[str, Any] = {}
    for group, contrasts in pairs.items():
        group_stats: dict[str, Any] = {}
        for label, (a, b) in contrasts.items():
            group_stats[label] = {
                "a": a,
                "b": b,
                "slices": {
                    name: compute_paired_contrast(
                        outcomes[a], outcomes[b], keys, task_cluster_by_key=tasks,
                        scen_cluster_by_key=scenarios, seed=20261130,
                    )
                    for name, keys in slices.items()
                },
            }
        stats_out[group] = {"contrasts": group_stats}
        if group.endswith("_pure_telescope"):
            stats_out[group]["telescopic_mismatches"] = verify_telescopes(contrasts, outcomes, slices["bfcl_600"])

    # Deterministic 10-leaf + D-Q2 4-state prefix salvageability replay across core cohorts
    replay_arms = (
        "N0",
        "Jev-Pure-Draftless-Top1",
        "Jev-Clean-NoMT",
        "Jev-Clean-MT-NoSandbox",
        "Jev-v2.3-ArgmaxNoCliff",
        "Jev-Clean-NoE3",
        "Clef-Pure-Draftless-Top1",
        "Clef-Clean-NoMT",
        "Clef-Clean-MT-NoSandbox",
        "Clef-v2.3-ArgmaxNoCliff",
        "Clef-Clean-NoE3",
    )
    jobs = [(arm, dirs[arm] / f"{sid}.json") for arm in replay_arms for sid in bare_keys]
    dq2_records: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in replay_arms}
    e0_causes: dict[str, Counter] = {arm: Counter() for arm in replay_arms}
    with ProcessPoolExecutor(max_workers=workers, initializer=t055._init_replay_worker) as pool:
        for arm, sid, rec, cause in pool.map(_replay_dq2_job, jobs, chunksize=12):
            dq2_records[arm][sid] = rec
            if cause is not None:
                e0_causes[arm][cause] += 1

    c_solv = build_c_solv_55(dirs, bare_keys)
    solved_by_slot = c_solv["solved_cohorts_by_slot"]
    leaves = [_short_leaf(k) for k in t054.CANONICAL_LEAVES]

    track_b_cohorts: dict[str, Any] = {}
    official_parity_mismatches = 0
    for arm in replay_arms:
        rows_map = dq2_records[arm]
        roll = t054._summarize_cohort(rows_map)
        mismatch = sum(r["scored"] and r["official_valid"] != r["replay_valid"] for r in rows_map.values())
        _require(mismatch == 0, f"{arm}: official_parity_mismatches={mismatch}")
        official_parity_mismatches += mismatch

        dq_counts = Counter()
        dq_subtags = Counter()
        pass_dq = Counter()
        scored_keys = []
        for sid, r in rows_map.items():
            if not r["scored"]:
                continue
            scored_keys.append(sid)
            st = r["dq2"]
            dq_counts[st] += 1
            dq_subtags[r["dq2_subtag"]] += 1
            if r["leaf"] == "PASS":
                pass_dq[st] += 1
        _require(
            pass_dq["U_DOOMED_IRREVERSIBLE"] == 0 and pass_dq["S_ABSTAIN_HOLDOUT"] == 0,
            f"{arm}: PASS slot fell in doomed/holdout D-Q2 state",
        )
        _require(sum(dq_counts.values()) == roll["scored_slots"], f"{arm}: D-Q2 scored total mismatch")
        n_sc = len(scored_keys)
        joint_solv = sum(
            rows_map[k]["dq2"] in ("S_EXEC_CLEAN", "S_EXEC_PRIOR_RECONCILABLE_WRITE") and solved_by_slot[k] >= 1
            for k in scored_keys
        )
        track_b_cohorts[arm] = {
            "scored_slots": roll["scored_slots"],
            "official_parity_mismatches": mismatch,
            "leaf_counts": {_short_leaf(k): v for k, v in roll["leaf_counts"].items()},
            "e0_runtime_causes": dict(e0_causes[arm]),
            "dq2_counts": {s: dq_counts[s] for s in DQ2_STATES},
            "dq2_rates": {s: dq_counts[s] / max(1, n_sc) for s in DQ2_STATES},
            "dq2_salvageable_rate": (dq_counts["S_EXEC_CLEAN"] + dq_counts["S_EXEC_PRIOR_RECONCILABLE_WRITE"]) / max(1, n_sc),
            "dq2_constructively_solvable_rate": joint_solv / max(1, n_sc),
            "dq2_subtag_counts": dict(dq_subtags),
            "pass_dq2_counts": {s: pass_dq[s] for s in DQ2_STATES},
            "standard_error": 0.0,
        }

    # Both-fail D-Q2 residual vs N0 for both Pure-Draftless arms
    both_fail_dq2: dict[str, Any] = {}
    for arm in ("Jev-Pure-Draftless-Top1", "Clef-Pure-Draftless-Top1"):
        bf_keys = [
            sid for sid in bare_keys
            if dq2_records["N0"][sid]["scored"] and dq2_records["N0"][sid]["leaf"] != "PASS"
            and dq2_records[arm][sid]["scored"] and dq2_records[arm][sid]["leaf"] != "PASS"
        ]
        both_fail_dq2[arm] = {
            side: t059.population_rates(dq2_records[side], bf_keys, solved_by_slot)
            for side in ("N0", arm)
        }

    transitions: dict[str, Any] = {}
    for family in ("Jev", "Clef"):
        pure = f"{family}-Pure-Draftless-Top1"
        t_pairs = {
            "pure_from_n0": (pure, "N0"),
            "clean_nomt_from_pure": (f"{family}-Clean-NoMT", pure),
            "argmax_nocliff_from_pure": (f"{family}-v2.3-ArgmaxNoCliff", pure),
            "clean_mt_nosandbox_from_pure": (f"{family}-Clean-MT-NoSandbox", pure),
            "clean_noe3_from_pure": (f"{family}-Clean-NoE3", pure),
        }
        transitions[family] = {}
        for label, (after, before) in t_pairs.items():
            mat = {leaf: dict.fromkeys(leaves, 0) for leaf in leaves}
            for sid in bare_keys:
                mat[_short_leaf(dq2_records[before][sid]["leaf"])][_short_leaf(dq2_records[after][sid]["leaf"])] += 1
            transitions[family][label] = {
                "from": before,
                "to": after,
                "transition_matrix": mat,
                "net_shift": {
                    k: track_b_cohorts[after]["leaf_counts"][k] - track_b_cohorts[before]["leaf_counts"][k]
                    for k in leaves
                },
            }

    return {
        "task_id": "T-061",
        "new_slots_total": sum(len(outcomes[arm]) for arm in T061_ARM_SPECS),
        "slices": {
            k: {
                "n_slots": len(v),
                "n_task_clusters": len({tasks[i] for i in v}),
                "n_scenario_clusters": len({scenarios[i] for i in v}),
            }
            for k, v in slices.items()
        },
        "cohorts": cohorts,
        "jev_wal": wal,
        "statistics": stats_out,
        "track_b_and_dq2": {
            "official_parity_mismatches": official_parity_mismatches,
            "cohorts": track_b_cohorts,
            "both_fail_vs_n0": both_fail_dq2,
            "transitions": transitions,
            "c_solv_55": c_solv,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    ledger_dir = EXP_DIR / "artifacts/jev_ledger"
    parser.add_argument("--runs-root", type=Path, default=EXP_DIR / "artifacts/runs")
    parser.add_argument("--ledger-path", type=Path, default=ledger_dir / "jev_ledger.jsonl")
    parser.add_argument("--uhold-path", type=Path, default=ledger_dir / "jev_unknown_holds.jsonl")
    parser.add_argument("--out-json", type=Path, default=REPORT_DIR / "t061_pure_draftless_summary.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = analyze(
        runs_root=args.runs_root,
        ledger_path=args.ledger_path,
        uhold_path=args.uhold_path,
        workers=args.workers,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote T-061 summary to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
