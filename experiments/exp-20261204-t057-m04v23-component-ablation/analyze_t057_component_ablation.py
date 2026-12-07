"""Paired BFCL component ablation, Jev cost reconciliation and Clean Track B replay."""

import os
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
import multiprocessing
from pathlib import Path
import sys

from t057_frozen_guard import (
    REPORT_DIR, T057_ARM_SPECS, WORKTREE_ROOT, build_ledger_slot_id, load_tgate_bfcl_manifest,
    verify_frozen_assets,
)

EXP_DIR = Path(__file__).resolve().parent
REPORTS = WORKTREE_ROOT / "outputs/reports"
sys.path[:0] = [
    str(EXP_DIR.parent / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"),
    str(REPORTS / "2026-12-02-t054-clean-track-b-bfcl"),
    str(REPORTS / "2026-12-03-t055-multiscale-clean-track-b"),
]
from analyze_t051_full6_ablation import _extract_step_tool_names, compute_paired_contrast, dissect_miss_func_150
from analyze_t047_scaling import (
    _strict_slot_outcome, cluster_clopper_pearson_95, holm_bonferroni,
    load_verified_miss_func_heldout_tools,
)
import analyze_t054_clean_track_b as t054
import analyze_t055_multiscale_clean_track_b as t055


SSD_EXPERIMENTS = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"
T043 = "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T045 = "exp-20261128-t045-m04v2-clean-clef27b"
EXECUTOR = "qwen3.5-4b"
BO4 = "4B-Bo4-Sandbox"
FROZEN = {
    "N0": ("exp-20261126-t037-m04-tgate-confirm", "wave0_n0/slots/N0", 215),
    "Jev-Clean-NoE3": (T043, "stage2_tgate_1468_main/slots/U-Prog-Clean-NoE3", 334),
    "Jev-Clean-Full": (T043, "stage2_tgate_1468_main/slots/U-Prog-Clean-Full", 333),
    "Clef-Clean-NoE3": (T045, "wave1_tgate_bfcl_noe3_main/slots/U-Prog-Clean-NoE3", 313),
    "Clef-Clean-Full": (T045, "wave3_tgate_bfcl_full_main/slots/U-Prog-Clean-Full", 314),
    "4B-Self-Self": ("exp-20261130-t050-protocol-and-mt-ablation",
                     f"tgate_qwen3p5_4b_bfcl_execjudge_main/slots/{EXECUTOR}/ExecJudge-NoE3", 216),
    "4B-Jev-Self": ("exp-20261201-t052-jev-except-mt-self-ablation",
                    f"tgate_qwen3p5_4b_bfcl_jevexam1_selfmt_main/slots/{EXECUTOR}/JevExam1-SelfMT-NoE3", 309),
}
JEV_ARMS = tuple(arm for arm, spec in T057_ARM_SPECS.items() if spec["judge_kind"] == "jev")
LOO = {
    "Microtree": "Clean-NoMT",
    "ClonedSandbox": "Clean-MT-NoSandbox",
    "BlindExam1": "v2.3-DraftExposed",
    "NamedTC": "v2.3-AutoToolChoice",
    "CliffGate": "v2.3-ArgmaxNoCliff",
}
P_FIELDS = ("mcnemar_p_two_sided", "task_cluster_sign_flip_p",
            "equal_task_cluster_sign_flip_p", "scenario_cluster_sign_flip_p")
TERMINAL = {"ok", "model_contract_error", "unknown_hold"}


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def cohort_files(runs_root, planned):
    paths = {}
    for arm, (experiment, run_arm, _) in FROZEN.items():
        directory = SSD_EXPERIMENTS / experiment / "artifacts/runs" / run_arm / "bfcl"
        paths[arm] = list(directory.glob("*.json"))
    paths.update({arm: [] for arm in T057_ARM_SPECS})
    for run in sorted(runs_root.iterdir()):
        if not run.is_dir() or run.name.startswith(("wire_", "pilot_", "s25_")):
            continue
        for arm in T057_ARM_SPECS:
            paths[arm].extend((run / "slots" / EXECUTOR / arm / "bfcl").glob("*.json"))
    expected = set(planned)
    for arm, files in paths.items():
        keys = {f"bfcl::{path.stem}" for path in files}
        _require(len(keys) == len(files), f"{arm}: duplicate slot")
        _require(keys == expected, f"{arm}: slot files differ from the BFCL 600 manifest")
    return paths


def load_cohort(arm, files):
    records = {}
    for path in files:
        rec = json.loads(path.read_bytes())
        _require(rec["slot_id"] == path.stem, f"Slot ID differs from filename: {path}")
        if arm in T057_ARM_SPECS:
            _require(rec["arm"] == arm, f"Arm differs from directory: {path}")
            _require(rec["status"] in TERMINAL, f"Non-terminal status in {path}: {rec['status']}")
        records[f"bfcl::{path.stem}"] = rec
    if arm in FROZEN:
        expected = FROZEN[arm][2]
        successes = sum(rec["task_success"] is True for rec in records.values())
        _require(successes == expected, f"{arm}: {successes} successes, expected {expected}")
    return records


def manifest_slices(entries):
    slices = {"bfcl_600": list(entries)}
    for cat in t054.SPLITS:
        slices[cat] = [k for k, e in entries.items() if e["category"] == cat]
        _require(len(slices[cat]) == 150, f"{cat}: expected 150 slots")
    for name in ("bfcl_506", "bfcl_372"):
        slices[name] = [k for k, e in entries.items() if e.get(f"in_{name}")]
    slices["bfcl_488_excl_t042"] = [
        k for k, e in entries.items() if int(e["stem"]) not in t054.T042_EXCLUDED_BASE_NUMS
    ]
    clean = set(slices["bfcl_488_excl_t042"])
    slices["bfcl_311_zero_contact"] = [k for k in slices["bfcl_372"] if k in clean]
    for name, n in (("bfcl_600", 600), ("bfcl_506", 506), ("bfcl_372", 372),
                    ("bfcl_488_excl_t042", 488), ("bfcl_311_zero_contact", 311)):
        _require(len(slices[name]) == n, f"{name}: expected {n} slots")
    return slices


def context_slices(records, planned):
    short, long = [], []
    for key in planned:
        max_pt = max((int((tr.get("draft_a0_usage") or {}).get("prompt_tokens") or 0)
                      for tr in records[key]["step_traces"]), default=0)
        (long if max_pt > 16384 else short).append(key)
    _require((len(short), len(long)) == (567, 33), "Frozen Jev-NoE3 context split differs from 567/33")
    return {"bfcl_le16k_567": short, "bfcl_gt16k_33": long}


def guided_tool_result(call):
    target = call.get("target")
    if (call.get("mode") == "bo4_unconstrained_sample" or not isinstance(target, str)
            or target in ("", "COMPLETE", "ASK", "auto_sample")):
        return None
    try:
        sig = json.loads(str(call.get("sig") or "{}"))
    except json.JSONDecodeError:
        return False
    if not isinstance(sig, dict):
        return False
    if "tool_calls" in sig:
        tools = sig["tool_calls"]
        return isinstance(tools, list) and bool(tools) and all(
            isinstance(tc, dict) and tc.get("tool") == target for tc in tools
        )
    return sig.get("tool") == target


def process_metrics(arm, records, mf_keys, heldout, historical_costs):
    steps = interventions = probes = errors = guided = compliant = 0
    calls = Counter()
    infer_ms = wall = 0.0
    cost = Decimal(0)
    for rec in records.values():
        steps += rec.get("steps", 0)
        interventions += rec.get("interventions", 0)
        wall += rec["timing"]["wall_sec"]
        if arm in JEV_ARMS or arm == "4B-Jev-Self":
            cost += Decimal(rec["external_api_cost_usd_str"])
        for tr in rec.get("step_traces") or []:
            sandbox = tr.get("sandbox_probes") or []
            probes += len(sandbox)
            errors += sum(bool(sp["had_error"]) for sp in sandbox)
            for jc in tr.get("judge_calls") or []:
                if int(jc.get("batched_call_index") or 0) == 0:
                    calls[jc["level"]] += int(jc.get("http_calls", 1))
                    if arm.startswith("Clef-"):
                        infer_ms += float(jc.get("server_infer_ms") or 0)
            for rc in tr.get("regen_calls") or []:
                hit = guided_tool_result(rc)
                if hit is not None:
                    guided += 1
                    compliant += hit
    if arm in historical_costs:
        cost = historical_costs[arm]
    dissection = None
    if arm not in ("N0", BO4):
        mf_records = {}
        for key in mf_keys:
            rec = records[key]
            traces = []
            for step in rec.get("step_traces") or []:
                regen = [
                    dict(rc, mode="pure_named_tool_choice")
                    if rc.get("mode") == "auto_system_directive" and _extract_step_tool_names(rc.get("sig"), None)
                    else rc for rc in step.get("regen_calls") or []
                ]
                traces.append(dict(step, regen_calls=regen))
            mf_records[key] = dict(rec, step_traces=traces)
        dissection = dissect_miss_func_150(mf_records, mf_keys, heldout)
    n = len(records)
    return {
        "steps_mean": steps / n, "intervened_steps_rate": interventions / max(1, steps),
        "action_judge_http_calls_mean": calls["action"] / n,
        "mt_judge_http_calls_mean": calls["mt_judge"] / n,
        "sandbox_probes_mean": probes / n, "sandbox_error_probe_rate": errors / max(1, probes),
        "guided_tool_compliance_rate": compliant / guided if guided else None,
        "miss_func_dissection": dissection,
        "wall_sec_mean": wall / n, "external_api_cost_usd_total": f"{cost:.8f}",
        "clef_server_infer_sec_total": infer_ms / 1000,
    }


def historical_jev_costs():
    path = REPORTS / "2026-11-28-t043-thinking-anchor-and-progressive-m04" / "t043_analysis_summary.json"
    by_arm = json.loads(path.read_bytes(), parse_float=Decimal)["jev_ledger_summary"]["stage2_tgate_1468_main_by_arm"]
    return {"Jev-Clean-NoE3": by_arm["U-Prog-Clean-NoE3"]["bfcl_600"]["cost_usd_8dp"],
            "Jev-Clean-Full": by_arm["U-Prog-Clean-Full"]["bfcl_600_independent"]["cost_usd_8dp"]}


def reconcile_jev(ledger_path, uhold_path, slot_costs):
    terminal_events = {"ok", "unknown_hold", "judge_error", "refused_429_529", "refused_400_max_tokens",
                       "long_context_400_retry", "not_sent_pre_connect", "refused_402_billing"}
    open_attempts = set()
    by_attempt, by_request = {}, {}
    billed = defaultdict(Decimal)
    with ledger_path.open() as ledger:
        for line in ledger:
            if not line.strip():
                continue
            row = json.loads(line, parse_float=Decimal)
            event = row["event"]
            aid, rid = row.get("attempt_id"), row.get("request_id")
            sid = row.get("slot_id")
            if sid:
                if aid:
                    by_attempt[aid] = sid
                if rid:
                    by_request[rid] = sid
            if event == "sent":
                open_attempts.add(row["attempt_id"])
            elif event in terminal_events:
                open_attempts.discard(aid)
            if event == "ok" or (event == "judge_error" and row.get("usage_available") is True):
                sid = sid or by_attempt.get(aid) or by_request.get(rid)
                _require(sid is not None, "Billed WAL event has no slot attribution")
                billed[sid] += Decimal(str(row["cost_usd"]))
    if uhold_path.is_file():
        with uhold_path.open() as holds:
            for line in holds:
                if line.strip():
                    open_attempts.discard(json.loads(line).get("attempt_id"))
    _require(not open_attempts, f"unmatched_sent={len(open_attempts)}")
    q_billed = {sid: amt.quantize(Decimal("0.00000001")) for sid, amt in billed.items()}
    mismatches = sum(cost != q_billed.get(sid, Decimal("0.00000000")) for sid, cost in slot_costs.items())
    _require(mismatches == 0, f"slot_vs_ledger_mismatch_count={mismatches}")
    total = sum(q_billed.values(), Decimal(0))
    gate = sum((q_billed.get(sid, Decimal(0)) for sid in slot_costs), Decimal(0))
    return {"unmatched_sent": len(open_attempts), "slot_vs_ledger_mismatch_count": mismatches,
            "tgate_3000_usd": f"{gate:.8f}", "pilot_wire_tdev_usd": f"{total - gate:.8f}",
            "lifetime_total_usd": f"{total:.8f}"}


def contrast_pairs():
    pairs = {}
    for family in ("Jev", "Clef"):
        nomt, static, clean, full = (f"{family}-{name}" for name in
                                     ("Clean-NoMT", "Clean-MT-NoSandbox", "Clean-NoE3", "Clean-Full"))
        pairs[f"{family}_spine"] = {
            "step1_nomt_vs_n0": (nomt, "N0"),
            "step2_mt_nosandbox_vs_nomt": (static, nomt),
            "step3_sandbox_vs_mt_nosandbox": (clean, static),
            "step4_full_vs_noe3": (full, clean),
            "total_noe3_vs_n0": (clean, "N0"),
        }
        pairs[f"{family}_loo"] = {module: (f"{family}-{variant}", clean) for module, variant in LOO.items()}
    pairs["role_vs_structure"] = {
        "bo4_vs_n0": (BO4, "N0"), "bo4_vs_self_self": (BO4, "4B-Self-Self"),
        "jev_self_vs_bo4": ("4B-Jev-Self", BO4), "jev_noe3_vs_bo4": ("Jev-Clean-NoE3", BO4),
    }
    return pairs


def telescopic_mismatches(spine, outcomes, keys):
    def delta(pair, key):
        a, b = pair
        return int(_strict_slot_outcome(outcomes[a][key])[0]) - int(_strict_slot_outcome(outcomes[b][key])[0])

    steps = ("step1_nomt_vs_n0", "step2_mt_nosandbox_vs_nomt", "step3_sandbox_vs_mt_nosandbox")
    return sum(delta(spine["total_noe3_vs_n0"], k) != sum(delta(spine[s], k) for s in steps) for k in keys)


def paired_statistics(pairs, outcomes, slices, tasks, scenarios):
    result = {}
    for group, contrasts in pairs.items():
        stats = {}
        for label, (a, b) in contrasts.items():
            stats[label] = {"a": a, "b": b, "slices": {
                name: compute_paired_contrast(outcomes[a], outcomes[b], keys, task_cluster_by_key=tasks,
                                              scen_cluster_by_key=scenarios, seed=20261130)
                for name, keys in slices.items()
            }}
        result[group] = {"contrasts": stats}
        if group.endswith("_spine"):
            mismatch = telescopic_mismatches(contrasts, outcomes, slices["bfcl_600"])
            _require(mismatch == 0, f"{group}: telescopic_slot_mismatches={mismatch}")
            result[group]["telescopic_slot_mismatches"] = mismatch
        if group.endswith("_loo"):
            result[group]["holm_m5"] = {
                name: {field: holm_bonferroni({label: row["slices"][name][field] for label, row in stats.items()})
                       for field in P_FIELDS}
                for name in ("bfcl_600", "bfcl_311_zero_contact")
            }
    return result


def init_replay():
    global replay_env
    replay_env = t054._load_bfcl_environment(WORKTREE_ROOT)
    t055._install_per_scenario_clean_hooks(*t055._snapshot_long_context_module())


def replay_slot(job):
    arm, path = job
    raw = json.loads(path.read_bytes())
    rec = t054.classify_slot_record(raw, path.stem, replay_env, uid_prefix=f"t057_{arm}_{path.stem}")
    cause = None if rec["scored"] else t055._classify_e0_runtime_cause(raw)
    return arm, path.stem, rec, cause


def short_leaf(name):
    return name if name == "E0_UNSCORED" else name.split("_", 1)[0]


def track_b(paths, pairs, workers):
    records = {arm: {} for arm in paths}
    e0 = {arm: Counter() for arm in paths}
    jobs = ((arm, path) for arm, files in paths.items() for path in files)
    with multiprocessing.Pool(workers, initializer=init_replay) as pool:
        for arm, sid, rec, cause in pool.imap_unordered(replay_slot, jobs, chunksize=12):
            records[arm][sid] = rec
            if cause is not None:
                e0[arm][cause] += 1
    cohorts = {}
    official_parity_mismatches = 0
    for arm, rows in records.items():
        summary = t054._summarize_cohort(rows)
        mismatch = sum(r["scored"] and r["official_valid"] != r["replay_valid"] for r in rows.values())
        _require(mismatch == 0, f"{arm}: official_parity_mismatches={mismatch}")
        official_parity_mismatches += mismatch
        cohorts[arm] = {"scored_slots": summary["scored_slots"], "official_parity_mismatches": mismatch,
                        "leaf_counts": {short_leaf(k): v for k, v in summary["leaf_counts"].items()},
                        "e0_runtime_causes": dict(e0[arm])}
    leaves = [short_leaf(k) for k in t054.CANONICAL_LEAVES]
    transitions = {}
    for group, contrasts in pairs.items():
        transitions[group] = {}
        for label, (after, before) in contrasts.items():
            if group == "role_vs_structure" and label not in ("bo4_vs_n0", "jev_noe3_vs_bo4"):
                continue
            matrix = {leaf: dict.fromkeys(leaves, 0) for leaf in leaves}
            for sid, r in records[before].items():
                matrix[short_leaf(r["leaf"])][short_leaf(records[after][sid]["leaf"])] += 1
            transitions[group][label] = {
                "from": before, "to": after, "transition_matrix": matrix,
                "net_shift": {k: cohorts[after]["leaf_counts"][k] - cohorts[before]["leaf_counts"][k]
                              for k in leaves},
            }
    return {"official_parity_mismatches": official_parity_mismatches, "cohorts": cohorts, "transitions": transitions}


def analyze(runs_root, ledger_path, uhold_path, workers, skip_track_b):
    verify_frozen_assets()
    _, rows = load_tgate_bfcl_manifest()
    entries = {f"bfcl::{e['slot_id']}": e for e in rows}
    tasks = {k: e["task_cluster_id"] for k, e in entries.items()}
    scenarios = {k: e["scenario_cluster_id"] for k, e in entries.items()}
    _require((len(set(tasks.values())), len(set(scenarios.values()))) == (325, 183), "Cluster counts differ")
    slices = manifest_slices(entries)
    files = cohort_files(runs_root, entries)
    heldout = load_verified_miss_func_heldout_tools()
    historical = historical_jev_costs()
    metrics, outcomes, slot_costs = {}, {}, {}
    for arm, paths in files.items():
        records = load_cohort(arm, paths)
        if arm == "Jev-Clean-NoE3":
            slices.update(context_slices(records, entries))
        metrics[arm] = process_metrics(arm, records, slices["multi_turn_miss_func"], heldout, historical)
        outcomes[arm] = {k: {field: rec[field] for field in ("status", "scored", "task_success")}
                         for k, rec in records.items()}
        if arm in JEV_ARMS:
            for rec in records.values():
                sid = build_ledger_slot_id(arm, rec["slot_id"])
                _require(rec["ledger_slot_id"] == sid, f"WAL slot identity differs: {sid}")
                slot_costs[sid] = Decimal(rec["external_api_cost_usd_str"])
        del records
    wal = reconcile_jev(ledger_path, uhold_path, slot_costs)
    cohorts = {}
    for arm, slots in outcomes.items():
        by_slice = {}
        for name, keys in slices.items():
            lo, hi, n_tasks, _ = cluster_clopper_pearson_95(slots, keys)
            passed = sum(_strict_slot_outcome(slots[k])[0] for k in keys)
            by_slice[name] = {"n_slots": len(keys), "n_task_clusters": n_tasks, "itt_pass": passed,
                              "itt_pass_rate": passed / len(keys), "cluster_ci95": [lo, hi]}
        cohorts[arm] = {"slices": by_slice, "process": metrics[arm]}
    pairs = contrast_pairs()
    return {
        "core_slots": sum(len(v) for arm, v in outcomes.items() if arm not in ("4B-Self-Self", "4B-Jev-Self")),
        "total_slots": sum(map(len, outcomes.values())), "cohorts": cohorts,
        "slices": {k: {"n_slots": len(v), "n_task_clusters": len({tasks[i] for i in v}),
                       "n_scenario_clusters": len({scenarios[i] for i in v})} for k, v in slices.items()},
        "jev_wal": wal, "statistics": paired_statistics(pairs, outcomes, slices, tasks, scenarios),
        "track_b": None if skip_track_b else track_b(files, pairs, workers),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ledger_dir = EXP_DIR / "artifacts/jev_ledger"
    parser.add_argument("--runs-root", type=Path, default=EXP_DIR / "artifacts/runs")
    parser.add_argument("--ledger-path", type=Path, default=ledger_dir / "jev_ledger.jsonl")
    parser.add_argument("--uhold-path", type=Path, default=ledger_dir / "jev_unknown_holds.jsonl")
    parser.add_argument("--out-json", type=Path, default=REPORT_DIR / "t057_component_ablation_summary.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-track-b", action="store_true")
    args = parser.parse_args(argv)
    summary = analyze(args.runs_root, args.ledger_path, args.uhold_path, args.workers, args.skip_track_b)
    args.out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
