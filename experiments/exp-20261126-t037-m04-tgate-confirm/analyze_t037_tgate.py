#!/usr/bin/env python3
"""Pre-registered statistical analyzer for T-037 Stage 3 T_gate Confirmatory Evaluation.

Implements exact pre-registered inference per S1.5 `approved_design_spec.md` §4:
1. Task-Cluster Sign-Flip Test (10,000 deterministic permutations, seed=20261126; exact enumeration when <=14 discordant clusters).
2. Scenario-Cluster (BFCL) & Floorplan-Cluster (ALFWorld) sensitivity Sign-Flip Tests.
3. Cluster-level Bootstrap 95% CI (10,000 draws, seed=20261126) for delta success rate (pp).
4. Holm-Bonferroni step-down correction (m=4) across the pre-registered primary family:
   - C1: A2+MT-Judge vs N0 (Primary Hypothesis)
   - C2: A1+MT-Judge vs N0
   - C3: A1-NoMT vs N0
   - C4: A1+MT-Judge vs A1-NoMT (Microtree Net Gain)
5. Parallel slot-level exact two-sided McNemar p-values, ITT vs scored coverage,
   BFCL 600 / 506 / 372 + 4-subset breakdown, ALFWorld 268 / 162 zero-touch,
   BFCL+ALF combined primary theater (868 slots), and ToolSandbox 95 descriptive table.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from t037_frozen_guard import (
    FORBIDDEN_UNKNOWN_HOLD_PACKS,
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    FROZEN_T036_SHA256,
    FROZEN_TGATE_MANIFEST_SHA256,
    T037_VALID_ARMS,
    load_tgate_manifest,
    TGATE_MANIFEST_PATH,
)

PRIMARY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("C1_A2_vs_N0", "A2+MT-Judge", "N0"),
    ("C2_A1_vs_N0", "A1+MT-Judge", "N0"),
    ("C3_A1NoMT_vs_N0", "A1-NoMT", "N0"),
    ("C4_A1_vs_A1NoMT", "A1+MT-Judge", "A1-NoMT"),
)

EXPLORATORY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("E1_A2_vs_A1", "A2+MT-Judge", "A1+MT-Judge"),
    ("E2_A2_vs_A1NoMT", "A2+MT-Judge", "A1-NoMT"),
)


def exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n))


def cluster_sign_flip_p(cluster_diffs: Sequence[float], *, n_perms: int = 10000, seed: int = 20261126) -> float:
    """Two-sided cluster sign-flip permutation p-value (exact when <=14 non-zero clusters)."""
    nz = [float(d) for d in cluster_diffs if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(nz))
    tol = 1e-12
    if k <= 14:
        total = 1 << k
        ge = 0
        for signs in itertools.product((-1.0, 1.0), repeat=k):
            val = abs(sum(s * d for s, d in zip(signs, nz)))
            if val + tol >= obs:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perms):
        val = abs(sum((d if rng.getrandbits(1) else -d) for d in nz))
        if val + tol >= obs:
            ge += 1
    return (1 + ge) / (1 + n_perms)


def cluster_bootstrap_delta_ci_pp(
    cluster_pairs: Sequence[tuple[int, int, int]] | Mapping[str, Sequence[tuple[int, int, int]]],
    *,
    n_boot: int = 10000,
    seed: int = 20261126,
) -> tuple[float, float]:
    """Stratified percentile 95% cluster bootstrap CI (in percentage points) for delta = rate_A - rate_B.

    Combines resampled within-stratum rate differences using each stratum's FIXED original slot share,
    so unequal cluster sizes within a stratum never distort stratum weights across draws.
    """
    if isinstance(cluster_pairs, Mapping):
        strata = [list(v) for _, v in sorted(cluster_pairs.items()) if v]
    else:
        strata = [list(cluster_pairs)] if cluster_pairs else []
    if not strata:
        return (0.0, 0.0)
    orig_stratum_slots = [sum(n_i for n_i, _, _ in st) for st in strata]
    total_orig_slots = sum(orig_stratum_slots)
    if total_orig_slots <= 0:
        return (0.0, 0.0)
    weights = [ns / total_orig_slots for ns in orig_stratum_slots]
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        weighted_delta = 0.0
        for st, w in zip(strata, weights):
            g = len(st)
            st_n = st_a = st_b = 0
            for _ in range(g):
                n_i, a_i, b_i = st[rng.randrange(g)]
                st_n += n_i
                st_a += a_i
                st_b += b_i
            weighted_delta += w * ((st_a - st_b) / max(1, st_n))
        deltas.append(weighted_delta * 100.0)
    deltas.sort()
    lo = deltas[int(0.025 * (n_boot - 1))]
    hi = deltas[int(0.975 * (n_boot - 1))]
    return (round(lo, 2), round(hi, 2))


def holm_bonferroni(p_map: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 6)
    return out


def load_slots_from_run_dirs(run_dirs: Sequence[Path]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load all slot JSONs keyed by (arm, env, slot_id), validating each run dir and ignoring markers."""
    if not run_dirs:
        raise ValueError("EMPTY_RUN_DIRS: at least one run directory must be supplied")
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        if not rdir.is_dir():
            raise FileNotFoundError(f"MISSING_RUN_DIR: {rdir}")
        sroot = rdir / "slots"
        if not sroot.is_dir():
            raise FileNotFoundError(f"MISSING_RUN_SLOTS_DIR: {sroot}")
        for p in sorted(sroot.rglob("*.json")):
            if ".attempt_" in p.name or p.name.endswith(".dispatched.json"):
                continue
            rec = json.loads(p.read_text(encoding="utf-8"))
            key = (str(rec["arm"]), str(rec["env"]), str(rec["slot_id"]))
            if key in by_key:
                raise RuntimeError(f"DUPLICATE_SLOT_ACROSS_RUN_DIRS: {key}")
            by_key[key] = rec
    return by_key


def _evaluate_slice(
    *,
    slice_name: str,
    slot_specs: Sequence[Mapping[str, Any]],
    records_by_key: Mapping[tuple[str, str, str], Mapping[str, Any]],
    primary_cluster_field: str,
    sensitivity_cluster_field: str | None,
    apply_holm_family: bool = True,
    inference_role: str = "primary_confirmatory_family",
    n_perms: int = 10000,
    seed: int = 20261126,
) -> dict[str, Any]:
    n_slots = len(slot_specs)
    arm_summaries: dict[str, Any] = {}
    for arm in T037_VALID_ARMS:
        n_ok = n_err = n_succ = steps = intv = jcalls = probes = 0
        walls: list[float] = []
        route_counts: Counter[str] = Counter()
        for sp in slot_specs:
            rec = records_by_key.get((arm, sp["env"], sp["slot_id"]))
            if rec is None:
                n_err += 1
                continue
            ok = rec.get("status") == "ok" and (rec.get("scored") is True) and isinstance(rec.get("task_success"), bool)
            if ok:
                n_ok += 1
                if rec.get("task_success") is True:
                    n_succ += 1
                steps += int(rec.get("steps") or 0)
                intv += int(rec.get("interventions") or 0)
                jcalls += int(rec.get("judge_calls_total") or 0)
                probes += int(rec.get("sandbox_probes_total") or 0)
                walls.append(float((rec.get("timing") or {}).get("wall_sec") or 0.0))
                for tr in rec.get("step_traces") or []:
                    route_counts[str(tr.get("route_path") or "unknown")] += 1
            else:
                n_err += 1
        arm_summaries[arm] = {
            "n_total": n_slots,
            "n_ok": n_ok,
            "n_errors": n_err,
            "scored_coverage": round(n_ok / n_slots, 4) if n_slots else 0.0,
            "n_success": n_succ,
            "itt_success_rate": round(n_succ / n_slots, 4) if n_slots else 0.0,
            "scored_success_rate": round(n_succ / n_ok, 4) if n_ok else None,
            "mean_steps": round(steps / n_ok, 2) if n_ok else 0.0,
            "mean_interventions": round(intv / n_ok, 2) if n_ok else 0.0,
            "total_interventions": intv,
            "mean_judge_calls": round(jcalls / n_ok, 2) if n_ok else 0.0,
            "total_judge_calls": jcalls,
            "mean_sandbox_probes": round(probes / n_ok, 2) if n_ok else 0.0,
            "total_sandbox_probes": probes,
            "mean_wall_sec": round(statistics.mean(walls), 2) if walls else 0.0,
            "route_counts": dict(route_counts),
        }

    def _compute_contrast(name: str, arm_a: str, arm_b: str) -> tuple[dict[str, Any], dict[str, float]]:
        b_cnt = c_cnt = both_ok = both_fail = 0
        prim_clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [n, succ_a, succ_b]
        prim_cluster_stratum: dict[str, str] = {}
        sens_clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for sp in slot_specs:
            ra = records_by_key.get((arm_a, sp["env"], sp["slot_id"]))
            rb = records_by_key.get((arm_b, sp["env"], sp["slot_id"]))
            sa = bool(ra is not None and ra.get("status") == "ok" and ra.get("scored") is True and ra.get("task_success") is True)
            sb = bool(rb is not None and rb.get("status") == "ok" and rb.get("scored") is True and rb.get("task_success") is True)
            if sa and not sb:
                b_cnt += 1
            elif not sa and sb:
                c_cnt += 1
            elif sa and sb:
                both_ok += 1
            else:
                both_fail += 1
            pc = f"{sp['env']}::{sp[primary_cluster_field]}"
            prim_clusters[pc][0] += 1
            prim_clusters[pc][1] += int(sa)
            prim_clusters[pc][2] += int(sb)
            # P1-5: Stratify BFCL cluster bootstrap by env::category (4 balanced categories); ALF/TS by env
            st_key = f"{sp['env']}::{sp['category']}" if (sp["env"] == "bfcl" and sp.get("category")) else str(sp["env"])
            prim_cluster_stratum[pc] = st_key
            if sensitivity_cluster_field and sensitivity_cluster_field in sp:
                sc = f"{sp['env']}::{sp[sensitivity_cluster_field]}"
                sens_clusters[sc][0] += 1
                sens_clusters[sc][1] += int(sa)
                sens_clusters[sc][2] += int(sb)

        prim_diffs = [float(v[1] - v[2]) for v in prim_clusters.values()]
        prim_strata: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for pc_key, v in prim_clusters.items():
            prim_strata[prim_cluster_stratum[pc_key]].append((v[0], v[1], v[2]))
        delta_pp = round(((b_cnt - c_cnt) / max(1, n_slots)) * 100.0, 2)
        p_task_raw = cluster_sign_flip_p(prim_diffs, n_perms=n_perms, seed=seed)
        p_slot_raw = exact_mcnemar_two_sided_p(b_cnt, c_cnt)
        ci_lo, ci_hi = cluster_bootstrap_delta_ci_pp(prim_strata, n_boot=n_perms, seed=seed)

        raw_ps: dict[str, float] = {"task": p_task_raw, "slot": p_slot_raw}
        out: dict[str, Any] = {
            "contrast": name,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_slots": n_slots,
            "n_primary_clusters": len(prim_clusters),
            "bootstrap_strata": sorted(prim_strata.keys()),
            "a_only_rescued": b_cnt,
            "b_only_harmed": c_cnt,
            "net_slots": b_cnt - c_cnt,
            "both_ok": both_ok,
            "both_fail": both_fail,
            "delta_pp_itt": delta_pp,
            "cluster_bootstrap_95_ci_pp": [ci_lo, ci_hi],
            "task_cluster_sign_flip_p": round(p_task_raw, 6),
            "slot_exact_mcnemar_p": round(p_slot_raw, 6),
        }
        if sens_clusters:
            sens_diffs = [float(v[1] - v[2]) for v in sens_clusters.values()]
            p_sens_raw = cluster_sign_flip_p(sens_diffs, n_perms=n_perms, seed=seed)
            raw_ps["sens"] = p_sens_raw
            out["n_sensitivity_clusters"] = len(sens_clusters)
            out["sensitivity_cluster_sign_flip_p"] = round(p_sens_raw, 6)
        return out, raw_ps

    primary_results: dict[str, dict[str, Any]] = {}
    primary_raw_ps: dict[str, dict[str, float]] = {}
    for cname, aa, ab in PRIMARY_CONTRASTS:
        primary_results[cname], primary_raw_ps[cname] = _compute_contrast(cname, aa, ab)

    if apply_holm_family:
        holm_task = holm_bonferroni({k: primary_raw_ps[k]["task"] for k in primary_results})
        holm_slot = holm_bonferroni({k: primary_raw_ps[k]["slot"] for k in primary_results})
        for k, v in primary_results.items():
            v["holm_m4_task_cluster_p"] = holm_task[k]
            v["holm_m4_slot_mcnemar_p"] = holm_slot[k]
        if all("sens" in primary_raw_ps[k] for k in primary_results):
            holm_sens = holm_bonferroni({k: primary_raw_ps[k]["sens"] for k in primary_results})
            for k, v in primary_results.items():
                v["holm_m4_sensitivity_cluster_p"] = holm_sens[k]

    exploratory_results: dict[str, dict[str, Any]] = {}
    for cname, aa, ab in EXPLORATORY_CONTRASTS:
        exploratory_results[cname], _ = _compute_contrast(cname, aa, ab)

    return {
        "slice_name": slice_name,
        "inference_role": inference_role,
        "n_slots": n_slots,
        "arms": arm_summaries,
        "primary_family_m4": primary_results,
        "exploratory_head_to_head": exploratory_results,
    }


def validate_loaded_records(
    records: Mapping[tuple[str, str, str], Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    expected_manifest_sha256: str = FROZEN_TGATE_MANIFEST_SHA256,
) -> tuple[dict[tuple[str, str, str], Mapping[str, Any]], dict[str, Any]]:
    """P0-2: Validate full (arm, env, slot_id) key, judge, and provenance BEFORE inference.

    Invalid/tainted records are quarantined and NEVER counted as scored wins.
    """
    all_specs = (
        manifest["environments"]["bfcl"]["slots"]
        + manifest["environments"]["alfworld"]["slots"]
        + manifest["environments"]["toolsandbox"]["slots"]
    )
    planned_keys = {(arm, s["env"], s["slot_id"]) for arm in T037_VALID_ARMS for s in all_specs}

    validated: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    unknown_hold_hits = 0
    non_tgate_hits = 0
    drift_hits = 0
    invalid_keys: list[str] = []
    scored_ok = 0

    for key, rec in records.items():
        arm, env, sid = key
        reasons: list[str] = []
        if sid in FORBIDDEN_UNKNOWN_HOLD_PACKS:
            unknown_hold_hits += 1
            reasons.append("unknown_hold_pack")
        if key not in planned_keys:
            non_tgate_hits += 1
            reasons.append("not_in_planned_arm_slots")

        expected_judge = "none" if arm == "N0" else FROZEN_JUDGE_SLUG
        expected_cal_sha = "none" if arm == "N0" else FROZEN_T036_SHA256["calibrated_routing_profiles.json"]
        prov = rec.get("_provenance") or {}

        if rec.get("judge_slug") != expected_judge:
            drift_hits += 1
            reasons.append("judge_slug_mismatch")
        if prov.get("judge_slug") != expected_judge:
            drift_hits += 1
            reasons.append("prov_judge_slug_mismatch")
        if not isinstance(rec.get("scored"), bool):
            drift_hits += 1
            reasons.append("non_bool_scored")
        if not isinstance(rec.get("task_success"), bool):
            drift_hits += 1
            reasons.append("non_bool_task_success")
        is_scored_ok = rec.get("status") == "ok" and rec.get("scored") is True
        if is_scored_ok and rec.get("calibration_sha256") != expected_cal_sha:
            drift_hits += 1
            reasons.append("record_calibration_sha_missing_or_mismatch")
        elif (not is_scored_ok) and ("calibration_sha256" in rec) and rec.get("calibration_sha256") != expected_cal_sha:
            drift_hits += 1
            reasons.append("record_calibration_sha_mismatch")
        if prov.get("calibration_sha256") != expected_cal_sha:
            drift_hits += 1
            reasons.append("prov_calibration_sha_mismatch")
        if prov.get("m04_core_sha256") != FROZEN_T036_SHA256["m04_core.py"]:
            drift_hits += 1
            reasons.append("m04_core_sha_mismatch")
        if prov.get("decision_client_sha256") != FROZEN_T036_SHA256["decision_client.py"]:
            drift_hits += 1
            reasons.append("decision_client_sha_mismatch")
        if prov.get("tgate_manifest_sha256") != expected_manifest_sha256:
            drift_hits += 1
            reasons.append("tgate_manifest_sha_mismatch")
        if prov.get("allow_tdev") is not False:
            drift_hits += 1
            reasons.append("allow_tdev_not_false")
        if int(prov.get("m_max", -1)) != FROZEN_M_MAX:
            drift_hits += 1
            reasons.append("m_max_mismatch")

        if reasons:
            invalid_keys.append(f"{arm}|{env}|{sid}:{','.join(reasons)}")
            continue

        validated[key] = rec
        if rec.get("status") == "ok" and rec.get("scored") is True:
            scored_ok += 1

    integrity = {
        "total_planned_arm_slots": len(planned_keys),
        "total_loaded_arm_slots": len(records),
        "total_validated_arm_slots": len(validated),
        "total_invalid_quarantined": len(invalid_keys),
        "total_scored_ok": scored_ok,
        "scored_coverage": round(scored_ok / max(1, len(planned_keys)), 6),
        "unknown_hold_hits": unknown_hold_hits,
        "non_tgate_hits": non_tgate_hits,
        "provenance_drift_hits": drift_hits,
        "confirmatory_valid": (len(invalid_keys) == 0 and unknown_hold_hits == 0 and non_tgate_hits == 0 and drift_hits == 0),
        "invalid_record_samples": invalid_keys[:20],
        "external_jev_api_cost_usd": 0.0,
    }
    return validated, integrity


def analyze_t037(
    run_dirs: Sequence[Path],
    out_json: Path,
    *,
    n_perms: int = 10000,
    strict: bool = True,
) -> dict[str, Any]:
    manifest = load_tgate_manifest(TGATE_MANIFEST_PATH, verify_sha256=True)
    tgate_sha = FROZEN_TGATE_MANIFEST_SHA256
    raw_records = load_slots_from_run_dirs(run_dirs)
    records, integrity = validate_loaded_records(raw_records, manifest, expected_manifest_sha256=tgate_sha)

    if strict and not integrity["confirmatory_valid"]:
        raise RuntimeError(
            "CONFIRMATORY_INTEGRITY_FAILED: "
            f"invalid={integrity['total_invalid_quarantined']} "
            f"unknown_hold={integrity['unknown_hold_hits']} "
            f"non_tgate={integrity['non_tgate_hits']} "
            f"drift={integrity['provenance_drift_hits']} "
            f"samples={integrity['invalid_record_samples'][:5]}"
        )

    bfcl_all = manifest["environments"]["bfcl"]["slots"]
    alf_all = manifest["environments"]["alfworld"]["slots"]
    ts_all = manifest["environments"]["toolsandbox"]["slots"]

    slices: dict[str, Any] = {}
    slices["bfcl_600"] = _evaluate_slice(
        slice_name="bfcl_600",
        slot_specs=bfcl_all,
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="scenario_cluster_id",
        apply_holm_family=True,
        inference_role="primary_confirmatory_family",
        n_perms=n_perms,
    )
    slices["bfcl_506_zero_task_leak"] = _evaluate_slice(
        slice_name="bfcl_506_zero_task_leak",
        slot_specs=[s for s in bfcl_all if s["in_bfcl_506"]],
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="scenario_cluster_id",
        apply_holm_family=True,
        inference_role="primary_confirmatory_family",
        n_perms=n_perms,
    )
    slices["bfcl_372_zero_scenario_leak"] = _evaluate_slice(
        slice_name="bfcl_372_zero_scenario_leak",
        slot_specs=[s for s in bfcl_all if s["in_bfcl_372"]],
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="scenario_cluster_id",
        apply_holm_family=True,
        inference_role="primary_confirmatory_family",
        n_perms=n_perms,
    )
    for cat in ("multi_turn_base", "multi_turn_long_context", "multi_turn_miss_func", "multi_turn_miss_param"):
        slices[f"bfcl_sub__{cat}"] = _evaluate_slice(
            slice_name=f"bfcl_sub__{cat}",
            slot_specs=[s for s in bfcl_all if s["category"] == cat],
            records_by_key=records,
            primary_cluster_field="task_cluster_id",
            sensitivity_cluster_field="scenario_cluster_id",
            apply_holm_family=False,
            inference_role="bfcl_category_diagnostic_subslice",
            n_perms=n_perms,
        )
    slices["alfworld_268"] = _evaluate_slice(
        slice_name="alfworld_268",
        slot_specs=alf_all,
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="floorplan_id",
        apply_holm_family=True,
        inference_role="primary_confirmatory_family",
        n_perms=n_perms,
    )
    slices["alfworld_162_zero_historical_touch"] = _evaluate_slice(
        slice_name="alfworld_162_zero_historical_touch",
        slot_specs=[s for s in alf_all if s["in_zero_historical_touch_81"]],
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="floorplan_id",
        apply_holm_family=True,
        inference_role="nested_zero_historical_touch_subslice",
        n_perms=n_perms,
    )
    slices["primary_combined_bfcl600_alf268"] = _evaluate_slice(
        slice_name="primary_combined_bfcl600_alf268",
        slot_specs=bfcl_all + alf_all,
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field=None,
        apply_holm_family=True,
        inference_role="primary_confirmatory_family",
        n_perms=n_perms,
    )
    slices["toolsandbox_95_descriptive"] = _evaluate_slice(
        slice_name="toolsandbox_95_descriptive",
        slot_specs=ts_all,
        records_by_key=records,
        primary_cluster_field="task_cluster_id",
        sensitivity_cluster_field="scenario_cluster_id",
        apply_holm_family=False,
        inference_role="descriptive_only_excluded_from_primary_holm_family",
        n_perms=n_perms,
    )

    out = {
        "schema_version": "t037-tgate-analysis-v1",
        "tgate_manifest_sha256": tgate_sha,
        "frozen_t036_assets_sha256": dict(FROZEN_T036_SHA256),
        "n_permutations_and_bootstrap": n_perms,
        "seed": 20261126,
        "integrity": integrity,
        "slices": slices,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-037 Stage 3 T_gate results")
    ap.add_argument("--run-dirs", required=True, help="Comma-separated paths to T-037 wave run directories")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-perms", type=int, default=10000)
    args = ap.parse_args()
    dirs = [Path(p.strip()) for p in args.run_dirs.split(",") if p.strip()]
    try:
        out = analyze_t037(dirs, args.out_json, n_perms=args.n_perms, strict=True)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    print(f"[OK] Wrote {args.out_json} | loaded={out['integrity']['total_loaded_arm_slots']}/3852 scored={out['integrity']['total_scored_ok']}")
    for sname in ("bfcl_600", "bfcl_506_zero_task_leak", "bfcl_372_zero_scenario_leak", "alfworld_268", "primary_combined_bfcl600_alf268", "toolsandbox_95_descriptive"):
        sl = out["slices"][sname]
        print(f"\n=== {sname} (n={sl['n_slots']}, role={sl['inference_role']}) ===")
        for arm in T037_VALID_ARMS:
            a = sl["arms"][arm]
            print(f"  {arm:14s} | {a['n_success']:3d}/{a['n_total']:3d} ({a['itt_success_rate']*100:5.2f}%) cov={a['scored_coverage']:.4f} intv/ep={a['mean_interventions']:.2f} probes/ep={a['mean_sandbox_probes']:.2f}")
        for cname, cv in sl["primary_family_m4"].items():
            hm = cv.get("holm_m4_task_cluster_p", "-")
            print(f"    {cname:18s}: delta={cv['delta_pp_itt']:+6.2f}pp CI={cv['cluster_bootstrap_95_ci_pp']} (+{cv['a_only_rescued']}/-{cv['b_only_harmed']}) clust_p={cv['task_cluster_sign_flip_p']} holm={hm} slot_p={cv['slot_exact_mcnemar_p']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
