#!/usr/bin/env python3
"""Statistical, Mechanism & Jev Ledger Analyzer for T-047 (6-Tier Qwen3.5 Scaling under M04-v2.3 Clean + Jev-1.14).

Strictly implements S1.5 approved_design_spec.md (`d2a54c94...`) §5.2:
- Fail-closed full-matrix completion gate across all 5 newly executed tiers (`0.8b`, `2b`, `9b`,
  `35b-a3b-awq`, `27b-awq`) x 2 arms (`N0`, `U-Prog-Clean-NoE3`) x `868` slots (`8,680` new slots)
  plus strict verified read-only `4B` anchors (`T-037 N0 868 = 362/868` + `T-043 Jev Clean-NoE3 868 = 495/868`).
- Explicitly asserts `325` BFCL clusters, `134` ALFWorld clusters (`459` combined), and boolean `task_success`.
- Reconciles per-slot `external_api_cost_usd_str` against durable `jev_ledger.jsonl` down to 8 decimals,
  separating `T_gate` spend from `T_dev` / `S2.5` spend and separating scored ok vs `unknown_hold` / `mce`.
- Computes 6-tier `Jev Clean-NoE3 vs N0` paired ITT contrasts (McNemar, cluster-sum sign-flip, equal-task
  cluster-mean sign-flip, 6-tier Holm-Bonferroni), all 15 cross-tier leapfrog pairs, `T-023 SC5/ER`
  head-to-head, `miss_func 150` wakeup/residual-refusal dissection, and read-only cross-judge head-to-head
  against `Clef-27B` (`T-045` `4B` + any completed `T-046` tiers, including `<=16k 835` vs `>16k 33`).
"""

from __future__ import annotations
import os

import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
MAIN_REPO_ROOT = Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
SSD_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data"))
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
for _p in (str(EXP_DIR), str(T043_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_t043_results as a43  # type: ignore  # noqa: E402
from t047_frozen_guard import (  # noqa: E402
    EXECUTOR_REGISTRY,
    EXECUTOR_TIER_ORDER,
    FROZEN_JUDGE_SLUG,
    MISS_FUNC_HELDOUT_TOOLS_PATH,
    MISS_FUNC_HELDOUT_TOOLS_SHA256,
    NEW_EXECUTOR_TIERS,
    T023_BFCL600_REF_PATH,
    T023_BFCL600_REF_SHA256,
    T043_CALIBRATED_PROFILE_SHA256,
    build_ledger_slot_id,
    load_tgate_manifest,
    sha256_file,
    validate_slot_record_identity,
    verify_frozen_assets,
)

T037_RUNS = SSD_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm" / "artifacts" / "runs"
T043_RUNS = SSD_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04" / "artifacts" / "runs"
T045_RUNS = SSD_ROOT / "experiments" / "exp-20261128-t045-m04v2-clean-clef27b" / "artifacts" / "runs"
DEFAULT_T046_RUNS = (
    MAIN_REPO_ROOT
    / ".worktrees/exp__20261129-t046-executor-scaling-clef27b"
    / "experiments/exp-20261129-t046-executor-scaling-clef27b/artifacts/runs"
)
DEFAULT_T047_RUNS = EXP_DIR / "artifacts" / "runs"
DEFAULT_T047_LEDGER = EXP_DIR / "artifacts" / "online_ledger" / "jev_ledger.jsonl"

FROZEN_T037_4B_N0_PASS_COUNT = 362
FROZEN_T043_4B_JEV_NOE3_PASS_COUNT = 495
FROZEN_T045_4B_CLEF_NOE3_PASS_COUNT = 487
EXPECTED_BFCL_CLUSTERS = 325
EXPECTED_ALF_CLUSTERS = 134
EXPECTED_BFCL_GT16K_COUNT = 33
EXPECTED_LE16K_COMBINED_COUNT = 835

BFCL_CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)


def canonical_cluster_key(env_slot_key: str) -> str:
    """Derive task cluster strictly from verified `<env>::<slot_id>` (never mutable record fields)."""
    env, sid = env_slot_key.split("::", 1)
    if env == "bfcl":
        cat, _s, tid = sid.split("__", 2)
        return f"bfcl::{cat}::{tid}"
    if env == "alfworld":
        if "__s" not in sid:
            raise RuntimeError(f"INVALID_ALFWORLD_SLOT_KEY: {env_slot_key!r}")
        return f"alfworld::{sid.split('__s', 1)[0]}"
    raise RuntimeError(f"UNKNOWN_ENV_IN_SLOT_KEY: {env_slot_key!r}")


def _betainc_cf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def continuous_beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b) for exact continuous Clopper-Pearson quantiles."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betainc_cf(a, b, x) / a
    return 1.0 - bt * _betainc_cf(b, a, 1.0 - x) / b


def cluster_clopper_pearson_95(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
) -> tuple[float, float, int, float]:
    """Task-cluster 95% CI using continuous Clopper-Pearson at the cluster-variance effective sample size."""
    n_plan = len(planned_keys)
    if n_plan == 0:
        return 0.0, 0.0, 0, 0.0

    cluster_m: Counter[str] = Counter()
    cluster_y: Counter[str] = Counter()
    for k in planned_keys:
        ck = canonical_cluster_key(k)
        cluster_m[ck] += 1
        passed, _ = _strict_slot_outcome(slots.get(k))
        if passed:
            cluster_y[ck] += 1

    n_clusters = len(cluster_m)
    sum_m2 = sum(m * m for m in cluster_m.values())
    n_kish = (float(n_plan * n_plan) / float(sum_m2)) if sum_m2 > 0 else float(n_plan)
    k_tot = sum(cluster_y.values())
    p_hat = float(k_tot) / float(n_plan)

    if k_tot == 0:
        hi = 1.0 - (0.025 ** (1.0 / max(1.0, n_kish)))
        return 0.0, round(hi, 4), n_clusters, round(n_kish, 2)
    if k_tot == n_plan:
        lo = 0.025 ** (1.0 / max(1.0, n_kish))
        return round(lo, 4), 1.0, n_clusters, round(n_kish, 2)

    if n_clusters <= 1:
        n_eff = 1.0
    else:
        v_cluster = sum((float(cluster_y[ck]) - float(m) * p_hat) ** 2 for ck, m in cluster_m.items()) / float(
            n_plan * n_plan
        )
        if v_cluster <= 1e-15:
            n_eff = float(n_plan)
        else:
            n_eff = min(float(n_plan), max(1.0, (p_hat * (1.0 - p_hat)) / v_cluster))

    k_eff = p_hat * n_eff
    l_b, r_b = 0.0, 1.0
    for _ in range(65):
        mid = 0.5 * (l_b + r_b)
        if continuous_beta_cdf(mid, k_eff, n_eff - k_eff + 1.0) < 0.025:
            l_b = mid
        else:
            r_b = mid
    lo = 0.5 * (l_b + r_b)

    l_b, r_b = 0.0, 1.0
    for _ in range(65):
        mid = 0.5 * (l_b + r_b)
        if continuous_beta_cdf(mid, k_eff + 1.0, n_eff - k_eff) < 0.975:
            l_b = mid
        else:
            r_b = mid
    hi = 0.5 * (l_b + r_b)
    return round(lo, 4), round(hi, 4), n_clusters, round(n_eff, 2)


def _cluster_sign_flip_p_unrounded(
    diffs_by_cluster: Sequence[float], *, n_perm: int = 20000, seed: int = 20261129
) -> float:
    """Two-sided cluster sign-flip p-value without intermediate 6-decimal rounding."""
    nonzero = [float(d) for d in diffs_by_cluster if abs(d) > 1e-12]
    m = len(nonzero)
    if m == 0:
        return 1.0
    obs = abs(sum(nonzero))
    if m <= 16:
        ge = 0
        for mask in range(1 << m):
            tot = 0.0
            for idx, val in enumerate(nonzero):
                tot += val if ((mask >> idx) & 1) else -val
            if abs(tot) >= obs - 1e-12:
                ge += 1
        return float(ge) / float(1 << m)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        tot = sum(v if rng.getrandbits(1) else -v for v in nonzero)
        if abs(tot) >= obs - 1e-12:
            ge += 1
    return float(ge + 1) / float(n_perm + 1)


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


def _strict_slot_outcome(rec: Mapping[str, Any] | None) -> tuple[bool, str]:
    if rec is None:
        return False, "absent"
    ts = rec.get("task_success")
    if not isinstance(ts, bool):
        raise RuntimeError(f"NON_BOOLEAN_TASK_SUCCESS in slot {rec.get('slot_id')!r}: {ts!r}")
    st = str(rec.get("status") or "")
    if st == "ok" and rec.get("scored") is True:
        return (True, "pass") if ts else (False, "scored_fail")
    if st == "unknown_hold":
        return False, "unknown_hold"
    if st == "model_contract_error":
        return False, "model_contract_error"
    return False, f"unscored_{st or 'error'}"


def compute_paired_itt_t047(
    slots_a: Mapping[str, Mapping[str, Any]],
    slots_b: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    expected_n_clusters: int | None = None,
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
        sa, ba = _strict_slot_outcome(ra)
        sb, bb = _strict_slot_outcome(rb)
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
        ck = canonical_cluster_key(k)
        by_cluster.setdefault(ck, []).append(float(int(sa) - int(sb)))

    n_clusters = len(by_cluster)
    if expected_n_clusters is not None and n_clusters != expected_n_clusters:
        raise RuntimeError(
            f"CLUSTER_COUNT_MISMATCH: expected {expected_n_clusters} clusters, got {n_clusters}"
        )

    cluster_sums = [sum(v) for v in by_cluster.values()]
    cluster_means = [sum(v) / len(v) for v in by_cluster.values()]
    n_plan = len(planned_keys)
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
        "cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(cluster_sums, n_perm=20000, seed=seed),
        "equal_task_mean_pp": round((sum(cluster_means) / max(1, n_clusters)) * 100.0, 2),
        "equal_task_cluster_sign_flip_p": _cluster_sign_flip_p_unrounded(cluster_means, n_perm=20000, seed=seed),
    }


def load_t047_tier_arm_slots(
    runs_root: Path,
    *,
    executor_slug: str,
    arm: str,
    allowed_planned_keys: set[str],
) -> dict[str, dict[str, Any]]:
    spec = EXECUTOR_REGISTRY[executor_slug]
    served_name = str(spec["served_model_name"])
    expected_cal = "none" if arm == "N0" else T043_CALIBRATED_PROFILE_SHA256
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
                raise RuntimeError(f"UNPLANNED_T047_SLOT_PATH ({fp}): {key!r} not in T_gate 868")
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
                raise RuntimeError(f"T047_SLOT_IDENTITY_INVALID ({fp}): {err}")
            if key in out:
                raise RuntimeError(f"DUPLICATE_T047_SLOT_ACROSS_RUNS: {executor_slug} {arm} {key} ({fp})")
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
    out: dict[str, dict[str, Any]] = {}
    if not run_dir.is_dir():
        return out
    arm_dir = expected_arm.replace("+", "_")
    candidates: list[Path] = []
    for base in (run_dir / "slots" / arm_dir, run_dir / "slots" / "qwen3.5-4b" / arm_dir):
        if base.is_dir():
            candidates.extend(sorted(base.rglob("*.json")))
    for fp in candidates:
        if ".attempt_" in fp.name or ".err_" in fp.name:
            continue
        exp_env = fp.parent.name
        if expected_arm == "N0" and exp_env == "toolsandbox":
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
        if not isinstance(rec.get("task_success"), bool):
            raise RuntimeError(f"4B_ANCHOR_NON_BOOL_SUCCESS ({fp}): {rec.get('task_success')!r}")
        if "scored" in rec and not isinstance(rec.get("scored"), bool):
            raise RuntimeError(f"4B_ANCHOR_NON_BOOL_SCORED ({fp}): {rec.get('scored')!r}")
        rec_copy = dict(rec)
        if rec_copy.get("status") == "error":
            err_s = str(rec_copy.get("error") or "")
            if ("model_contract_error" in err_s) or ("vLLM HTTP 400" in err_s and "maximum context length is" in err_s):
                rec_copy["status"] = "model_contract_error"
            else:
                raise RuntimeError(f"4B_ANCHOR_UNSCORED_ERROR_RECORD ({fp}): {rec_copy.get('error')!r}")
        if "executor_slug" in rec and str(rec.get("executor_slug") or "") not in ("", "qwen3.5-4b"):
            raise RuntimeError(f"4B_ANCHOR_EXECUTOR_MISMATCH ({fp}): {rec.get('executor_slug')!r}")
        if str(rec.get("slot_id") or "") != exp_sid or str(rec.get("env") or "") != exp_env:
            raise RuntimeError(
                f"4B_ANCHOR_SLOT_MISMATCH ({fp}): got {rec.get('env')!r}::{rec.get('slot_id')!r}"
            )
        if str(rec.get("arm") or "") != expected_arm:
            raise RuntimeError(
                f"4B_ANCHOR_ARM_MISMATCH ({fp}): got {rec.get('arm')!r} != {expected_arm!r}"
            )
        for cnt_k in ("judge_calls_total", "interventions"):
            if cnt_k in rec and rec[cnt_k] is not None:
                if isinstance(rec[cnt_k], bool) or not isinstance(rec[cnt_k], int) or int(rec[cnt_k]) < 0:
                    raise RuntimeError(f"4B_ANCHOR_NON_INT_COUNTER ({fp}): {cnt_k}={rec[cnt_k]!r}")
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
        out[key] = rec_copy
    return out


def reconcile_jev_ledger(
    ledger_path: Path,
    *,
    slots_by_tier_arm: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    all_868_keys: Sequence[str],
    allow_partial: bool,
) -> dict[str, Any]:
    """Reconcile durable `jev_ledger.jsonl` + `jev_unknown_holds.jsonl` against T-047 `T_gate` slots."""
    uhold_path = ledger_path.parent / "jev_unknown_holds.jsonl"
    req_to_slot: dict[str, str] = {}
    att_to_slot: dict[str, str] = {}
    seen_uhold_keys: set[str] = set()

    by_lsid_cost: dict[str, Decimal] = {}
    by_lsid_ok: Counter[str] = Counter()
    by_lsid_uhold: Counter[str] = Counter()
    by_lsid_long: Counter[str] = Counter()
    total_ok = 0
    total_uhold = 0
    total_jerr = 0
    total_long = 0
    total_429_529 = 0
    total_400_long_retry = 0
    total_in_tok = 0
    total_out_tok = 0
    total_cost_dec = Decimal("0")

    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                ev = str(rec.get("event") or "")
                rid = str(rec.get("request_id") or "")
                aid = str(rec.get("attempt_id") or "")
                explicit_sid = str(rec.get("slot_id") or "")
                if explicit_sid:
                    if rid:
                        req_to_slot[rid] = explicit_sid
                    if aid:
                        att_to_slot[aid] = explicit_sid
                lsid = (
                    explicit_sid
                    or (att_to_slot.get(aid) if aid else None)
                    or (req_to_slot.get(rid) if rid else None)
                    or ""
                )
                if ev == "ok":
                    total_ok += 1
                    itok = int(rec.get("input_tokens") or 0)
                    otok = int(rec.get("output_tokens") or 0)
                    c_dec = Decimal(str(rec.get("cost_usd") or "0"))
                    total_in_tok += itok
                    total_out_tok += otok
                    total_cost_dec += c_dec
                    by_lsid_cost[lsid] = by_lsid_cost.get(lsid, Decimal("0")) + c_dec
                    by_lsid_ok[lsid] += 1
                    if rec.get("long_context_header_used"):
                        total_long += 1
                        by_lsid_long[lsid] += 1
                elif ev == "unknown_hold":
                    ukey = aid or rid or f"ledger:{idx}"
                    if ukey not in seen_uhold_keys:
                        seen_uhold_keys.add(ukey)
                        total_uhold += 1
                        by_lsid_uhold[lsid] += 1
                elif ev == "judge_error":
                    total_jerr += 1
                    if rec.get("usage_available") is True:
                        c_dec = Decimal(str(rec.get("cost_usd") or "0"))
                        total_in_tok += int(rec.get("input_tokens") or 0)
                        total_out_tok += int(rec.get("output_tokens") or 0)
                        total_cost_dec += c_dec
                        by_lsid_cost[lsid] = by_lsid_cost.get(lsid, Decimal("0")) + c_dec
                elif ev == "refused_429_529":
                    total_429_529 += 1
                elif ev == "refused_400_max_tokens":
                    total_400_long_retry += 1

    if uhold_path.is_file():
        with uhold_path.open("r", encoding="utf-8") as fh:
            for uidx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                rid = str(rec.get("request_id") or "")
                aid = str(rec.get("attempt_id") or "")
                lsid = (
                    str(rec.get("slot_id") or "")
                    or (att_to_slot.get(aid) if aid else None)
                    or (req_to_slot.get(rid) if rid else None)
                    or ""
                )
                ukey = aid or rid or f"uhold:{uidx}"
                if ukey not in seen_uhold_keys:
                    seen_uhold_keys.add(ukey)
                    total_uhold += 1
                    by_lsid_uhold[lsid] += 1

    tgate_lsids: set[str] = set()
    tgate_slot_cost_sum = Decimal("0")
    tgate_scored_cost_sum = Decimal("0")
    tgate_unscored_cost_sum = Decimal("0")
    tgate_scored_slots = 0
    tgate_unscored_slots = 0
    tgate_ledger_cost_sum = Decimal("0")
    tgate_by_tier: dict[str, dict[str, Any]] = {}
    mismatch_slots: list[str] = []
    uhold_mismatch_slots: list[str] = []

    for tier in NEW_EXECUTOR_TIERS:
        tier_cost = Decimal("0")
        tier_scored_cost = Decimal("0")
        tier_unscored_cost = Decimal("0")
        tier_ok = 0
        tier_uhold = 0
        tier_long = 0
        cl_map = slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")]
        for k in all_868_keys:
            sid = k.split("::", 1)[1]
            lsid = build_ledger_slot_id(tier, sid)
            tgate_lsids.add(lsid)
            led_c = by_lsid_cost.get(lsid, Decimal("0"))
            led_u = int(by_lsid_uhold[lsid])
            tgate_ledger_cost_sum += led_c
            tier_cost += led_c
            tier_ok += by_lsid_ok[lsid]
            tier_uhold += led_u
            tier_long += by_lsid_long[lsid]

            rec = cl_map.get(k)
            if rec is not None:
                acct = rec.get("jev_accounting") if isinstance(rec.get("jev_accounting"), Mapping) else {}
                life_c_raw = acct.get("lifetime_cost_usd_str") or rec.get("external_api_cost_usd_str")
                s_c = Decimal(str(life_c_raw or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}"))
                tgate_slot_cost_sum += s_c
                if rec.get("status") == "ok" and rec.get("scored") is True:
                    tgate_scored_slots += 1
                    tgate_scored_cost_sum += s_c
                    tier_scored_cost += s_c
                else:
                    tgate_unscored_slots += 1
                    tgate_unscored_cost_sum += s_c
                    tier_unscored_cost += s_c
                if s_c != led_c:
                    mismatch_slots.append(f"{lsid}: slot={s_c:.8f} != ledger={led_c:.8f}")
                rec_u = int(
                    acct.get("lifetime_unknown_holds")
                    if acct.get("lifetime_unknown_holds") is not None
                    else (acct.get("unknown_holds") or 0)
                )
                if rec_u != led_u:
                    uhold_mismatch_slots.append(f"{lsid}: slot_uhold={rec_u} != ledger_uhold={led_u}")
                if rec.get("status") == "unknown_hold" and led_u < 1:
                    uhold_mismatch_slots.append(f"{lsid}: status=unknown_hold but ledger_uhold=0")
                if led_u > 0 and rec.get("status") == "ok":
                    uhold_mismatch_slots.append(f"{lsid}: ledger_uhold={led_u} > 0 but slot status='ok'")

        tgate_by_tier[tier] = {
            "cost_usd_str": f"{tier_cost:.8f}",
            "cost_usd": float(tier_cost),
            "scored_cost_usd_str": f"{tier_scored_cost:.8f}",
            "unscored_cost_usd_str": f"{tier_unscored_cost:.8f}",
            "ok_calls": tier_ok,
            "unknown_holds": tier_uhold,
            "long_context_calls": tier_long,
        }

    if mismatch_slots and not allow_partial:
        raise RuntimeError(f"JEV_LEDGER_SLOT_COST_MISMATCH ({len(mismatch_slots)} slots): {mismatch_slots[:5]}")
    if uhold_mismatch_slots and not allow_partial:
        raise RuntimeError(f"JEV_LEDGER_UHOLD_MISMATCH ({len(uhold_mismatch_slots)} slots): {uhold_mismatch_slots[:5]}")

    non_tgate_cost = sum(
        (c for lsid, c in by_lsid_cost.items() if lsid not in tgate_lsids),
        start=Decimal("0"),
    )
    if (tgate_ledger_cost_sum + non_tgate_cost) != total_cost_dec:
        raise RuntimeError(
            f"JEV_LEDGER_PARTITION_IMBALANCE: tgate={tgate_ledger_cost_sum} + non_tgate={non_tgate_cost} != total={total_cost_dec}"
        )

    return {
        "ledger_path": str(ledger_path),
        "ledger_exists": ledger_path.is_file(),
        "total_requests_ok": total_ok,
        "total_unknown_holds": total_uhold,
        "total_judge_errors": total_jerr,
        "total_long_context_calls": total_long,
        "total_refused_429_529": total_429_529,
        "total_refused_400_long_ctx_retry": total_400_long_retry,
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "total_lifecycle_cost_usd_str": f"{total_cost_dec:.8f}",
        "total_lifecycle_cost_usd": float(total_cost_dec),
        "tgate_5tier_cost_usd_str": f"{tgate_ledger_cost_sum:.8f}",
        "tgate_5tier_cost_usd": float(tgate_ledger_cost_sum),
        "tgate_scored_slots_count": tgate_scored_slots,
        "tgate_unscored_slots_count": tgate_unscored_slots,
        "tgate_scored_cost_usd_str": f"{tgate_scored_cost_sum:.8f}",
        "tgate_unscored_cost_usd_str": f"{tgate_unscored_cost_sum:.8f}",
        "tgate_slot_json_cost_sum_str": f"{tgate_slot_cost_sum:.8f}",
        "tdev_pilot_and_wire_cost_usd_str": f"{non_tgate_cost:.8f}",
        "tdev_pilot_and_wire_cost_usd": float(non_tgate_cost),
        "slot_vs_ledger_mismatch_count": len(mismatch_slots),
        "slot_vs_ledger_uhold_mismatch_count": len(uhold_mismatch_slots),
        "tgate_by_tier": tgate_by_tier,
    }


def assert_cohort_complete(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    cohort_name: str,
    allow_partial: bool = False,
) -> dict[str, int]:
    present = sum(1 for k in planned_keys if k in slots)
    missing = len(planned_keys) - present
    retryable_errors = sum(1 for k in planned_keys if k in slots and str(slots[k].get("status") or "") == "error")
    if (missing > 0 or retryable_errors > 0) and not allow_partial:
        raise RuntimeError(
            f"INCOMPLETE_COHORT ({cohort_name}): {present}/{len(planned_keys)} present "
            f"({missing} missing, {retryable_errors} unfinished status='error'). "
            "Pass --allow-partial only for interim inspection."
        )
    return {
        "planned": len(planned_keys),
        "present": present,
        "missing": missing,
        "unfinished_errors": retryable_errors,
    }


def summarize_cohort(
    slots: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
    *,
    is_newly_executed_t047: bool,
) -> dict[str, Any]:
    n_plan = len(planned_keys)
    n_present = 0
    n_ok = 0
    n_pass = 0
    n_mce = 0
    n_uhold = 0
    n_err = 0
    scored_wall: list[float] = []
    scored_steps: list[int] = []
    sum_vllm_req_sec = 0.0
    sum_judge_http_req_sec = 0.0
    sum_sandbox_sec = 0.0
    sum_prompt_tok = 0
    sum_comp_tok = 0
    sum_jev_in_tok = 0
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
    verified_api_cost_dec = Decimal("0")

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
        elif st == "unknown_hold":
            n_uhold += 1
        else:
            n_err += 1

        tm = rec.get("timing") or {}
        sum_vllm_req_sec += float(tm.get("vllm_sum_req_sec", tm.get("vllm_sec", 0.0)) or 0.0)
        j_req = tm.get("judge_http_req_sec")
        if j_req is None:
            j_req = tm.get("judge_sec", 0.0)
        sum_judge_http_req_sec += float(j_req or 0.0)
        sum_sandbox_sec += float(tm.get("sandbox_sec") or 0.0)

        tok = rec.get("tokens") or {}
        sum_prompt_tok += int(tok.get("vllm_prompt_tokens") or 0)
        sum_comp_tok += int(tok.get("vllm_completion_tokens") or 0)
        sum_jev_in_tok += int(tok.get("jev_input_tokens") or 0)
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

        if is_newly_executed_t047:
            c_str = str(rec.get("external_api_cost_usd_str") or f"{float(rec.get('external_api_cost_usd') or 0.0):.8f}")
            verified_api_cost_dec += Decimal(c_str)

    ci_lo, ci_hi, n_clusters, eff_cluster_n = cluster_clopper_pearson_95(slots, planned_keys)
    slot_ci_lo, slot_ci_hi = a43.clopper_pearson_95(n_pass, n_plan)
    return {
        "n_planned": n_plan,
        "n_clusters": n_clusters,
        "effective_cluster_n": eff_cluster_n,
        "n_present": n_present,
        "n_scored_ok": n_ok,
        "n_pass": n_pass,
        "itt_pass_pct": round(n_pass / max(1, n_plan) * 100.0, 2),
        "ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "slot_binomial_ci95_pct": [round(slot_ci_lo * 100.0, 2), round(slot_ci_hi * 100.0, 2)],
        "n_model_contract_error": n_mce,
        "n_unknown_hold": n_uhold,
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
            "jev_input_tokens": sum_jev_in_tok if is_newly_executed_t047 else None,
            "vllm_sum_req_sec": round(sum_vllm_req_sec, 2),
            "judge_http_req_sec": round(sum_judge_http_req_sec, 2),
            "sandbox_sec": round(sum_sandbox_sec, 2),
        },
        "external_api_cost_usd": float(verified_api_cost_dec) if is_newly_executed_t047 else None,
        "external_api_cost_usd_str": f"{verified_api_cost_dec:.8f}" if is_newly_executed_t047 else None,
    }


def summarize_full_split(
    slots: Mapping[str, Mapping[str, Any]],
    *,
    bfcl_600: Sequence[str],
    alf_268: Sequence[str],
    bfcl_506: Sequence[str],
    bfcl_372: Sequence[str],
    alf_162: Sequence[str],
    is_newly_executed_t047: bool,
) -> dict[str, Any]:
    all_868 = list(bfcl_600) + list(alf_268)
    subsets = {
        cat: summarize_cohort(
            slots,
            [k for k in bfcl_600 if k.startswith(f"bfcl::{cat}__")],
            is_newly_executed_t047=is_newly_executed_t047,
        )
        for cat in BFCL_CATEGORIES
    }
    return {
        "combined_868": summarize_cohort(slots, all_868, is_newly_executed_t047=is_newly_executed_t047),
        "bfcl_600": summarize_cohort(slots, bfcl_600, is_newly_executed_t047=is_newly_executed_t047),
        "bfcl_subsets": subsets,
        "bfcl_506_zero_task_overlap": summarize_cohort(
            slots, bfcl_506, is_newly_executed_t047=is_newly_executed_t047
        ),
        "bfcl_372_zero_scenario_overlap": summarize_cohort(
            slots, bfcl_372, is_newly_executed_t047=is_newly_executed_t047
        ),
        "alfworld_268": summarize_cohort(slots, alf_268, is_newly_executed_t047=is_newly_executed_t047),
        "alfworld_162_zero_historical_touch": summarize_cohort(
            slots, alf_162, is_newly_executed_t047=is_newly_executed_t047
        ),
    }


def analyze_t047_miss_func_wakeup(
    clean_slots_by_label: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    heldout_tools_by_task_id: Mapping[str, set[str]],
    planned_mf_keys: Sequence[str],
) -> dict[str, Any]:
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
        a0_aborted_before_draft = 0
        a0_spontaneous_tool = 0
        a0_spontaneous_unlocked_tool = 0
        a0_refusal_dm = 0

        judge_detected_any_tool = 0
        judge_detected_newly_unlocked_tool = 0
        judge_infected_terminal_or_flat = 0
        judge_unavailable_aborted = 0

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
                chosen0_tools = (
                    set() if tr0.get("chosen_kind") is None else a43._extract_step_chosen_tools(tr0)
                )
                if chosen0_tools & newly_unlocked:
                    unlock_first_step_selected_unlocked_tool += 1
                if any(
                    bool(
                        (set() if st_i.get("chosen_kind") is None else a43._extract_step_chosen_tools(st_i))
                        & newly_unlocked
                    )
                    for st_i in t_steps
                ):
                    unlock_turn_any_step_selected_unlocked_tool += 1

                if tr0.get("draft_a0_kind") is None:
                    a0_aborted_before_draft += 1
                    continue
                if tr0.get("draft_a0_kind") == "tool_call":
                    a0_spontaneous_tool += 1
                    a0_tools = a43._parse_sig_tools(str(tr0.get("draft_a0_sig") or ""))
                    if tr0.get("draft_a0_tool"):
                        a0_tools.add(str(tr0["draft_a0_tool"]))
                    if a0_tools & newly_unlocked:
                        a0_spontaneous_unlocked_tool += 1
                    continue

                a0_refusal_dm += 1
                ar = tr0.get("action_routing")
                if not isinstance(ar, Mapping) or not ar:
                    judge_unavailable_aborted += 1
                    continue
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

                    if tr0.get("chosen_kind") is None:
                        exec_aborted_before_choice += 1
                    elif chosen0_tools:
                        exec_tool_selected += 1
                        if chosen0_tools & newly_unlocked:
                            exec_unlocked_tool_selected += 1
                    else:
                        exec_residual_text_refusal += 1

        exec_denom = judge_detected_any_tool - exec_aborted_before_choice
        eval_refusal_denom = a0_refusal_dm - judge_unavailable_aborted
        out_by_label[label] = {
            "n_miss_func_planned_slots": n_planned,
            "n_miss_func_present_slots": n_present,
            "n_miss_func_scored_slots": n_scored,
            "n_miss_func_traced_slots": n_traced,
            "n_miss_func_pass": n_pass,
            "itt_miss_func_pass_rate": round(n_pass / max(1, n_planned), 4),
            "unlock_turns_total": unlock_turns_total,
            "a0_aborted_before_draft": a0_aborted_before_draft,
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
                "judge_unavailable_aborted": judge_unavailable_aborted,
                "judge_evaluated_denominator": eval_refusal_denom,
                "organic_unlocked_detection_rate": (
                    round(judge_detected_newly_unlocked_tool / eval_refusal_denom, 4)
                    if eval_refusal_denom > 0
                    else None
                ),
                "refusal_infection_rate": (
                    round(judge_infected_terminal_or_flat / eval_refusal_denom, 4)
                    if eval_refusal_denom > 0
                    else None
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


def _extract_bfcl_gt16k_keys_from_4b_jev(
    ref_4b_jev: Mapping[str, Mapping[str, Any]],
    bfcl_600: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Replicate T-045 exact stratification (`max draft_a0 prompt_tokens > 16384` on T-043 4B Jev Clean-NoE3)."""
    le16k: list[str] = []
    gt16k: list[str] = []
    for k in bfcl_600:
        rec = ref_4b_jev.get(k)
        max_pt = 0
        if rec is not None:
            for tr in rec.get("step_traces") or []:
                u = tr.get("draft_a0_usage") or {}
                max_pt = max(max_pt, int(u.get("prompt_tokens") or 0))
        if max_pt > 16384:
            gt16k.append(k)
        else:
            le16k.append(k)
    return le16k, gt16k


def _load_readonly_t046_clef_tier_if_complete(
    t046_runs_root: Path,
    *,
    tier: str,
    all_868_set: set[str],
) -> dict[str, dict[str, Any]] | None:
    if not t046_runs_root.is_dir():
        return None
    expected_served_name = str(EXECUTOR_REGISTRY[tier]["served_model_name"])
    out: dict[str, dict[str, Any]] = {}
    for run_dir in sorted(t046_runs_root.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith(("wire_", "pilot_", "s25_")):
            continue
        sbase = run_dir / "slots" / tier / "U-Prog-Clean-NoE3"
        if not sbase.is_dir():
            continue
        for fp in sorted(sbase.rglob("*.json")):
            if ".attempt_" in fp.name or ".err_" in fp.name:
                continue
            exp_env = fp.parent.name
            exp_sid = fp.stem
            key = f"{exp_env}::{exp_sid}"
            if key not in all_868_set:
                raise RuntimeError(f"T046_CLEF_UNPLANNED_SLOT ({fp}): {key!r}")
            rec = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(rec, Mapping):
                raise RuntimeError(f"T046_CLEF_NOT_OBJECT ({fp})")
            if str(rec.get("slot_id") or "") != exp_sid or str(rec.get("env") or "") != exp_env:
                raise RuntimeError(f"T046_CLEF_SLOT_MISMATCH ({fp}): {rec.get('env')!r}::{rec.get('slot_id')!r}")
            if str(rec.get("executor_slug") or "") != tier:
                raise RuntimeError(
                    f"T046_CLEF_EXECUTOR_MISMATCH ({fp}): got {rec.get('executor_slug')!r} != {tier!r}"
                )
            if str(rec.get("served_model_name") or "") != expected_served_name:
                raise RuntimeError(
                    f"T046_CLEF_MODEL_MISMATCH ({fp}): got {rec.get('served_model_name')!r} != {expected_served_name!r}"
                )
            if str(rec.get("arm") or "") != "U-Prog-Clean-NoE3":
                raise RuntimeError(f"T046_CLEF_ARM_MISMATCH ({fp}): got {rec.get('arm')!r}")
            if str(rec.get("judge_slug") or "") != "cloudflare-clef-27b":
                raise RuntimeError(f"T046_CLEF_JUDGE_MISMATCH ({fp}): got {rec.get('judge_slug')!r}")
            if rec.get("enable_thinking") is not False:
                raise RuntimeError(f"T046_CLEF_THINKING_MISMATCH ({fp}): got {rec.get('enable_thinking')!r}")
            if not isinstance(rec.get("task_success"), bool) or not isinstance(rec.get("scored"), bool):
                raise RuntimeError(f"T046_CLEF_NON_BOOL_OUTCOME ({fp})")
            st = str(rec.get("status") or "")
            if st == "error":
                # Infrastructure error means this T-046 tier is still unfinished / pending retry.
                continue
            if st not in ("ok", "model_contract_error", "unknown_hold"):
                raise RuntimeError(f"T046_CLEF_INVALID_STATUS ({fp}): {st!r}")
            if key in out:
                raise RuntimeError(f"T046_CLEF_DUPLICATE_KEY ({fp}): {tier} {key!r}")
            out[key] = dict(rec)
    return out if len(out) == len(all_868_set) else None


def analyze_t047(
    *,
    t047_runs_root: Path,
    t047_ledger_path: Path,
    t043_stage2_dir: Path,
    t037_n0_dir: Path,
    t045_wave1_dir: Path | None = None,
    t045_wave2_dir: Path | None = None,
    t046_runs_root: Path | None = None,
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
    mf_150 = [k for k in bfcl_600 if k.startswith("bfcl::multi_turn_miss_func__")]

    completeness: dict[str, Any] = {}
    slots_by_tier_arm: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for tier in NEW_EXECUTOR_TIERS:
        for arm in ("N0", "U-Prog-Clean-NoE3"):
            s_map = load_t047_tier_arm_slots(
                t047_runs_root, executor_slug=tier, arm=arm, allowed_planned_keys=all_868_set
            )
            completeness[f"{tier}::{arm}"] = assert_cohort_complete(
                s_map, all_868, cohort_name=f"{tier}::{arm}", allow_partial=allow_partial
            )
            slots_by_tier_arm[(tier, arm)] = s_map

    # Verified read-only 4B anchors (`T-037 N0 868` & `T-043 Jev Clean-NoE3 868`)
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

    ref_4b_jev = load_verified_4b_historical_run(
        t043_stage2_dir,
        expected_arm="U-Prog-Clean-NoE3",
        allowed_keys=all_868_set,
        expected_judge_slug=FROZEN_JUDGE_SLUG,
        expected_calibration_sha256=T043_CALIBRATED_PROFILE_SHA256,
    )
    completeness["qwen3.5-4b::U-Prog-Clean-NoE3_reused_T043"] = assert_cohort_complete(
        ref_4b_jev, all_868, cohort_name="qwen3.5-4b::U-Prog-Clean-NoE3_reused_T043", allow_partial=allow_partial
    )
    if len(ref_4b_jev) == len(all_868):
        jev_4b_passes = sum(
            1 for k in all_868 if ref_4b_jev[k].get("status") == "ok" and bool(ref_4b_jev[k].get("scored")) and bool(ref_4b_jev[k].get("task_success"))
        )
        if jev_4b_passes != FROZEN_T043_4B_JEV_NOE3_PASS_COUNT:
            raise RuntimeError(
                f"4B_JEV_ANCHOR_PASS_MISMATCH: expected {FROZEN_T043_4B_JEV_NOE3_PASS_COUNT}/868, got {jev_4b_passes}/868"
            )

    slots_by_tier_arm[("qwen3.5-4b", "N0")] = ref_4b_n0
    slots_by_tier_arm[("qwen3.5-4b", "U-Prog-Clean-NoE3")] = ref_4b_jev

    ledger_reconciliation = reconcile_jev_ledger(
        t047_ledger_path,
        slots_by_tier_arm=slots_by_tier_arm,
        all_868_keys=all_868,
        allow_partial=allow_partial,
    )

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
                is_newly_executed_t047=is_new,
            ),
            "U-Prog-Clean-NoE3": summarize_full_split(
                cl_map,
                bfcl_600=bfcl_600,
                alf_268=alf_268,
                bfcl_506=bfcl_506,
                bfcl_372=bfcl_372,
                alf_162=alf_162,
                is_newly_executed_t047=is_new,
            ),
        }
        c_comb = compute_paired_itt_t047(
            cl_map,
            n0_map,
            all_868,
            expected_n_clusters=(EXPECTED_BFCL_CLUSTERS + EXPECTED_ALF_CLUSTERS) if not allow_partial else None,
        )
        c_bfcl = compute_paired_itt_t047(
            cl_map,
            n0_map,
            bfcl_600,
            expected_n_clusters=EXPECTED_BFCL_CLUSTERS if not allow_partial else None,
        )
        c_alf = compute_paired_itt_t047(
            cl_map,
            n0_map,
            alf_268,
            expected_n_clusters=EXPECTED_ALF_CLUSTERS if not allow_partial else None,
        )
        c_mf = compute_paired_itt_t047(cl_map, n0_map, mf_150)
        within_tier_contrasts[tier] = {
            "combined_868": c_comb,
            "bfcl_600": c_bfcl,
            "alfworld_268": c_alf,
            "bfcl_miss_func_150": c_mf,
            "bfcl_subsets": {
                cat: compute_paired_itt_t047(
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
            "combined_868": compute_paired_itt_t047(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], all_868
            ),
            "bfcl_600": compute_paired_itt_t047(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], bfcl_600
            ),
            "alfworld_268": compute_paired_itt_t047(
                slots_by_tier_arm[(hi_t, "N0")], slots_by_tier_arm[(lo_t, "N0")], alf_268
            ),
        }

    cross_tier_leapfrog: dict[str, Any] = {}
    for i in range(len(EXECUTOR_TIER_ORDER)):
        for j in range(i + 1, len(EXECUTOR_TIER_ORDER)):
            sm_t = EXECUTOR_TIER_ORDER[i]
            lg_t = EXECUTOR_TIER_ORDER[j]
            cross_tier_leapfrog[f"{sm_t}::JevCleanNoE3_minus_{lg_t}::N0"] = {
                "combined_868": compute_paired_itt_t047(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    all_868,
                ),
                "bfcl_600": compute_paired_itt_t047(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    bfcl_600,
                ),
                "alfworld_268": compute_paired_itt_t047(
                    slots_by_tier_arm[(sm_t, "U-Prog-Clean-NoE3")],
                    slots_by_tier_arm[(lg_t, "N0")],
                    alf_268,
                ),
            }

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
            "t047_bfcl600_present": cl_bfcl_present,
            "t047_profile_n_n0_pass": n0_bfcl_pass,
            "t047_profile_n_n0_pct": n0_bfcl_pct,
            "t047_jev_clean_noe3_pass": cl_bfcl_pass,
            "t047_jev_clean_noe3_pct": cl_bfcl_pct,
            "t023_n0_pass": t23_n0_pass,
            "t023_sc5_pass": sc_pass,
            "t023_sc5_pct": float(ref_t["SC"]["itt_pass_pct"]),
            "t023_er_pass": er_pass,
            "t023_er_pct": float(ref_t["ER"]["itt_pass_pct"]),
            "jev_clean_noe3_minus_t023_sc5_slots": (cl_bfcl_pass - sc_pass) if cl_bfcl_present == 600 else None,
            "jev_clean_noe3_minus_t023_sc5_pp": (
                round((cl_bfcl_pass - sc_pass) / 600.0 * 100.0, 2) if cl_bfcl_present == 600 else None
            ),
            "jev_clean_noe3_minus_t023_er_slots": (cl_bfcl_pass - er_pass) if cl_bfcl_present == 600 else None,
            "jev_clean_noe3_minus_t023_er_pp": (
                round((cl_bfcl_pass - er_pass) / 600.0 * 100.0, 2) if cl_bfcl_present == 600 else None
            ),
        }

    ref_contrasts: dict[str, Any] = {}
    think_dir = T043_RUNS / "stage0_tgate_868_main"
    if think_dir.is_dir():
        ref_think = a43._load_arm_slots_from_run(think_dir, "B4-Think-T1")
        if len(ref_think) == len(all_868):
            for tier in EXECUTOR_TIER_ORDER:
                ref_contrasts[f"{tier}::JevCleanNoE3_minus_4B_Thinking_T1"] = compute_paired_itt_t047(
                    slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")], ref_think, all_868
                )

    # Read-only cross-judge head-to-head: Jev-1.14 vs Clef-27B (`T-045` 4B + any completed `T-046` tiers)
    cross_judge_jev_minus_clef: dict[str, Any] = {}
    bfcl_le16k, bfcl_gt16k = _extract_bfcl_gt16k_keys_from_4b_jev(ref_4b_jev, bfcl_600)
    keys_835_le16k = bfcl_le16k + alf_268
    if len(ref_4b_jev) == len(all_868):
        if len(bfcl_gt16k) != EXPECTED_BFCL_GT16K_COUNT or len(keys_835_le16k) != EXPECTED_LE16K_COMBINED_COUNT:
            raise RuntimeError(
                f"STRATA_16K_CARDINALITY_MISMATCH: gt16k={len(bfcl_gt16k)} (expected {EXPECTED_BFCL_GT16K_COUNT}), "
                f"le16k_combined={len(keys_835_le16k)} (expected {EXPECTED_LE16K_COMBINED_COUNT})"
            )

    w1_dir = t045_wave1_dir if t045_wave1_dir is not None else (T045_RUNS / "wave1_tgate_bfcl_noe3_main")
    w2_dir = t045_wave2_dir if t045_wave2_dir is not None else (T045_RUNS / "wave2_tgate_alf_noe3_main")
    if not allow_partial and (not w1_dir.is_dir() or not w2_dir.is_dir()):
        raise RuntimeError(f"MISSING_T045_4B_CLEF_WAVES: w1={w1_dir} w2={w2_dir}")
    if w1_dir.is_dir() and w2_dir.is_dir():
        clef_4b_bfcl = load_verified_4b_historical_run(
            w1_dir,
            expected_arm="U-Prog-Clean-NoE3",
            allowed_keys=set(bfcl_600),
            expected_judge_slug="cloudflare-clef-27b",
        )
        clef_4b_alf = load_verified_4b_historical_run(
            w2_dir,
            expected_arm="U-Prog-Clean-NoE3",
            allowed_keys=set(alf_268),
            expected_judge_slug="cloudflare-clef-27b",
        )
        clef_4b = {**clef_4b_bfcl, **clef_4b_alf}
        assert_cohort_complete(clef_4b, all_868, cohort_name="qwen3.5-4b::Clef27B_reused_T045", allow_partial=allow_partial)
        if len(clef_4b) == len(all_868) and len(ref_4b_jev) == len(all_868):
            clef_4b_passes = sum(
                1
                for k in all_868
                if clef_4b[k].get("status") == "ok"
                and bool(clef_4b[k].get("scored"))
                and bool(clef_4b[k].get("task_success"))
            )
            if clef_4b_passes != FROZEN_T045_4B_CLEF_NOE3_PASS_COUNT:
                raise RuntimeError(
                    f"4B_CLEF_ANCHOR_PASS_MISMATCH: expected {FROZEN_T045_4B_CLEF_NOE3_PASS_COUNT}/868, got {clef_4b_passes}/868"
                )
            cross_judge_jev_minus_clef["qwen3.5-4b"] = {
                "combined_868": compute_paired_itt_t047(ref_4b_jev, clef_4b, all_868),
                "excluding_bfcl_gt16k_835": compute_paired_itt_t047(ref_4b_jev, clef_4b, keys_835_le16k),
                "bfcl_gt16k_33": compute_paired_itt_t047(ref_4b_jev, clef_4b, bfcl_gt16k),
                "bfcl_600": compute_paired_itt_t047(ref_4b_jev, clef_4b, bfcl_600),
                "alfworld_268": compute_paired_itt_t047(ref_4b_jev, clef_4b, alf_268),
            }

    eff_t046_root = t046_runs_root if t046_runs_root is not None else DEFAULT_T046_RUNS
    for tier in NEW_EXECUTOR_TIERS:
        clef_tier = _load_readonly_t046_clef_tier_if_complete(eff_t046_root, tier=tier, all_868_set=all_868_set)
        jev_tier = slots_by_tier_arm[(tier, "U-Prog-Clean-NoE3")]
        if clef_tier is not None and len(jev_tier) == len(all_868):
            cross_judge_jev_minus_clef[tier] = {
                "combined_868": compute_paired_itt_t047(jev_tier, clef_tier, all_868),
                "excluding_bfcl_gt16k_835": compute_paired_itt_t047(jev_tier, clef_tier, keys_835_le16k),
                "bfcl_gt16k_33": compute_paired_itt_t047(jev_tier, clef_tier, bfcl_gt16k),
                "bfcl_600": compute_paired_itt_t047(jev_tier, clef_tier, bfcl_600),
                "alfworld_268": compute_paired_itt_t047(jev_tier, clef_tier, alf_268),
            }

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
    mf_wakeup = analyze_t047_miss_func_wakeup(
        mf_clean_map,
        heldout_tools_by_task_id=eff_heldout,
        planned_mf_keys=mf_150,
    )

    return {
        "schema_version": "t047-jev-scaling-analysis-v1",
        "task_id": "T-047",
        "judge_slug": FROZEN_JUDGE_SLUG,
        "calibration_sha256": T043_CALIBRATED_PROFILE_SHA256,
        "allow_partial": bool(allow_partial),
        "jev_ledger_reconciliation": ledger_reconciliation,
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
        "cross_judge_jev_minus_clef27b": {
            "bfcl_gt16k_slot_count": len(bfcl_gt16k),
            "excluding_gt16k_slot_count": len(keys_835_le16k),
            "by_completed_tier": cross_judge_jev_minus_clef,
        },
        "miss_func_150_wakeup_by_tier": mf_wakeup,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-047 6-Tier Jev Executor Scaling Results")
    ap.add_argument("--t047-runs-root", type=Path, default=DEFAULT_T047_RUNS)
    ap.add_argument("--t047-ledger-path", type=Path, default=DEFAULT_T047_LEDGER)
    ap.add_argument("--t043-stage2-dir", type=Path, default=T043_RUNS / "stage2_tgate_1468_main")
    ap.add_argument("--t037-n0-dir", type=Path, default=T037_RUNS / "wave0_n0")
    ap.add_argument("--t045-wave1-dir", type=Path, default=T045_RUNS / "wave1_tgate_bfcl_noe3_main")
    ap.add_argument("--t045-wave2-dir", type=Path, default=T045_RUNS / "wave2_tgate_alf_noe3_main")
    ap.add_argument("--t046-runs-root", type=Path, default=DEFAULT_T046_RUNS)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=WORKTREE_ROOT / "outputs/reports/2026-11-29-t047-executor-scaling-jev/t047_scaling_summary.json",
    )
    args = ap.parse_args()

    summary = analyze_t047(
        t047_runs_root=args.t047_runs_root,
        t047_ledger_path=args.t047_ledger_path,
        t043_stage2_dir=args.t043_stage2_dir,
        t037_n0_dir=args.t037_n0_dir,
        t045_wave1_dir=args.t045_wave1_dir,
        t045_wave2_dir=args.t045_wave2_dir,
        t046_runs_root=args.t046_runs_root,
        allow_partial=args.allow_partial,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[T047-ANALYZE] Wrote {args.out_json} (allow_partial={args.allow_partial})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
