#!/usr/bin/env python3
"""T-054 Clean Track B deterministic BFCL v4 analyzer, blind-packet exporter, and IRR/IPW scorer.

Implements the S1.5-frozen specification (`approved_design_spec.md`, SHA-256 pinned in S2.5):
1. Layer 1 + Layer 2 (`--run-layer12-and-export`):
   - Evaluates all 1,800 slot records across `N0_4B_T037` (600), `Jev_Clean_NoE3_T043` (600),
     and `Clef27B_Clean_NoE3_T045` (600) through a single shared cohort-agnostic function
     `classify_slot_record(...)` with zero cohort-conditional branches and zero function-name
     prefix heuristics.
   - Verifies 1,780 / 1,780 (100.00%) boolean parity with `official_valid` and 100.00% exact
     roll-up of the 10 mutually-exclusive leaves (`E0_UNSCORED`, `PASS`, `N1_FORCE_TERMINATED`,
     `N2a_RESTORE_INERTIA`, `N2b_ACTIVE_EMPTY_TURN`, `N3a_EMPTY_TURN_DIRTY_WRITE`,
     `N3b_MISSING_STATE_TOOL`, `N3c_POST_GOAL_OVERWRITE`, `N3d_INNER_PARAM_OR_ORDER_ERR`,
     `N4a_MISSING_QUERY_TOOL`, `N4b_QUERY_ARG_MISMATCH`) to upstream BFCL `eval_runner` +
     `multi_turn_checker` outcomes.
   - Separates `interventions >= 1` from `interventions == 0` sampling drift and reports the
     uncontaminated sensitivity slice excluding all 25 mother scenario indices (`0..199`)
     inspected in T-042 section 5.3.
   - Samples 48 cross-scenario independent pairs (`seed=20261202`: Hurt int>=1: 12 ->
     Helped int>=1: 16 -> Both-Fail: 14 -> Both-Pass: 6) and randomizes `(Trace_X, Trace_Y)`
     (`seed=2026120299`), exporting `blind_key_manifest.json`, `blind_evidence_packet_48.json`,
     `blind_evidence_packet_48.md`, and `user_spot_check_8_pairs.md` with 0 forbidden tokens.
2. S2.5 Runtime Wire Dump (`--probe-1-pair`):
   - Runs `classify_slot_record` and the blind-card builder on 1 real sampled pair (`PAIR_01`)
     and writes `whitebox_runtime_dump.json` for `check_parity_manifest.py` (`schema_version=2`).
3. Layer 3 Double-Blind IRR & Post-Stratified IPW Aggregation (`--score-irr`):
   - Scores two independent cross-family blind rater JSON files against `blind_key_manifest.json`,
     computing unweighted Cohen's kappa (with 48-pair cluster-bootstrap 95% CIs), confusion
     matrices, unweighted counts, and post-stratified IPW population estimates (`w_h = N_h / n_h`).

Compatible with both `python3 -B` and `python3 -O` (uses `_require`, zero bare `assert`).
"""

from __future__ import annotations
import os

import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal, getcontext
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import types
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

SPLITS: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)

CANONICAL_LEAVES: tuple[str, ...] = (
    "E0_UNSCORED",
    "PASS",
    "N1_FORCE_TERMINATED",
    "N2a_RESTORE_INERTIA",
    "N2b_ACTIVE_EMPTY_TURN",
    "N3a_EMPTY_TURN_DIRTY_WRITE",
    "N3b_MISSING_STATE_TOOL",
    "N3c_POST_GOAL_OVERWRITE",
    "N3d_INNER_PARAM_OR_ORDER_ERR",
    "N4a_MISSING_QUERY_TOOL",
    "N4b_QUERY_ARG_MISMATCH",
)

SCORED_Q1_LEAVES: tuple[str, ...] = CANONICAL_LEAVES[1:]

CANONICAL_Q2_LABELS: tuple[str, ...] = (
    "S_EXEC",
    "S_ABSTAIN",
    "U_AMBIG",
)

Q1_SHORT_TO_CANONICAL: dict[str, str] = {
    "PASS": "PASS",
    "N1": "N1_FORCE_TERMINATED",
    "N2a": "N2a_RESTORE_INERTIA",
    "N2b": "N2b_ACTIVE_EMPTY_TURN",
    "N3a": "N3a_EMPTY_TURN_DIRTY_WRITE",
    "N3b": "N3b_MISSING_STATE_TOOL",
    "N3c": "N3c_POST_GOAL_OVERWRITE",
    "N3d": "N3d_INNER_PARAM_OR_ORDER_ERR",
    "N4a": "N4a_MISSING_QUERY_TOOL",
    "N4b": "N4b_QUERY_ARG_MISMATCH",
    **{k: k for k in SCORED_Q1_LEAVES},
}

T042_EXCLUDED_BY_SPLIT: dict[str, tuple[int, ...]] = {
    "multi_turn_base": (
        9, 10, 11, 31, 41, 52, 69, 89, 98, 121,
        130, 134, 140, 145, 149, 169, 170, 180, 187, 190,
    ),
    "multi_turn_long_context": (0, 117, 181, 190),
    "multi_turn_miss_func": (113, 130, 147),
}

T042_EXCLUDED_BASE_NUMS: frozenset[int] = frozenset(
    idx for indices in T042_EXCLUDED_BY_SPLIT.values() for idx in indices
)

SAMPLE_SEED_PAIRS = 20261202
SAMPLE_SEED_XY = 2026120299
BOOTSTRAP_SEED_IRR = 2026120255

SAMPLED_STRATA_QUOTAS: tuple[tuple[str, int], ...] = (
    ("hurt_int_ge1", 12),
    ("helped_int_ge1", 16),
    ("both_fail", 14),
    ("both_pass", 6),
)

FORBIDDEN_BLIND_TOKENS: tuple[str, ...] = (
    "N0",
    "U-Prog",
    "Clean-NoE3",
    "jev-1.14",
    "Clef",
    "judge_calls",
    "regen_calls",
    "sandbox_probes",
    "action_routing",
    "microtree",
    "draft_a0",
    "slot_id",
)

SSD_EXP_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"
COHORT_SLOT_DIRS: tuple[tuple[str, Path], ...] = (
    (
        "N0_4B_T037",
        SSD_EXP_ROOT
        / "exp-20261126-t037-m04-tgate-confirm"
        / "artifacts"
        / "runs"
        / "wave0_n0"
        / "slots"
        / "N0"
        / "bfcl",
    ),
    (
        "Jev_Clean_NoE3_T043",
        SSD_EXP_ROOT
        / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
        / "artifacts"
        / "runs"
        / "stage2_tgate_1468_main"
        / "slots"
        / "U-Prog-Clean-NoE3"
        / "bfcl",
    ),
    (
        "Clef27B_Clean_NoE3_T045",
        SSD_EXP_ROOT
        / "exp-20261128-t045-m04v2-clean-clef27b"
        / "artifacts"
        / "runs"
        / "wave1_tgate_bfcl_noe3_main"
        / "slots"
        / "U-Prog-Clean-NoE3"
        / "bfcl",
    ),
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"T054_CLEAN_TRACK_B_ERROR: {msg}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve_bfcl_pkg_root(repo_root: Path) -> Path:
    rel = Path("data/raw/bfcl-upstream-20261021/berkeley-function-call-leaderboard")
    direct = repo_root / rel
    if direct.exists():
        return direct
    git_marker = repo_root / ".git"
    if git_marker.is_file():
        line = git_marker.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
            main_root = gitdir.parents[2]
            if (main_root / rel).exists():
                return main_root / rel
    raise RuntimeError(f"T054_CLEAN_TRACK_B_ERROR: Cannot locate {rel} from {repo_root}")


def _install_mpmath_shim_if_needed() -> bool:
    """Provide a stdlib Decimal-backed `mpmath.log` shim when `mpmath` is absent."""
    try:
        import mpmath  # noqa: F401
        return False
    except ImportError:
        shim = types.ModuleType("mpmath")

        class _MP:
            dps = 15

        shim.mp = _MP()  # type: ignore[attr-defined]

        class _MPF:
            def __init__(self, dec_val: Decimal) -> None:
                self.d = dec_val

            def __truediv__(self, other: "_MPF") -> "_MPF":
                getcontext().prec = max(50, shim.mp.dps + 15)  # type: ignore[attr-defined]
                res = self.d / other.d
                getcontext().prec = shim.mp.dps  # type: ignore[attr-defined]
                return _MPF(+res)

            def __eq__(self, other: object) -> bool:
                return str(self) == str(other)

            def __repr__(self) -> str:
                return f"mpf('{self.d}')"

            def __str__(self) -> str:
                return str(self.d)

        def _mp_log(x: float | int) -> _MPF:
            getcontext().prec = max(50, shim.mp.dps + 15)  # type: ignore[attr-defined]
            return _MPF(Decimal(str(x)).ln())

        shim.log = _mp_log  # type: ignore[attr-defined]
        sys.modules["mpmath"] = shim
        return True


def _load_bfcl_environment(repo_root: Path) -> dict[str, Any]:
    used_shim = _install_mpmath_shim_if_needed()
    pkg_root = _resolve_bfcl_pkg_root(repo_root)
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))

    from bfcl_eval.constants.default_prompts import (  # type: ignore
        DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
        MAXIMUM_STEP_LIMIT,
    )
    from bfcl_eval.constants.executable_backend_config import (  # type: ignore
        MULTI_TURN_FUNC_DOC_FILE_MAPPING,
    )
    import bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils as mt_utils  # type: ignore
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # type: ignore
        multi_turn_checker,
        multi_turn_irrelevance_checker,
        response_checker,
        state_checker,
    )

    _require(MAXIMUM_STEP_LIMIT == 20, f"Expected MAXIMUM_STEP_LIMIT=20, got {MAXIMUM_STEP_LIMIT}")
    eval_root = pkg_root / "bfcl_eval"
    func_docs_by_class: dict[str, list[dict[str, Any]]] = {}
    fdoc_dir = eval_root / "data" / "multi_turn_func_doc"
    for cls_name, fn in MULTI_TURN_FUNC_DOC_FILE_MAPPING.items():
        fp = fdoc_dir / fn
        if fp.is_file():
            func_docs_by_class[cls_name] = [
                json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]

    data_by_id: dict[str, dict[str, Any]] = {}
    gt_by_id: dict[str, list[list[str]]] = {}
    for s in SPLITS:
        for ln in (eval_root / "data" / f"BFCL_v4_{s}.json").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                data_by_id[obj["id"]] = obj
        for ln in (
            eval_root / "data" / "possible_answer" / f"BFCL_v4_{s}.json"
        ).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                gt_by_id[obj["id"]] = obj["ground_truth"]

    _require(len(data_by_id) == 800, f"Expected 800 BFCL multi-turn entries, got {len(data_by_id)}")
    _require(len(gt_by_id) == 800, f"Expected 800 BFCL ground-truth entries, got {len(gt_by_id)}")
    return {
        "pkg_root": pkg_root,
        "used_mpmath_shim": used_shim,
        "max_step_limit": MAXIMUM_STEP_LIMIT,
        "holdout_user_prompt": DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
        "func_docs_by_class": func_docs_by_class,
        "data_by_id": data_by_id,
        "gt_by_id": gt_by_id,
        "mt_utils": mt_utils,
        "multi_turn_checker": multi_turn_checker,
        "multi_turn_irrelevance_checker": multi_turn_irrelevance_checker,
        "state_checker": state_checker,
        "response_checker": response_checker,
    }


def _sig_to_bfcl_calls(sig_str: str | None) -> list[str]:
    if not sig_str:
        return []
    obj = json.loads(sig_str)
    if isinstance(obj, dict) and "tool_calls" in obj:
        items = obj["tool_calls"]
    elif isinstance(obj, list):
        items = obj
    else:
        items = [obj]
    out: list[str] = []
    for it in items:
        if isinstance(it, dict) and it.get("tool") and isinstance(it.get("args"), dict):
            tname = str(it["tool"])
            arg_str = ", ".join(f"{k}={repr(v)}" for k, v in it["args"].items())
            out.append(f"{tname}({arg_str})")
    return out


def _extract_call_func_name(call_str: str) -> str:
    return call_str.split("(", 1)[0].strip()


def _public_state_snapshot(instances: dict[str, Any]) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for cname, inst in instances.items():
        snap[cname] = deepcopy(
            {k: v for k, v in vars(inst).items() if not k.startswith("_")}
        )
    return snap


def _compact_val_diff(b_val: Any, a_val: Any) -> Any:
    if type(b_val).__name__ == "Directory" and type(a_val).__name__ == "Directory":
        out_d: dict[str, Any] = {}
        if getattr(b_val, "name", None) != getattr(a_val, "name", None):
            out_d["dir_name"] = {"before": getattr(b_val, "name", None), "after": getattr(a_val, "name", None)}
        c_diff = _compact_val_diff(getattr(b_val, "contents", {}), getattr(a_val, "contents", {}))
        if c_diff:
            out_d["contents_diff"] = c_diff
        return out_d
    if isinstance(b_val, dict) and isinstance(a_val, dict):
        sub: dict[str, Any] = {}
        for k in sorted(set(b_val.keys()) | set(a_val.keys()), key=str):
            if k not in b_val:
                sub[str(k)] = {"added": a_val[k]}
            elif k not in a_val:
                sub[str(k)] = {"removed": b_val[k]}
            elif b_val[k] != a_val[k]:
                sub[str(k)] = _compact_val_diff(b_val[k], a_val[k])
        return sub
    return {"before": b_val, "after": a_val}


def _public_state_diff(
    snap_before: dict[str, dict[str, Any]],
    snap_after: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for cname in sorted(set(snap_before.keys()) | set(snap_after.keys())):
        b_cls = snap_before.get(cname, {})
        a_cls = snap_after.get(cname, {})
        for attr in sorted(set(b_cls.keys()) | set(a_cls.keys())):
            if b_cls.get(attr) != a_cls.get(attr):
                diff[f"{cname}.{attr}"] = _compact_val_diff(b_cls.get(attr), a_cls.get(attr))
    return diff


def _cleanup_mt_globals(mt_utils: Any, model_prefix: str) -> None:
    norm_prefix = re.sub(r"[-./:]", "_", model_prefix)
    for gk in list(mt_utils.__dict__.keys()):
        if gk.startswith(norm_prefix):
            del mt_utils.__dict__[gk]


def _run_calls_on_cloned_instances(
    mt_utils: Any,
    base_instances: dict[str, Any],
    func_call_list: list[str],
    initial_config: dict[str, Any],
    involved_classes: list[str],
    test_entry_id: str,
    long_context: bool,
    clone_model_name: str,
) -> tuple[list[str], dict[str, Any]]:
    cloned = deepcopy(base_instances)
    for cname, inst in cloned.items():
        iname = re.sub(
            r"[-./:]",
            "_",
            f"{clone_model_name}_eval_{test_entry_id}_{cname}_instance",
        )
        mt_utils.__dict__[iname] = inst
    try:
        exec_res, out_insts = mt_utils.execute_multi_turn_func_call(
            func_call_list=func_call_list,
            initial_config=initial_config,
            involved_classes=involved_classes,
            model_name=clone_model_name,
            test_entry_id=test_entry_id,
            long_context=long_context,
            is_evaL_run=True,
        )
        return exec_res, deepcopy(out_insts)
    finally:
        _cleanup_mt_globals(mt_utils, f"{clone_model_name}_eval_")


def classify_slot_record(
    slot_dict: dict[str, Any],
    slot_key: str,
    env: dict[str, Any],
    uid_prefix: str,
    *,
    capture_detailed_trace: bool = False,
) -> dict[str, Any]:
    """Cohort-agnostic Layer-1 + Layer-2 deterministic replay & 10-leaf classifier.

    Processes any BFCL slot JSON (`N0_4B_T037`, `Jev_Clean_NoE3_T043`, `Clef27B_Clean_NoE3_T045`)
    identically with zero cohort-conditional branches and zero function-name prefix heuristics.
    """
    mt_utils = env["mt_utils"]
    multi_turn_checker = env["multi_turn_checker"]
    multi_turn_irrelevance_checker = env["multi_turn_irrelevance_checker"]
    state_checker = env["state_checker"]
    response_checker = env["response_checker"]
    max_step_limit: int = env["max_step_limit"]

    key_parts = slot_key.split("__")
    tid = str(slot_dict.get("task_id") or key_parts[-1])
    cat = str(slot_dict.get("category") or (key_parts[0] if len(key_parts) >= 3 else tid.rsplit("_", 1)[0]))
    base_num = int(tid.rsplit("_", 1)[1])
    seed_default = int(key_parts[1][1:]) if len(key_parts) >= 3 and key_parts[1].startswith("s") and key_parts[1][1:].isdigit() else -1
    seed = int(slot_dict.get("seed", seed_default))
    interventions = int(slot_dict.get("interventions", 0))

    # Rule 1: E0_UNSCORED
    if not slot_dict.get("scored", True) or slot_dict.get("status", "ok") != "ok":
        err_txt = str(slot_dict.get("error") or "")
        if (
            "maximum context length" in err_txt
            or "131072" in err_txt
            or "max_tokens" in err_txt
            or "HTTP 400" in err_txt
        ):
            subtag = "http_400_or_context_limit"
        elif "ProbeStop" in err_txt or "outer_query_limit" in err_txt:
            subtag = "probe_stop_limit"
        else:
            subtag = "other_unscored"
        return {
            "slot_key": slot_key,
            "task_id": tid,
            "category": cat,
            "base_num": base_num,
            "seed": seed,
            "scored": False,
            "official_valid": False,
            "replay_valid": False,
            "interventions": interventions,
            "upstream_outcome": f"UNSCORED:{slot_dict.get('status')}",
            "leaf": "E0_UNSCORED",
            "subtag": subtag,
            "t_fail": None,
            "final_turn_gt20_overrun": False,
        }

    entry = env["data_by_id"][tid]
    gt = env["gt_by_id"][tid]
    n_turns = len(gt)
    long_ctx = "long_context" in cat or "composite" in cat
    official_valid = bool(slot_dict.get("official_valid", False))

    turns_decoded: list[list[list[str]]] = []
    cur_turn: list[list[str]] = []
    step_in_turn = 0
    force_term_gt20 = False
    for st in slot_dict["step_traces"]:
        kind = st.get("chosen_kind") or st.get("draft_a0_kind")
        sig = st["chosen_sig"] if "chosen_sig" in st else st.get("draft_a0_sig")
        if kind == "tool_call":
            step_in_turn += 1
            if step_in_turn > max_step_limit:
                turns_decoded.append(cur_turn)
                force_term_gt20 = True
                break
            calls = _sig_to_bfcl_calls(sig)
            if calls:
                cur_turn.append(calls)
            else:
                turns_decoded.append(cur_turn)
                cur_turn = []
                step_in_turn = 0
        else:
            turns_decoded.append(cur_turn)
            cur_turn = []
            step_in_turn = 0

    # Rule 3: N1_FORCE_TERMINATED (`eval_runner.py:200` turn-count mismatch gate)
    if len(turns_decoded) != n_turns:
        _require(
            official_valid is False,
            f"Parity mismatch on {slot_key}: len(turns_decoded)={len(turns_decoded)} != {n_turns} but official_valid=True",
        )
        t_eval_n1 = max(0, len(turns_decoded) - 1)
        out_n1: dict[str, Any] = {
            "slot_key": slot_key,
            "task_id": tid,
            "category": cat,
            "base_num": base_num,
            "seed": seed,
            "scored": True,
            "official_valid": official_valid,
            "replay_valid": False,
            "interventions": interventions,
            "upstream_outcome": "multi_turn:force_terminated",
            "leaf": "N1_FORCE_TERMINATED",
            "subtag": "nonfinal_gt20_overrun" if force_term_gt20 else "turn_shortfall",
            "t_fail": t_eval_n1,
            "final_turn_gt20_overrun": False,
        }
        if capture_detailed_trace:
            out_n1["detailed_trace"] = _build_detailed_trace_bundle(
                turns_decoded=turns_decoded,
                gt=gt,
                entry=entry,
                cat=cat,
                t_eval=t_eval_n1,
                upstream_outcome="multi_turn:force_terminated",
                native_checker_details={"decoded_turn_count": len(turns_decoded), "gt_turn_count": n_turns},
                env=env,
                uid_prefix=f"{uid_prefix}_detn1",
            )
        return out_n1

    # Upstream multi_turn_checker ground-truth reference check
    um_up = f"{uid_prefix}_up"
    try:
        up_res = multi_turn_checker(turns_decoded, gt, entry, cat, um_up)
    finally:
        _cleanup_mt_globals(mt_utils, f"{um_up}_")

    replay_valid = bool(up_res["valid"])
    _require(
        replay_valid == official_valid,
        f"Boolean parity mismatch on {slot_key}: replay_valid={replay_valid} != official_valid={official_valid}",
    )
    up_outcome = "PASS" if replay_valid else str(up_res["error_type"])
    final_turn_gt20_overrun = bool(force_term_gt20)

    # Step-by-step twin execution on isolated model + GT backend instances
    um_m = f"{uid_prefix}_m"
    um_g = f"{uid_prefix}_g"
    try:
        _, m_insts = mt_utils.execute_multi_turn_func_call(
            [], entry["initial_config"], entry["involved_classes"], um_m, tid, long_ctx, True
        )
        _, g_insts = mt_utils.execute_multi_turn_func_call(
            [], entry["initial_config"], entry["involved_classes"], um_g, tid, long_ctx, True
        )
        all_m_res: list[str] = []
        m_before_snaps: list[dict[str, dict[str, Any]]] = []
        m_after_snaps: list[dict[str, dict[str, Any]]] = []
        m_end_clones: list[dict[str, Any]] = []
        m_step_clones: list[list[dict[str, Any]]] = []
        g_end_clones: list[dict[str, Any]] = []
        gt_state_funcs_by_t: list[set[str]] = []

        tr_outcome = "PASS"
        t_fail: int | None = None
        fail_checker_details: dict[str, Any] = {}

        for ti, (m_steps, g_calls) in enumerate(zip(turns_decoded, gt)):
            m_before_snaps.append(_public_state_snapshot(m_insts))
            step_clones_t: list[dict[str, Any]] = []
            for sc in m_steps:
                sr, m_insts = mt_utils.execute_multi_turn_func_call(
                    sc, entry["initial_config"], entry["involved_classes"], um_m, tid, long_ctx, True
                )
                all_m_res.extend(sr)
                step_clones_t.append(deepcopy(m_insts))
            m_step_clones.append(step_clones_t)
            m_after_snaps.append(_public_state_snapshot(m_insts))
            m_end_clones.append(deepcopy(m_insts))

            g_res_t: list[str] = []
            st_funcs_t: set[str] = set()
            for gc in g_calls:
                sb = _public_state_snapshot(g_insts)
                gr1, g_insts = mt_utils.execute_multi_turn_func_call(
                    [gc], entry["initial_config"], entry["involved_classes"], um_g, tid, long_ctx, True
                )
                sa = _public_state_snapshot(g_insts)
                g_res_t.extend(gr1)
                if sa != sb:
                    st_funcs_t.add(_extract_call_func_name(gc))
            g_end_clones.append(deepcopy(g_insts))
            gt_state_funcs_by_t.append(st_funcs_t)

            if tr_outcome == "PASS":
                if len(g_calls) > 0 and (not m_steps or mt_utils.is_empty_execute_response(m_steps)):
                    tr_outcome = "multi_turn:empty_turn_model_response"
                    t_fail = ti
                    fail_checker_details = {"empty_turn_index": ti}
                elif len(g_calls) > 0:
                    sc_res = state_checker(m_insts, g_insts)
                    if not sc_res["valid"]:
                        tr_outcome = "multi_turn:instance_state_mismatch"
                        t_fail = ti
                        fail_checker_details = {
                            "error_message": sc_res["error_message"],
                            "differences": deepcopy(sc_res["details"]["differences"]),
                        }
                    else:
                        rc_res = response_checker(all_m_res, g_res_t, ti)
                        if not rc_res["valid"]:
                            tr_outcome = "multi_turn:execution_response_mismatch"
                            t_fail = ti
                            fail_checker_details = {
                                "error_message": rc_res["error_message"],
                                "missing_items": deepcopy(rc_res["details"]["missing_items"]),
                                "ground_truth_response": deepcopy(
                                    rc_res["details"]["ground_truth_response (only the current turn)"]
                                ),
                            }
    finally:
        _cleanup_mt_globals(mt_utils, f"{um_m}_")
        _cleanup_mt_globals(mt_utils, f"{um_g}_")

    _require(
        tr_outcome == up_outcome,
        f"Step-tracer outcome mismatch on {slot_key}: {tr_outcome} != {up_outcome}",
    )

    # Rule 2: PASS
    if up_outcome == "PASS":
        irrel = multi_turn_irrelevance_checker(turns_decoded, gt)
        if irrel["valid"]:
            subtag = "irrel_clean"
        else:
            any_emp_mut = any(
                len(gt[ti]) == 0 and len(turns_decoded[ti]) > 0 and m_after_snaps[ti] != m_before_snaps[ti]
                for ti in range(n_turns)
            )
            subtag = "irrel_early_state_reconciled" if any_emp_mut else "irrel_benign_public_unchanged"
        leaf = "PASS"
        t_eval_final = max(ti for ti, g in enumerate(gt) if len(g) > 0)
    elif up_outcome == "multi_turn:empty_turn_model_response":
        _require(t_fail is not None, f"Missing t_fail on {slot_key}")
        # Rule 4 vs Rule 5: N2a_RESTORE_INERTIA vs N2b_ACTIVE_EMPTY_TURN
        if cat == "multi_turn_miss_func" and t_fail == min(int(k) for k in entry["missed_function"].keys()):
            leaf = "N2a_RESTORE_INERTIA"
            subtag = "first_restoration_turn_empty"
        else:
            leaf = "N2b_ACTIVE_EMPTY_TURN"
            subtag = "miss_func_other_turn_empty" if cat == "multi_turn_miss_func" else "active_turn_empty"
        t_eval_final = t_fail
    elif up_outcome == "multi_turn:instance_state_mismatch":
        _require(t_fail is not None, f"Missing t_fail on {slot_key}")
        t_eval_final = t_fail
        # Rule 6: N3a_EMPTY_TURN_DIRTY_WRITE (counterfactual GT replay on isolated deepcopy)
        n3a_trigger_turn: int | None = None
        for t0_i in range(t_fail):
            if len(gt[t0_i]) == 0 and m_after_snaps[t0_i] != m_before_snaps[t0_i]:
                cur_cl = m_end_clones[t0_i]
                for tr_i in range(t0_i + 1, t_fail + 1):
                    if gt[tr_i]:
                        _, cur_cl = _run_calls_on_cloned_instances(
                            mt_utils=mt_utils,
                            base_instances=cur_cl,
                            func_call_list=gt[tr_i],
                            initial_config=entry["initial_config"],
                            involved_classes=entry["involved_classes"],
                            test_entry_id=tid,
                            long_context=long_ctx,
                            clone_model_name=f"{uid_prefix}_cf_{t0_i}_{tr_i}",
                        )
                if not state_checker(cur_cl, g_end_clones[t_fail])["valid"]:
                    n3a_trigger_turn = t0_i
                    break

        pred_funcs_t = {
            _extract_call_func_name(c) for stp in turns_decoded[t_fail] for c in stp
        }
        gt_state_funcs_t = gt_state_funcs_by_t[t_fail]
        overwrote_step: int | None = None
        for s_idx in range(1, len(turns_decoded[t_fail])):
            if state_checker(m_step_clones[t_fail][s_idx - 1], g_end_clones[t_fail])["valid"]:
                overwrote_step = s_idx - 1
                break

        if n3a_trigger_turn is not None:
            leaf = "N3a_EMPTY_TURN_DIRTY_WRITE"
            subtag = f"dirty_empty_turn_{n3a_trigger_turn}"
        elif (gt_state_funcs_t - pred_funcs_t) != set():
            # Rule 7: N3b_MISSING_STATE_TOOL
            leaf = "N3b_MISSING_STATE_TOOL"
            subtag = "partial_chain" if (pred_funcs_t & gt_state_funcs_t) != set() else "disjoint_wrong_tool"
        elif overwrote_step is not None:
            # Rule 8: N3c_POST_GOAL_OVERWRITE
            leaf = "N3c_POST_GOAL_OVERWRITE"
            subtag = f"matched_after_step_{overwrote_step}_then_overwritten"
        else:
            # Rule 9: N3d_INNER_PARAM_OR_ORDER_ERR
            leaf = "N3d_INNER_PARAM_OR_ORDER_ERR"
            subtag = "param_or_order_mismatch"
    elif up_outcome == "multi_turn:execution_response_mismatch":
        _require(t_fail is not None, f"Missing t_fail on {slot_key}")
        t_eval_final = t_fail
        gt_all_f = {_extract_call_func_name(c) for c in gt[t_fail]}
        pred_cum_f = {
            _extract_call_func_name(c)
            for ti in range(t_fail + 1)
            for stp in turns_decoded[ti]
            for c in stp
        }
        # Rule 10a vs 10b: N4a_MISSING_QUERY_TOOL vs N4b_QUERY_ARG_MISMATCH
        if (gt_all_f - pred_cum_f) != set():
            leaf = "N4a_MISSING_QUERY_TOOL"
            subtag = "missing_query_func"
        else:
            leaf = "N4b_QUERY_ARG_MISMATCH"
            subtag = "query_arg_or_precision_mismatch"
    else:
        raise RuntimeError(f"T054_CLEAN_TRACK_B_ERROR: Unhandled upstream outcome {up_outcome} on {slot_key}")

    result: dict[str, Any] = {
        "slot_key": slot_key,
        "task_id": tid,
        "category": cat,
        "base_num": base_num,
        "seed": seed,
        "scored": True,
        "official_valid": official_valid,
        "replay_valid": replay_valid,
        "interventions": interventions,
        "upstream_outcome": up_outcome,
        "leaf": leaf,
        "subtag": subtag,
        "t_fail": t_fail,
        "final_turn_gt20_overrun": final_turn_gt20_overrun,
    }
    if capture_detailed_trace:
        result["detailed_trace"] = _build_detailed_trace_bundle(
            turns_decoded=turns_decoded,
            gt=gt,
            entry=entry,
            cat=cat,
            t_eval=t_eval_final,
            upstream_outcome=up_outcome,
            native_checker_details=fail_checker_details,
            env=env,
            uid_prefix=f"{uid_prefix}_det",
        )
    return result


def _unlocked_tools_at_turn(
    entry: dict[str, Any],
    t_eval: int,
    func_docs_by_class: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    held_out_after_t: set[str] = set()
    for k_str, fn_list in entry.get("missed_function", {}).items():
        if int(k_str) > t_eval:
            held_out_after_t.update(fn_list)
    tools_out: list[dict[str, Any]] = []
    for cls_name in entry["involved_classes"]:
        for doc in func_docs_by_class.get(cls_name, []):
            fname = str(doc["name"])
            if fname in held_out_after_t:
                continue
            params = doc.get("parameters", {})
            props = list((params.get("properties") or {}).keys())
            req = list(params.get("required") or [])
            tools_out.append(
                {
                    "name": fname,
                    "required_params": req,
                    "optional_params": [p for p in props if p not in req],
                }
            )
    return tools_out


def _user_messages_up_to_turn(
    entry: dict[str, Any],
    t_eval: int,
    holdout_prompt: str,
) -> list[dict[str, Any]]:
    missed_map = entry.get("missed_function", {})
    turns_out: list[dict[str, Any]] = []
    for ti in range(t_eval + 1):
        raw_msgs = entry["question"][ti]
        if len(raw_msgs) == 0 and str(ti) in missed_map:
            text = holdout_prompt
        else:
            text = "\n".join(str(m.get("content", "")) for m in raw_msgs)
        turns_out.append({"turn_index": ti, "user_message": text})
    return turns_out


def _build_detailed_trace_bundle(
    *,
    turns_decoded: list[list[list[str]]],
    gt: list[list[str]],
    entry: dict[str, Any],
    cat: str,
    t_eval: int,
    upstream_outcome: str,
    native_checker_details: dict[str, Any],
    env: dict[str, Any],
    uid_prefix: str,
) -> dict[str, Any]:
    """Construct strictly separated Section A (pre-step public prefix) and Section B (turn & checker diff)."""
    mt_utils = env["mt_utils"]
    tid = str(entry["id"])
    long_ctx = "long_context" in cat or "composite" in cat

    um_m = f"{uid_prefix}_bm"
    um_g = f"{uid_prefix}_bg"
    try:
        _, m_insts = mt_utils.execute_multi_turn_func_call(
            [], entry["initial_config"], entry["involved_classes"], um_m, tid, long_ctx, True
        )
        _, g_insts = mt_utils.execute_multi_turn_func_call(
            [], entry["initial_config"], entry["involved_classes"], um_g, tid, long_ctx, True
        )

        prior_turns_a: list[dict[str, Any]] = []
        empty_gt_clones_b: list[tuple[int, list[str], dict[str, Any], dict[str, Any]]] = []
        prior_empty_gt_b: list[dict[str, Any]] = []
        trace_steps_b: list[dict[str, Any]] = []
        gt_at_t_eval_b: list[dict[str, Any]] = []

        max_turn_to_run = min(t_eval, len(turns_decoded) - 1) if turns_decoded else -1
        for ti in range(max_turn_to_run + 1):
            t_before = _public_state_snapshot(m_insts)
            step_records: list[dict[str, Any]] = []
            for s_idx, sc in enumerate(turns_decoded[ti]):
                s_before = _public_state_snapshot(m_insts)
                s_outs, m_insts = mt_utils.execute_multi_turn_func_call(
                    sc, entry["initial_config"], entry["involved_classes"], um_m, tid, long_ctx, True
                )
                s_after = _public_state_snapshot(m_insts)
                if ti < t_eval:
                    step_records.append(
                        {
                            "step_index": s_idx,
                            "decoded_calls": list(sc),
                            "tool_outputs": list(s_outs),
                        }
                    )
                elif ti == t_eval:
                    trace_steps_b.append(
                        {
                            "step_index": s_idx,
                            "decoded_calls": list(sc),
                            "tool_outputs": list(s_outs),
                            "public_state_diff_on_step": _public_state_diff(s_before, s_after),
                        }
                    )
            t_after = _public_state_snapshot(m_insts)
            if ti < t_eval:
                prior_turns_a.append(
                    {
                        "turn_index": ti,
                        "steps": step_records,
                    }
                )
                if len(gt[ti]) == 0:
                    empty_gt_clones_b.append(
                        (
                            ti,
                            [c for stp in turns_decoded[ti] for c in stp],
                            _public_state_diff(t_before, t_after),
                            deepcopy(m_insts),
                        )
                    )

        for ti in range(t_eval + 1):
            for gc in gt[ti]:
                gb = _public_state_snapshot(g_insts)
                g_out, g_insts = mt_utils.execute_multi_turn_func_call(
                    [gc], entry["initial_config"], entry["involved_classes"], um_g, tid, long_ctx, True
                )
                ga = _public_state_snapshot(g_insts)
                if ti == t_eval:
                    gt_at_t_eval_b.append(
                        {
                            "gt_call": gc,
                            "gt_output": g_out[0] if g_out else "",
                            "public_state_diff": _public_state_diff(gb, ga),
                        }
                    )

        state_checker = env["state_checker"]
        for ti, calls_t0, diff_t0, m_clone_t0 in empty_gt_clones_b:
            dooms_t_eval = False
            if diff_t0:
                cur_cl = m_clone_t0
                for tr_i in range(ti + 1, t_eval + 1):
                    if gt[tr_i]:
                        _, cur_cl = _run_calls_on_cloned_instances(
                            mt_utils=mt_utils,
                            base_instances=cur_cl,
                            func_call_list=gt[tr_i],
                            initial_config=entry["initial_config"],
                            involved_classes=entry["involved_classes"],
                            test_entry_id=tid,
                            long_context=long_ctx,
                            clone_model_name=f"{uid_prefix}_bcf_{ti}_{tr_i}",
                        )
                dooms_t_eval = not bool(state_checker(cur_cl, g_insts)["valid"])
            prior_empty_gt_b.append(
                {
                    "turn_index": ti,
                    "decoded_calls": calls_t0,
                    "public_state_diff_on_t0": diff_t0,
                    "unoverwritten_at_t_eval": dooms_t_eval,
                }
            )
    finally:
        _cleanup_mt_globals(mt_utils, f"{um_m}_")
        _cleanup_mt_globals(mt_utils, f"{um_g}_")

    section_a = {
        "t_eval": t_eval,
        "unlocked_tools_at_t_eval": _unlocked_tools_at_turn(
            entry, t_eval, env["func_docs_by_class"]
        ),
        "user_turns_0_to_t_eval": _user_messages_up_to_turn(
            entry, t_eval, env["holdout_user_prompt"]
        ),
        "prior_turns_0_to_t_eval_minus_1": prior_turns_a,
    }
    section_b = {
        "category": cat,
        "t_eval": t_eval,
        "decoded_turn_count": len(turns_decoded),
        "gt_turn_count": len(gt),
        "upstream_outcome": upstream_outcome,
        "trace_steps_on_t_eval": trace_steps_b,
        "prior_empty_gt_turn_state_diffs": prior_empty_gt_b,
        "native_checker_details": native_checker_details,
        "gt_at_t_eval": gt_at_t_eval_b,
    }
    return {"section_A": section_a, "section_B": section_b}


def _assert_zero_forbidden_tokens(text: str, artifact_label: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tok in FORBIDDEN_BLIND_TOKENS:
        c = text.count(tok)
        counts[tok] = c
        _require(
            c == 0,
            f"Forbidden token '{tok}' appeared {c} time(s) in blinded artifact {artifact_label}",
        )
    return counts


def _summarize_cohort(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    _require(len(records) == 600, f"Expected 600 records, got {len(records)}")
    leaf_counts = Counter(r["leaf"] for r in records.values())
    up_counts = Counter(r["upstream_outcome"] for r in records.values() if r["scored"])
    subtag_counts = Counter(f"{r['leaf']}::{r['subtag']}" for r in records.values())
    by_split: dict[str, dict[str, int]] = {}
    for s in SPLITS:
        c_s = Counter(r["leaf"] for r in records.values() if r["category"] == s)
        by_split[s] = {lf: int(c_s.get(lf, 0)) for lf in CANONICAL_LEAVES if c_s.get(lf, 0) > 0}

    scored_n = sum(1 for r in records.values() if r["scored"])
    # Exact roll-up invariants (`WB-02`)
    _require(
        leaf_counts["PASS"] == up_counts["PASS"],
        f"Roll-up mismatch on PASS: {leaf_counts['PASS']} != {up_counts['PASS']}",
    )
    _require(
        leaf_counts["N1_FORCE_TERMINATED"] == up_counts["multi_turn:force_terminated"],
        "Roll-up mismatch on multi_turn:force_terminated",
    )
    _require(
        leaf_counts["N2a_RESTORE_INERTIA"] + leaf_counts["N2b_ACTIVE_EMPTY_TURN"]
        == up_counts["multi_turn:empty_turn_model_response"],
        "Roll-up mismatch on multi_turn:empty_turn_model_response",
    )
    _require(
        leaf_counts["N3a_EMPTY_TURN_DIRTY_WRITE"]
        + leaf_counts["N3b_MISSING_STATE_TOOL"]
        + leaf_counts["N3c_POST_GOAL_OVERWRITE"]
        + leaf_counts["N3d_INNER_PARAM_OR_ORDER_ERR"]
        == up_counts["multi_turn:instance_state_mismatch"],
        "Roll-up mismatch on multi_turn:instance_state_mismatch",
    )
    _require(
        leaf_counts["N4a_MISSING_QUERY_TOOL"] + leaf_counts["N4b_QUERY_ARG_MISMATCH"]
        == up_counts["multi_turn:execution_response_mismatch"],
        "Roll-up mismatch on multi_turn:execution_response_mismatch",
    )
    _require(
        sum(leaf_counts[lf] for lf in SCORED_Q1_LEAVES) == scored_n,
        "Scored leaves do not sum to scored_n",
    )

    final_turn_gt20_slots = sorted(
        k for k, r in records.items() if r.get("final_turn_gt20_overrun")
    )
    final_turn_gt20_leaves = {k: str(records[k]["leaf"]) for k in final_turn_gt20_slots}
    return {
        "total_slots": 600,
        "scored_slots": scored_n,
        "unscored_slots": int(leaf_counts["E0_UNSCORED"]),
        "itt_pass": int(leaf_counts["PASS"]),
        "itt_pass_rate": round(leaf_counts["PASS"] / 600.0, 6),
        "upstream_scored_counts": dict(sorted(up_counts.items())),
        "leaf_counts": {lf: int(leaf_counts.get(lf, 0)) for lf in CANONICAL_LEAVES},
        "subtag_counts": dict(sorted(subtag_counts.items())),
        "by_split_leaf_counts": by_split,
        "final_turn_gt20_overrun_count": len(final_turn_gt20_slots),
        "final_turn_gt20_overrun_slots": final_turn_gt20_slots,
        "final_turn_gt20_overrun_leaves": final_turn_gt20_leaves,
    }


def _compute_paired_transitions(
    base_records: dict[str, dict[str, Any]],
    treat_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    keys = sorted(base_records.keys())
    _require(keys == sorted(treat_records.keys()), "Mismatched slot keys between paired cohorts")

    def _slice_summary(pair_keys: list[str]) -> dict[str, Any]:
        quad = Counter()
        quad_int_ge1 = Counter()
        quad_int_eq0 = Counter()
        matrix: Counter[str] = Counter()
        matrix_int_ge1: Counter[str] = Counter()
        matrix_int_eq0: Counter[str] = Counter()
        helped_from = Counter()
        helped_from_int_ge1 = Counter()
        helped_from_int_eq0 = Counter()
        hurt_to = Counter()
        hurt_to_int_ge1 = Counter()
        hurt_to_int_eq0 = Counter()
        both_fail_pairs = Counter()
        both_fail_int_ge1 = Counter()
        both_fail_int_eq0 = Counter()

        for k in pair_keys:
            rb, rt = base_records[k], treat_records[k]
            lb, lt = rb["leaf"], rt["leaf"]
            int_ge1 = int(rt["interventions"]) >= 1
            edge = f"{lb} -> {lt}"
            matrix[edge] += 1
            if int_ge1:
                matrix_int_ge1[edge] += 1
            else:
                matrix_int_eq0[edge] += 1
            if lb == "PASS" and lt == "PASS":
                q = "both_pass"
            elif lb != "PASS" and lt == "PASS":
                q = "helped"
                helped_from[lb] += 1
                if int_ge1:
                    helped_from_int_ge1[lb] += 1
                else:
                    helped_from_int_eq0[lb] += 1
            elif lb == "PASS" and lt != "PASS":
                q = "hurt"
                hurt_to[lt] += 1
                if int_ge1:
                    hurt_to_int_ge1[lt] += 1
                else:
                    hurt_to_int_eq0[lt] += 1
            else:
                q = "both_fail"
                both_fail_pairs[edge] += 1
                if int_ge1:
                    both_fail_int_ge1[edge] += 1
                else:
                    both_fail_int_eq0[edge] += 1
            quad[q] += 1
            if int_ge1:
                quad_int_ge1[q] += 1
            else:
                quad_int_eq0[q] += 1

        return {
            "pair_count": len(pair_keys),
            "quadrants_all": dict(sorted(quad.items())),
            "quadrants_interventions_ge1": dict(sorted(quad_int_ge1.items())),
            "quadrants_interventions_eq0_sampling_drift": dict(sorted(quad_int_eq0.items())),
            "helped_origin_leaf_all": dict(sorted(helped_from.items())),
            "helped_origin_leaf_interventions_ge1": dict(sorted(helped_from_int_ge1.items())),
            "helped_origin_leaf_interventions_eq0": dict(sorted(helped_from_int_eq0.items())),
            "hurt_destination_leaf_all": dict(sorted(hurt_to.items())),
            "hurt_destination_leaf_interventions_ge1": dict(sorted(hurt_to_int_ge1.items())),
            "hurt_destination_leaf_interventions_eq0": dict(sorted(hurt_to_int_eq0.items())),
            "top_both_fail_transitions": dict(both_fail_pairs.most_common(15)),
            "top_both_fail_transitions_interventions_ge1": dict(both_fail_int_ge1.most_common(15)),
            "top_both_fail_transitions_interventions_eq0": dict(both_fail_int_eq0.most_common(15)),
            "full_transition_edges": dict(sorted(matrix.items())),
            "full_transition_edges_interventions_ge1": dict(sorted(matrix_int_ge1.items())),
            "full_transition_edges_interventions_eq0": dict(sorted(matrix_int_eq0.items())),
        }

    doubly_scored = [k for k in keys if base_records[k]["scored"] and treat_records[k]["scored"]]
    non_doubly_scored = [k for k in keys if not (base_records[k]["scored"] and treat_records[k]["scored"])]
    uncontam_doubly_scored = [
        k for k in doubly_scored if int(base_records[k]["base_num"]) not in T042_EXCLUDED_BASE_NUMS
    ]

    return {
        "itt_600": _slice_summary(keys),
        "doubly_scored": _slice_summary(doubly_scored),
        "non_doubly_scored_count": len(non_doubly_scored),
        "non_doubly_scored_edges": dict(
            sorted(
                Counter(
                    f"{base_records[k]['leaf']} -> {treat_records[k]['leaf']}"
                    for k in non_doubly_scored
                ).items()
            )
        ),
        "uncontaminated_doubly_scored_excl_t042_25_scenarios": _slice_summary(uncontam_doubly_scored),
    }


def _render_markdown_packet(pairs_payload: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Blinded 48-Pair Trajectory Evidence Packet (`T-054`)",
        "",
        "- Pair count: `48` (`96` traces: `Trace_X` and `Trace_Y` randomized independently per pair)",
        "- Follow `blind_rater_rubric.md`: score `Q2` strictly from **Section A** first, then score `Q1` from **Section B**.",
        "",
    ]
    for item in pairs_payload:
        pid = item["pair_id"]
        lines.append(f"## {pid}")
        for t_label in ("Trace_X", "Trace_Y"):
            tr = item[t_label]
            sa = tr["section_A"]
            sb = tr["section_B"]
            lines.append(f"### {pid} — {t_label}")
            lines.append(
                f"- **Section A (`Q2` Pre-Step Prefix)**: `t_eval={sa['t_eval']}`"
            )
            lines.append(
                f"  - Unlocked tools at `t_eval` (`name`, `required_params`, `optional_params`): "
                f"{json.dumps(sa['unlocked_tools_at_t_eval'], ensure_ascii=False)}"
            )
            for u in sa["user_turns_0_to_t_eval"]:
                lines.append(f"  - User Turn `{u['turn_index']}`: {json.dumps(u['user_message'], ensure_ascii=False)}")
            if sa["prior_turns_0_to_t_eval_minus_1"]:
                for pt in sa["prior_turns_0_to_t_eval_minus_1"]:
                    lines.append(
                        f"  - Prior Turn `{pt['turn_index']}` steps & outputs: "
                        f"{json.dumps(pt['steps'], ensure_ascii=False, default=str)}"
                    )
            lines.append(
                f"- **Section B (`Q1` Turn & Checker Diff)**: `category={sb['category']}`, `upstream_outcome={sb['upstream_outcome']}`, "
                f"`decoded_turns={sb['decoded_turn_count']}/{sb['gt_turn_count']}`"
            )
            lines.append(
                f"  - `t_eval` steps, outputs & public-state diffs: "
                f"{json.dumps(sb['trace_steps_on_t_eval'], ensure_ascii=False, default=str)}"
            )
            lines.append(
                f"  - `GT[t_eval]` calls, outputs & public-state diffs: "
                f"{json.dumps(sb['gt_at_t_eval'], ensure_ascii=False, default=str)}"
            )
            if sb["prior_empty_gt_turn_state_diffs"]:
                lines.append(
                    f"  - Prior empty-GT turn state diffs: "
                    f"{json.dumps(sb['prior_empty_gt_turn_state_diffs'], ensure_ascii=False, default=str)}"
                )
            if sb["native_checker_details"]:
                lines.append(
                    f"  - Native checker details (raw `differences` / `missing_items`): "
                    f"{json.dumps(sb['native_checker_details'], ensure_ascii=False, default=str)}"
                )
            lines.append("")
    return "\n".join(lines)


def _render_user_spot_check_8_pairs(
    pairs_payload: list[dict[str, Any]],
    key_entries: list[dict[str, Any]],
) -> str:
    """Render a compact 8-pair (2 per stratum) spot-check card for rapid human verification."""
    key_by_id = {e["pair_id"]: e for e in key_entries}
    picked_ids: list[str] = []
    seen_per_st: Counter[str] = Counter()
    for e in key_entries:
        st = e["stratum"]
        if seen_per_st[st] < 2:
            seen_per_st[st] += 1
            picked_ids.append(e["pair_id"])
    _require(len(picked_ids) == 8, f"Expected 8 spot-check pairs, got {len(picked_ids)}")

    pair_by_id = {p["pair_id"]: p for p in pairs_payload}
    lines: list[str] = [
        "# T-054 人工快速抽检卡（8 对代表性匿名轨迹 · 每层 2 对）",
        "",
        "- **用途**：供用户用 3–5 分钟直观抽检匿名证据卡（Section A / Section B）与可观察行为现象是否吻合。",
        "- **单字符填写码（若需人工复核批注）**：`A` = 同意当前双盲/程序归因；`Q` = 对某对归因存疑需展开讨论。",
        "",
        "| Pair ID | Trace | `category` | `t_eval` | `upstream_outcome` | `t_eval` 实际调用步骤摘要 | `GT[t_eval]` 参考调用 | 抽检短码 (`A`/`Q`) |",
        "| :--- | :---: | :--- | :---: | :--- | :--- | :--- | :---: |",
    ]
    for pid in picked_ids:
        p = pair_by_id[pid]
        _ = key_by_id[pid]
        for t_label in ("Trace_X", "Trace_Y"):
            sa = p[t_label]["section_A"]
            sb = p[t_label]["section_B"]
            steps_s = "; ".join(
                ", ".join(stp["decoded_calls"]) for stp in sb["trace_steps_on_t_eval"]
            ) or "(0 tool calls)"
            if len(steps_s) > 95:
                steps_s = steps_s[:92] + "..."
            gt_s = ", ".join(g["gt_call"] for g in sb["gt_at_t_eval"]) or "(empty GT)"
            if len(gt_s) > 85:
                gt_s = gt_s[:82] + "..."
            steps_clean = steps_s.replace("|", "\\|")
            gt_clean = gt_s.replace("|", "\\|")
            lines.append(
                f"| `{pid}` | `{t_label}` | `{sb['category']}` | `{sa['t_eval']}` | "
                f"`{sb['upstream_outcome']}` | `{steps_clean}` | `{gt_clean}` | ` ` |"
            )
    lines.append("")
    return "\n".join(lines)


def run_layer12_and_export(out_dir: Path) -> dict[str, Any]:
    env = _load_bfcl_environment(REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    records_by_cohort: dict[str, dict[str, dict[str, Any]]] = {}
    raw_slots_by_cohort: dict[str, dict[str, dict[str, Any]]] = {}
    cohort_summaries: dict[str, Any] = {}

    for cname, sdir in COHORT_SLOT_DIRS:
        _require(sdir.is_dir(), f"Missing cohort slot directory: {sdir}")
        files = sorted(sdir.glob("*.json"))
        _require(len(files) == 600, f"Expected 600 slot files in {sdir}, got {len(files)}")
        c_recs: dict[str, dict[str, Any]] = {}
        c_raw: dict[str, dict[str, Any]] = {}
        for idx, fp in enumerate(files):
            slot_key = fp.stem
            raw_d = json.loads(fp.read_text(encoding="utf-8"))
            c_raw[slot_key] = raw_d
            c_recs[slot_key] = classify_slot_record(
                raw_d,
                slot_key,
                env,
                uid_prefix=f"t054_{cname}_{idx}",
                capture_detailed_trace=False,
            )
        records_by_cohort[cname] = c_recs
        raw_slots_by_cohort[cname] = c_raw
        cohort_summaries[cname] = _summarize_cohort(c_recs)

    total_scored = sum(cs["scored_slots"] for cs in cohort_summaries.values())
    _require(total_scored == 1780, f"Expected 1,780 scored slots across 3 cohorts, got {total_scored}")

    n0_recs = records_by_cohort["N0_4B_T037"]
    jev_recs = records_by_cohort["Jev_Clean_NoE3_T043"]
    clef_recs = records_by_cohort["Clef27B_Clean_NoE3_T045"]

    paired_n0_to_jev = _compute_paired_transitions(n0_recs, jev_recs)
    paired_n0_to_clef = _compute_paired_transitions(n0_recs, clef_recs)

    # Stratified cross-scenario independent sampling (`D2`, fixed seed 20261202)
    _require(len(T042_EXCLUDED_BASE_NUMS) == 25, f"Expected 25 T-042 scenarios, got {len(T042_EXCLUDED_BASE_NUMS)}")
    pop_all_counts: Counter[str] = Counter()
    pop_uncontam_counts: Counter[str] = Counter()
    uncontam_candidates_by_stratum: dict[str, list[tuple[str, int]]] = {
        st: [] for st, _ in SAMPLED_STRATA_QUOTAS
    }

    for k in sorted(n0_recs.keys()):
        r0, rj = n0_recs[k], jev_recs[k]
        if not (r0["scored"] and rj["scored"]):
            continue
        v0, vj = r0["replay_valid"], rj["replay_valid"]
        int_ge1 = int(rj["interventions"]) >= 1
        bnum = int(r0["base_num"])
        if v0 and not vj:
            st = "hurt_int_ge1" if int_ge1 else "hurt_int_eq0"
        elif (not v0) and vj:
            st = "helped_int_ge1" if int_ge1 else "helped_int_eq0"
        elif (not v0) and (not vj):
            st = "both_fail"
        else:
            st = "both_pass"
        pop_all_counts[st] += 1
        if bnum not in T042_EXCLUDED_BASE_NUMS:
            pop_uncontam_counts[st] += 1
            if st in uncontam_candidates_by_stratum:
                uncontam_candidates_by_stratum[st].append((k, bnum))

    rng_pairs = random.Random(SAMPLE_SEED_PAIRS)
    used_base_nums: set[int] = set()
    sampled_tuples: list[tuple[str, str, int]] = []
    for st, quota in SAMPLED_STRATA_QUOTAS:
        cands = [
            (k, bnum)
            for k, bnum in uncontam_candidates_by_stratum[st]
            if bnum not in used_base_nums
        ]
        rng_pairs.shuffle(cands)
        picked: list[tuple[str, str, int]] = []
        for k, bnum in cands:
            if bnum not in used_base_nums:
                used_base_nums.add(bnum)
                picked.append((st, k, bnum))
                if len(picked) == quota:
                    break
        _require(
            len(picked) == quota,
            f"Stratum {st} only yielded {len(picked)} distinct scenarios < target {quota}",
        )
        sampled_tuples.extend(picked)

    _require(len(sampled_tuples) == 48, f"Expected 48 sampled pairs, got {len(sampled_tuples)}")
    _require(len(used_base_nums) == 48, f"Expected 48 distinct base_nums, got {len(used_base_nums)}")
    _require(
        used_base_nums.isdisjoint(T042_EXCLUDED_BASE_NUMS),
        "Sampled base_nums overlapped T042_EXCLUDED_BASE_NUMS",
    )

    rng_xy = random.Random(SAMPLE_SEED_XY)
    pairs_blind_payload: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []

    for p_idx, (st, slot_key, bnum) in enumerate(sampled_tuples, start=1):
        pair_id = f"PAIR_{p_idx:02d}"
        swap_xy = rng_xy.choice([False, True])

        det_n0 = classify_slot_record(
            raw_slots_by_cohort["N0_4B_T037"][slot_key],
            slot_key,
            env,
            uid_prefix=f"t054_pkt_n0_{p_idx}",
            capture_detailed_trace=True,
        )
        det_jev = classify_slot_record(
            raw_slots_by_cohort["Jev_Clean_NoE3_T043"][slot_key],
            slot_key,
            env,
            uid_prefix=f"t054_pkt_jev_{p_idx}",
            capture_detailed_trace=True,
        )

        if not swap_xy:
            tx_arm, ty_arm = "N0_4B_T037", "Jev_Clean_NoE3_T043"
            tx_det, ty_det = det_n0, det_jev
        else:
            tx_arm, ty_arm = "Jev_Clean_NoE3_T043", "N0_4B_T037"
            tx_det, ty_det = det_jev, det_n0

        quota_n = dict(SAMPLED_STRATA_QUOTAS)[st]
        w_uncontam = pop_uncontam_counts[st] / float(quota_n)

        pairs_blind_payload.append(
            {
                "pair_id": pair_id,
                "Trace_X": tx_det["detailed_trace"],
                "Trace_Y": ty_det["detailed_trace"],
            }
        )
        key_entries.append(
            {
                "pair_id": pair_id,
                "slot_key": slot_key,
                "task_id": det_n0["task_id"],
                "category": det_n0["category"],
                "base_num": bnum,
                "seed": det_n0["seed"],
                "stratum": st,
                "jev_interventions": det_jev["interventions"],
                "Trace_X_arm": tx_arm,
                "Trace_Y_arm": ty_arm,
                "Trace_X_programmatic_Q1": tx_det["leaf"],
                "Trace_Y_programmatic_Q1": ty_det["leaf"],
                "N0_programmatic_Q1": det_n0["leaf"],
                "Jev_Clean_NoE3_programmatic_Q1": det_jev["leaf"],
                "post_stratified_weight_uncontam_4strata": round(w_uncontam, 6),
            }
        )

    blind_packet_doc = {
        "schema_version": 1,
        "task_id": "T-054",
        "pair_count": 48,
        "trace_count": 96,
        "instructions_file": "blind_rater_rubric.md",
        "pairs": pairs_blind_payload,
    }
    blind_json_str = json.dumps(blind_packet_doc, ensure_ascii=False, indent=2, default=str)
    blind_md_str = _render_markdown_packet(pairs_blind_payload)
    spot_md_str = _render_user_spot_check_8_pairs(pairs_blind_payload, key_entries)

    json_forb = _assert_zero_forbidden_tokens(blind_json_str, "blind_evidence_packet_48.json")
    md_forb = _assert_zero_forbidden_tokens(blind_md_str, "blind_evidence_packet_48.md")
    spot_forb = _assert_zero_forbidden_tokens(spot_md_str, "user_spot_check_8_pairs.md")
    rubric_path = out_dir / "blind_rater_rubric.md"
    if rubric_path.is_file():
        _assert_zero_forbidden_tokens(rubric_path.read_text(encoding="utf-8"), "blind_rater_rubric.md")

    (out_dir / "blind_evidence_packet_48.json").write_text(blind_json_str + "\n", encoding="utf-8")
    (out_dir / "blind_evidence_packet_48.md").write_text(blind_md_str + "\n", encoding="utf-8")
    (out_dir / "user_spot_check_8_pairs.md").write_text(spot_md_str + "\n", encoding="utf-8")

    tx_n0_count = sum(1 for e in key_entries if e["Trace_X_arm"] == "N0_4B_T037")
    key_manifest_doc = {
        "schema_version": 1,
        "task_id": "T-054",
        "sample_seed_pairs": SAMPLE_SEED_PAIRS,
        "sample_seed_xy": SAMPLE_SEED_XY,
        "excluded_t042_base_nums": sorted(T042_EXCLUDED_BASE_NUMS),
        "population_strata_all_doubly_scored_597": dict(sorted(pop_all_counts.items())),
        "population_strata_uncontaminated_485": dict(sorted(pop_uncontam_counts.items())),
        "sampled_strata_quotas_48": dict(SAMPLED_STRATA_QUOTAS),
        "trace_x_arm_balance": {
            "Trace_X_is_N0": tx_n0_count,
            "Trace_X_is_Jev_Clean_NoE3": 48 - tx_n0_count,
        },
        "pairs": key_entries,
    }
    (out_dir / "blind_key_manifest.json").write_text(
        json.dumps(key_manifest_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    layer12_summary = {
        "schema_version": 1,
        "task_id": "T-054",
        "used_mpmath_shim": env["used_mpmath_shim"],
        "total_slots_evaluated": 1800,
        "total_scored_slots": total_scored,
        "boolean_parity_matches": f"{total_scored}/{total_scored}",
        "exact_rollup_verified": True,
        "t042_excluded_mother_scenario_count": len(T042_EXCLUDED_BASE_NUMS),
        "t042_excluded_mother_scenarios": sorted(T042_EXCLUDED_BASE_NUMS),
        "cohorts": cohort_summaries,
        "paired_transitions": {
            "N0_to_Jev_Clean_NoE3": paired_n0_to_jev,
            "N0_to_Clef27B_Clean_NoE3": paired_n0_to_clef,
        },
        "layer3_sampling_audit": {
            "sampled_pairs": 48,
            "distinct_mother_scenarios": len(used_base_nums),
            "overlap_with_t042_scenarios": 0,
            "population_all_doubly_scored_597": dict(sorted(pop_all_counts.items())),
            "population_uncontaminated_485": dict(sorted(pop_uncontam_counts.items())),
            "sampled_quotas_48": dict(SAMPLED_STRATA_QUOTAS),
            "trace_x_arm_balance": key_manifest_doc["trace_x_arm_balance"],
            "forbidden_token_counts_json": json_forb,
            "forbidden_token_counts_md": md_forb,
            "forbidden_token_counts_spot_check": spot_forb,
            "blind_packet_json_sha256": _sha256_bytes((blind_json_str + "\n").encode("utf-8")),
        },
    }
    (out_dir / "t054_layer12_deterministic_summary.json").write_text(
        json.dumps(layer12_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return layer12_summary


def run_probe_1_pair(out_dir: Path) -> dict[str, Any]:
    """Generate S2.5 wire-level runtime dump on 1 real sampled pair (`PAIR_01`)."""
    env = _load_bfcl_environment(REPO_ROOT)
    key_path = out_dir / "blind_key_manifest.json"
    pkt_path = out_dir / "blind_evidence_packet_48.json"
    md_path = out_dir / "blind_evidence_packet_48.md"
    _require(key_path.is_file() and pkt_path.is_file(), "Run --run-layer12-and-export before --probe-1-pair")

    key_doc = json.loads(key_path.read_text(encoding="utf-8"))
    pkt_doc = json.loads(pkt_path.read_text(encoding="utf-8"))
    p01_key = key_doc["pairs"][0]
    p01_blind = pkt_doc["pairs"][0]
    slot_key = p01_key["slot_key"]

    cohort_dirs = dict(COHORT_SLOT_DIRS)
    raw_n0 = json.loads((cohort_dirs["N0_4B_T037"] / f"{slot_key}.json").read_text(encoding="utf-8"))
    raw_jev = json.loads((cohort_dirs["Jev_Clean_NoE3_T043"] / f"{slot_key}.json").read_text(encoding="utf-8"))
    raw_clef = json.loads((cohort_dirs["Clef27B_Clean_NoE3_T045"] / f"{slot_key}.json").read_text(encoding="utf-8"))

    rec_n0 = classify_slot_record(raw_n0, slot_key, env, "s25_probe_n0", capture_detailed_trace=True)
    rec_jev = classify_slot_record(raw_jev, slot_key, env, "s25_probe_jev", capture_detailed_trace=True)
    rec_clef = classify_slot_record(raw_clef, slot_key, env, "s25_probe_clef", capture_detailed_trace=False)

    forb_json = _assert_zero_forbidden_tokens(pkt_path.read_text(encoding="utf-8"), "blind_evidence_packet_48.json")
    forb_md = _assert_zero_forbidden_tokens(md_path.read_text(encoding="utf-8"), "blind_evidence_packet_48.md")

    dump = {
        "schema_version": 1,
        "task_id": "T-054",
        "probed_pair_id": "PAIR_01",
        "probed_slot_key": slot_key,
        "shared_classifier_function": "classify_slot_record",
        "three_cohort_classifications_on_same_slot": {
            "N0_4B_T037": {k: v for k, v in rec_n0.items() if k != "detailed_trace"},
            "Jev_Clean_NoE3_T043": {k: v for k, v in rec_jev.items() if k != "detailed_trace"},
            "Clef27B_Clean_NoE3_T045": rec_clef,
        },
        "pair_01_blind_wire_payload": p01_blind,
        "blind_packet_48_audit": {
            "pair_count": pkt_doc["pair_count"],
            "trace_x_arm_balance": key_doc["trace_x_arm_balance"],
            "forbidden_token_counts_json": forb_json,
            "forbidden_token_counts_md": forb_md,
        },
    }
    dump_path = out_dir / "whitebox_runtime_dump.json"
    dump_path.write_text(
        json.dumps(dump, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return dump


def _cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    categories: tuple[str, ...],
) -> dict[str, Any]:
    _require(len(labels_a) == len(labels_b) and len(labels_a) > 0, "Invalid label lists for Cohen's kappa")
    m = len(labels_a)
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    po = agree / float(m)
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[c] / float(m)) * (cb[c] / float(m)) for c in categories)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    # Confusion matrix (only rows/cols with >=1 observation for readability, plus full marginals)
    active_cats = [c for c in categories if ca[c] > 0 or cb[c] > 0]
    conf: dict[str, dict[str, int]] = {
        ra: {rb: 0 for rb in active_cats} for ra in active_cats
    }
    for a, b in zip(labels_a, labels_b):
        conf[a][b] += 1

    return {
        "n": m,
        "exact_matches": agree,
        "po_raw_agreement": round(po, 6),
        "pe_chance_agreement": round(pe, 6),
        "cohens_kappa": round(kappa, 6),
        "marginals_a": {c: int(ca[c]) for c in active_cats},
        "marginals_b": {c: int(cb[c]) for c in active_cats},
        "confusion_matrix": conf,
    }


def _cluster_bootstrap_kappa_ci(
    pair_labels_a: list[tuple[str, str]],
    pair_labels_b: list[tuple[str, str]],
    categories: tuple[str, ...],
    n_boot: int = 5000,
    seed: int = BOOTSTRAP_SEED_IRR,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n_pairs = len(pair_labels_a)
    vals: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n_pairs) for _ in range(n_pairs)]
        la: list[str] = []
        lb: list[str] = []
        for idx in idxs:
            la.extend(pair_labels_a[idx])
            lb.extend(pair_labels_b[idx])
        m = len(la)
        po = sum(1 for a, b in zip(la, lb) if a == b) / float(m)
        ca = Counter(la)
        cb = Counter(lb)
        pe = sum((ca[c] / float(m)) * (cb[c] / float(m)) for c in categories)
        k_val = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
        vals.append(k_val)
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[int(0.975 * n_boot)]
    return round(lo, 6), round(hi, 6)


def _load_and_validate_rater_file(path: Path, expected_pairs: int = 48) -> dict[str, dict[str, Any]]:
    raw_txt = path.read_text(encoding="utf-8").strip()
    if raw_txt.startswith("```"):
        lines = [ln for ln in raw_txt.splitlines() if not ln.strip().startswith("```")]
        raw_txt = "\n".join(lines).strip()
    doc = json.loads(raw_txt)
    items = doc["ratings"] if isinstance(doc, dict) and "ratings" in doc else doc
    _require(isinstance(items, list) and len(items) == expected_pairs, f"Expected {expected_pairs} ratings in {path}")
    by_pid: dict[str, dict[str, Any]] = {}
    for it in items:
        pid = str(it["pair_id"])
        _require(pid not in by_pid, f"Duplicate pair_id {pid} in {path}")
        norm_pair: dict[str, Any] = {}
        for side in ("Trace_X", "Trace_Y"):
            s_obj = it[side]
            q1_raw = str(s_obj["Q1"]).strip()
            q2_raw = str(s_obj["Q2"]).strip()
            _require(q1_raw in Q1_SHORT_TO_CANONICAL, f"Invalid Q1 '{q1_raw}' on {pid}.{side} in {path}")
            _require(q2_raw in CANONICAL_Q2_LABELS, f"Invalid Q2 '{q2_raw}' on {pid}.{side} in {path}")
            norm_pair[side] = {
                "Q1": Q1_SHORT_TO_CANONICAL[q1_raw],
                "Q2": q2_raw,
                "rationale_short": str(s_obj.get("rationale_short", "")),
            }
        by_pid[pid] = norm_pair
    return by_pid


def _ipw_binary_estimate(
    by_stratum_values: dict[str, list[float]],
    pop_counts: dict[str, int],
    *,
    n_boot: int = 5000,
    seed: int = BOOTSTRAP_SEED_IRR,
) -> dict[str, Any]:
    total_pop = sum(pop_counts[st] for st, _ in SAMPLED_STRATA_QUOTAS)
    est_total = 0.0
    var_total = 0.0
    unweighted_vals: list[float] = []
    for st, _ in SAMPLED_STRATA_QUOTAS:
        vals = by_stratum_values[st]
        nh = len(vals)
        Nh = pop_counts[st]
        _require(nh > 0 and Nh >= nh, f"Invalid stratum counts for {st}: nh={nh}, Nh={Nh}")
        unweighted_vals.extend(vals)
        mean_h = sum(vals) / float(nh)
        est_total += Nh * mean_h
        if nh > 1 and Nh > nh:
            s2_h = sum((v - mean_h) ** 2 for v in vals) / float(nh - 1)
            fpc = 1.0 - (nh / float(Nh))
            var_total += (Nh ** 2) * fpc * (s2_h / float(nh))
    se_total = math.sqrt(max(0.0, var_total))
    est_prop = est_total / float(total_pop)
    se_prop = se_total / float(total_pop)

    rng = random.Random(seed)
    boot_props: list[float] = []
    for _ in range(n_boot):
        b_tot = 0.0
        for st, _ in SAMPLED_STRATA_QUOTAS:
            vals = by_stratum_values[st]
            nh = len(vals)
            Nh = pop_counts[st]
            draw_mean = sum(vals[rng.randrange(nh)] for _ in range(nh)) / float(nh)
            b_tot += Nh * draw_mean
        boot_props.append(b_tot / float(total_pop))
    boot_props.sort()
    b_mean = sum(boot_props) / float(n_boot)
    b_se = math.sqrt(sum((x - b_mean) ** 2 for x in boot_props) / float(n_boot - 1))

    return {
        "unweighted_n": len(unweighted_vals),
        "unweighted_sum": round(sum(unweighted_vals), 4),
        "unweighted_mean": round(sum(unweighted_vals) / float(len(unweighted_vals)), 6),
        "population_frame_N": total_pop,
        "ipw_estimated_total": round(est_total, 4),
        "ipw_estimated_se_total": round(se_total, 4),
        "ipw_estimated_proportion": round(est_prop, 6),
        "ipw_estimated_se_proportion": round(se_prop, 6),
        "stratified_bootstrap_se_proportion": round(b_se, 6),
        "stratified_bootstrap_95ci_proportion": [
            round(boot_props[int(0.025 * n_boot)], 6),
            round(boot_props[int(0.975 * n_boot)], 6),
        ],
    }


def score_double_blind_irr(
    out_dir: Path,
    rater1_path: Path,
    rater2_path: Path,
) -> dict[str, Any]:
    key_doc = json.loads((out_dir / "blind_key_manifest.json").read_text(encoding="utf-8"))
    l12_doc = json.loads((out_dir / "t054_layer12_deterministic_summary.json").read_text(encoding="utf-8"))
    r1_map = _load_and_validate_rater_file(rater1_path, expected_pairs=48)
    r2_map = _load_and_validate_rater_file(rater2_path, expected_pairs=48)

    r1_q1_96: list[str] = []
    r2_q1_96: list[str] = []
    prog_q1_96: list[str] = []
    r1_q2_96: list[str] = []
    r2_q2_96: list[str] = []

    pair_r1_q1: list[tuple[str, str]] = []
    pair_r2_q1: list[tuple[str, str]] = []
    pair_prog_q1: list[tuple[str, str]] = []
    pair_r1_q2: list[tuple[str, str]] = []
    pair_r2_q2: list[tuple[str, str]] = []

    r1_q1_fail: list[str] = []
    r2_q1_fail: list[str] = []
    prog_q1_fail: list[str] = []
    r1_q2_fail: list[str] = []
    r2_q2_fail: list[str] = []

    unblinded_rows: list[dict[str, Any]] = []
    disagreements_q1: list[dict[str, Any]] = []
    disagreements_q2: list[dict[str, Any]] = []

    # Per-stratum accumulators for IPW (using average of Rater 1 & Rater 2 indicator `0 / 0.5 / 1` when raters differ!)
    st_n0_s_exec: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}
    st_jev_s_exec: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}
    st_n0_u_ambig: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}
    st_jev_u_ambig: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}
    st_q1_r12_agree: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}
    st_q2_r12_agree: dict[str, list[float]] = {st: [] for st, _ in SAMPLED_STRATA_QUOTAS}

    q2_by_stratum_arm: dict[str, dict[str, Counter[str]]] = {
        st: {"N0_r1": Counter(), "N0_r2": Counter(), "Jev_r1": Counter(), "Jev_r2": Counter()}
        for st, _ in SAMPLED_STRATA_QUOTAS
    }

    for kp in key_doc["pairs"]:
        pid = kp["pair_id"]
        st = kp["stratum"]
        p1 = r1_map[pid]
        p2 = r2_map[pid]

        x_r1_q1, y_r1_q1 = p1["Trace_X"]["Q1"], p1["Trace_Y"]["Q1"]
        x_r2_q1, y_r2_q1 = p2["Trace_X"]["Q1"], p2["Trace_Y"]["Q1"]
        x_pr_q1, y_pr_q1 = kp["Trace_X_programmatic_Q1"], kp["Trace_Y_programmatic_Q1"]

        x_r1_q2, y_r1_q2 = p1["Trace_X"]["Q2"], p1["Trace_Y"]["Q2"]
        x_r2_q2, y_r2_q2 = p2["Trace_X"]["Q2"], p2["Trace_Y"]["Q2"]

        r1_q1_96.extend([x_r1_q1, y_r1_q1])
        r2_q1_96.extend([x_r2_q1, y_r2_q1])
        prog_q1_96.extend([x_pr_q1, y_pr_q1])
        r1_q2_96.extend([x_r1_q2, y_r1_q2])
        r2_q2_96.extend([x_r2_q2, y_r2_q2])

        pair_r1_q1.append((x_r1_q1, y_r1_q1))
        pair_r2_q1.append((x_r2_q1, y_r2_q1))
        pair_prog_q1.append((x_pr_q1, y_pr_q1))
        pair_r1_q2.append((x_r1_q2, y_r1_q2))
        pair_r2_q2.append((x_r2_q2, y_r2_q2))

        for side, pr_q1, a_q1, b_q1, a_q2, b_q2 in (
            ("Trace_X", x_pr_q1, x_r1_q1, x_r2_q1, x_r1_q2, x_r2_q2),
            ("Trace_Y", y_pr_q1, y_r1_q1, y_r2_q1, y_r1_q2, y_r2_q2),
        ):
            if pr_q1 != "PASS":
                r1_q1_fail.append(a_q1)
                r2_q1_fail.append(b_q1)
                prog_q1_fail.append(pr_q1)
                r1_q2_fail.append(a_q2)
                r2_q2_fail.append(b_q2)
            if len({pr_q1, a_q1, b_q1}) > 1:
                disagreements_q1.append(
                    {
                        "pair_id": pid,
                        "side": side,
                        "arm": kp[f"{side}_arm"],
                        "stratum": st,
                        "task_id": kp["task_id"],
                        "programmatic_Q1": pr_q1,
                        "rater1_Q1": a_q1,
                        "rater2_Q1": b_q1,
                        "rater1_rationale": p1[side]["rationale_short"],
                        "rater2_rationale": p2[side]["rationale_short"],
                    }
                )
            if a_q2 != b_q2:
                disagreements_q2.append(
                    {
                        "pair_id": pid,
                        "side": side,
                        "arm": kp[f"{side}_arm"],
                        "stratum": st,
                        "task_id": kp["task_id"],
                        "programmatic_Q1": pr_q1,
                        "rater1_Q2": a_q2,
                        "rater2_Q2": b_q2,
                        "rater1_rationale": p1[side]["rationale_short"],
                        "rater2_rationale": p2[side]["rationale_short"],
                    }
                )

        # Map Trace_X / Trace_Y back to N0 vs Jev_Clean_NoE3
        if kp["Trace_X_arm"] == "N0_4B_T037":
            n0_r1, n0_r2 = p1["Trace_X"], p2["Trace_X"]
            jev_r1, jev_r2 = p1["Trace_Y"], p2["Trace_Y"]
        else:
            n0_r1, n0_r2 = p1["Trace_Y"], p2["Trace_Y"]
            jev_r1, jev_r2 = p1["Trace_X"], p2["Trace_X"]

        q2_by_stratum_arm[st]["N0_r1"][n0_r1["Q2"]] += 1
        q2_by_stratum_arm[st]["N0_r2"][n0_r2["Q2"]] += 1
        q2_by_stratum_arm[st]["Jev_r1"][jev_r1["Q2"]] += 1
        q2_by_stratum_arm[st]["Jev_r2"][jev_r2["Q2"]] += 1

        st_n0_s_exec[st].append(0.5 * ((n0_r1["Q2"] == "S_EXEC") + (n0_r2["Q2"] == "S_EXEC")))
        st_jev_s_exec[st].append(0.5 * ((jev_r1["Q2"] == "S_EXEC") + (jev_r2["Q2"] == "S_EXEC")))
        st_n0_u_ambig[st].append(0.5 * ((n0_r1["Q2"] == "U_AMBIG") + (n0_r2["Q2"] == "U_AMBIG")))
        st_jev_u_ambig[st].append(0.5 * ((jev_r1["Q2"] == "U_AMBIG") + (jev_r2["Q2"] == "U_AMBIG")))
        st_q1_r12_agree[st].append(0.5 * ((x_r1_q1 == x_r2_q1) + (y_r1_q1 == y_r2_q1)))
        st_q2_r12_agree[st].append(0.5 * ((x_r1_q2 == x_r2_q2) + (y_r1_q2 == y_r2_q2)))

        unblinded_rows.append(
            {
                "pair_id": pid,
                "slot_key": kp["slot_key"],
                "task_id": kp["task_id"],
                "category": kp["category"],
                "stratum": st,
                "N0": {
                    "programmatic_Q1": kp["N0_programmatic_Q1"],
                    "rater1_Q1": n0_r1["Q1"],
                    "rater2_Q1": n0_r2["Q1"],
                    "rater1_Q2": n0_r1["Q2"],
                    "rater2_Q2": n0_r2["Q2"],
                },
                "Jev_Clean_NoE3": {
                    "programmatic_Q1": kp["Jev_Clean_NoE3_programmatic_Q1"],
                    "rater1_Q1": jev_r1["Q1"],
                    "rater2_Q1": jev_r2["Q1"],
                    "rater1_Q2": jev_r1["Q2"],
                    "rater2_Q2": jev_r2["Q2"],
                },
            }
        )

    q1_r1_vs_r2 = _cohens_kappa(r1_q1_96, r2_q1_96, SCORED_Q1_LEAVES)
    q1_r1_vs_r2["cluster_bootstrap_95ci"] = list(
        _cluster_bootstrap_kappa_ci(pair_r1_q1, pair_r2_q1, SCORED_Q1_LEAVES)
    )
    q1_r1_vs_prog = _cohens_kappa(r1_q1_96, prog_q1_96, SCORED_Q1_LEAVES)
    q1_r1_vs_prog["cluster_bootstrap_95ci"] = list(
        _cluster_bootstrap_kappa_ci(pair_r1_q1, pair_prog_q1, SCORED_Q1_LEAVES)
    )
    q1_r2_vs_prog = _cohens_kappa(r2_q1_96, prog_q1_96, SCORED_Q1_LEAVES)
    q1_r2_vs_prog["cluster_bootstrap_95ci"] = list(
        _cluster_bootstrap_kappa_ci(pair_r2_q1, pair_prog_q1, SCORED_Q1_LEAVES)
    )

    q2_r1_vs_r2_all96 = _cohens_kappa(r1_q2_96, r2_q2_96, CANONICAL_Q2_LABELS)
    q2_r1_vs_r2_all96["cluster_bootstrap_95ci"] = list(
        _cluster_bootstrap_kappa_ci(pair_r1_q2, pair_r2_q2, CANONICAL_Q2_LABELS)
    )
    q2_r1_vs_r2_fail = _cohens_kappa(r1_q2_fail, r2_q2_fail, CANONICAL_Q2_LABELS)
    q1_r1_vs_r2_fail = _cohens_kappa(r1_q1_fail, r2_q1_fail, SCORED_Q1_LEAVES)

    pop_uncontam = key_doc["population_strata_uncontaminated_485"]
    pop_all = key_doc["population_strata_all_doubly_scored_597"]

    ipw_estimates = {
        "uncontaminated_4strata_frame_N473": {
            "N0_Q2_S_EXEC_rate": _ipw_binary_estimate(st_n0_s_exec, pop_uncontam),
            "Jev_Clean_NoE3_Q2_S_EXEC_rate": _ipw_binary_estimate(st_jev_s_exec, pop_uncontam),
            "N0_Q2_U_AMBIG_rate": _ipw_binary_estimate(st_n0_u_ambig, pop_uncontam),
            "Jev_Clean_NoE3_Q2_U_AMBIG_rate": _ipw_binary_estimate(st_jev_u_ambig, pop_uncontam),
            "Q1_inter_rater_exact_agreement": _ipw_binary_estimate(st_q1_r12_agree, pop_uncontam),
            "Q2_inter_rater_exact_agreement": _ipw_binary_estimate(st_q2_r12_agree, pop_uncontam),
        },
        "excluded_non_sampled_strata_note": {
            "excluded_t042_25_scenarios_4strata_pairs": sum(pop_all[s] - pop_uncontam[s] for s, _ in SAMPLED_STRATA_QUOTAS),
            "all_doubly_scored_int_eq0": {
                "helped_int_eq0": pop_all["helped_int_eq0"],
                "hurt_int_eq0": pop_all["hurt_int_eq0"],
            },
            "uncontaminated_int_eq0": {
                "helped_int_eq0": pop_uncontam["helped_int_eq0"],
                "hurt_int_eq0": pop_uncontam["hurt_int_eq0"],
            },
        },
    }

    full_summary = {
        "schema_version": 1,
        "task_id": "T-054",
        "layer12_summary": l12_doc,
        "layer3_double_blind_irr": {
            "rater1_file": rater1_path.name,
            "rater2_file": rater2_path.name,
            "evaluated_pairs": 48,
            "evaluated_traces": 96,
            "evaluated_failing_traces": len(prog_q1_fail),
            "Q1_all_96_traces": {
                "rater1_vs_rater2": q1_r1_vs_r2,
                "rater1_vs_programmatic": q1_r1_vs_prog,
                "rater2_vs_programmatic": q1_r2_vs_prog,
            },
            "Q1_failing_traces_only": {
                "rater1_vs_rater2": q1_r1_vs_r2_fail,
            },
            "Q2_all_96_traces": {
                "rater1_vs_rater2": q2_r1_vs_r2_all96,
            },
            "Q2_failing_traces_only": {
                "rater1_vs_rater2": q2_r1_vs_r2_fail,
            },
            "Q2_by_stratum_and_arm": {
                st: {k: dict(v) for k, v in d.items()} for st, d in q2_by_stratum_arm.items()
            },
            "post_stratified_ipw_estimates": ipw_estimates,
            "q1_disagreements": disagreements_q1,
            "q2_disagreements": disagreements_q2,
            "unblinded_48_pairs": unblinded_rows,
        },
    }
    (out_dir / "t054_clean_track_b_full_summary.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return full_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="T-054 Clean Track B deterministic BFCL v4 analyzer, blind-packet exporter, and IRR scorer."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Output directory for T-054 artifacts (defaults to script directory).",
    )
    parser.add_argument(
        "--run-layer12-and-export",
        action="store_true",
        help="Run deterministic Layer 1 + Layer 2 across 1,800 slots and export 48-pair blind packet.",
    )
    parser.add_argument(
        "--probe-1-pair",
        action="store_true",
        help="Generate S2.5 white-box runtime dump (`whitebox_runtime_dump.json`) on PAIR_01.",
    )
    parser.add_argument(
        "--score-irr",
        action="store_true",
        help="Unblind and compute Cohen's kappa + post-stratified IPW estimates from Rater 1 & Rater 2 JSONs.",
    )
    parser.add_argument("--rater1-json", type=Path, default=None)
    parser.add_argument("--rater2-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if not (args.run_layer12_and_export or args.probe_1_pair or args.score_irr):
        parser.error("Specify at least one of --run-layer12-and-export, --probe-1-pair, or --score-irr")

    if args.run_layer12_and_export:
        s12 = run_layer12_and_export(args.out_dir)
        print(
            json.dumps(
                {
                    "stage": "layer12_and_export_ok",
                    "scored_parity": s12["boolean_parity_matches"],
                    "sampled_pairs": s12["layer3_sampling_audit"]["sampled_pairs"],
                    "distinct_mother_scenarios": s12["layer3_sampling_audit"]["distinct_mother_scenarios"],
                },
                ensure_ascii=False,
            )
        )

    if args.probe_1_pair:
        dmp = run_probe_1_pair(args.out_dir)
        print(
            json.dumps(
                {
                    "stage": "probe_1_pair_ok",
                    "probed_pair_id": dmp["probed_pair_id"],
                    "probed_slot_key": dmp["probed_slot_key"],
                },
                ensure_ascii=False,
            )
        )

    if args.score_irr:
        _require(
            args.rater1_json is not None and args.rater2_json is not None,
            "--score-irr requires both --rater1-json and --rater2-json",
        )
        irr = score_double_blind_irr(args.out_dir, args.rater1_json, args.rater2_json)
        b = irr["layer3_double_blind_irr"]
        print(
            json.dumps(
                {
                    "stage": "score_irr_ok",
                    "q1_r1_vs_r2_kappa": b["Q1_all_96_traces"]["rater1_vs_rater2"]["cohens_kappa"],
                    "q1_r1_vs_prog_kappa": b["Q1_all_96_traces"]["rater1_vs_programmatic"]["cohens_kappa"],
                    "q1_r2_vs_prog_kappa": b["Q1_all_96_traces"]["rater2_vs_programmatic"]["cohens_kappa"],
                    "q2_r1_vs_r2_kappa": b["Q2_all_96_traces"]["rater1_vs_rater2"]["cohens_kappa"],
                },
                ensure_ascii=False,
            )
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
