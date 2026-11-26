#!/usr/bin/env python3
"""Deterministic pure-CPU builder for frozen T-037 Stage 3 T_gate manifest.

Extracts immutable T_gate cohorts from sealed Git commits and `m05_split_manifest.json`:
- BFCL T_gate: `bfcl_stratified_holdout_600` (c8347ac1f12; 600 slots = 150x4 subsets,
  325 task clusters, 0 stem overlap with T_dev/T_demo, annotated with exact T-024
  `in_bfcl_506` [278 task clusters] & `in_bfcl_372` [119 scenarios] zero-historical-overlap flags).
- ALFWorld T_gate: `alfworld_disjoint_268` (33512588886; 268 slots = 134 trials x 2 seeds,
  68 floorplans, 0 gamefile SHA-256 overlap with dev402/T_dev, annotated with exact
  `in_zero_historical_touch_81` [81 trials / 162 slots]).
- ToolSandbox T_gate (Descriptive): 95 normal packs across 15 T_gate families from
  `34fd81a6229` & `m05_split_manifest.json`, strictly excluding T_demo, T_dev, and
  frozen `unknown_hold` pack `s0__search_message_with_recency_latest_alt`.
"""

from __future__ import annotations
import os

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
MAIN_REPO_ROOT = Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from t037_frozen_guard import (
    FORBIDDEN_UNKNOWN_HOLD_PACKS,
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    T037_VALID_ARMS,
    verify_frozen_t036_assets,
)

M05_SPLIT_MANIFEST = MAIN_REPO_ROOT / "experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json"
OFFLINE_BUNDLE_DIR = Path(
    "./data/experiments/exp-20261119-colab-scaling-and-openai-audit/artifacts/offline_judge_bundle"
)

SCENARIO_RE = re.compile(r"_(\d+)$")
FLOORPLAN_RE = re.compile(r"-(\d+)(?:/|$)")


def _git_show_json(rev: str, relpath: str) -> dict[str, Any]:
    raw = subprocess.check_output(
        ["git", "-C", str(MAIN_REPO_ROOT), "show", f"{rev}:{relpath}"],
        text=True,
    )
    return json.loads(raw)


def _scenario_cluster_id(task_id: str) -> str:
    m = SCENARIO_RE.search(task_id)
    return f"scenario_{m.group(1)}" if m else task_id


def _bfcl_stem_int(task_id: str) -> int:
    m = SCENARIO_RE.search(task_id)
    if not m:
        raise ValueError(f"Cannot parse numeric stem from BFCL task_id={task_id!r}")
    return int(m.group(1))


def _load_historical_bundle_seen() -> tuple[set[str], set[str], set[str]]:
    """Return (bfcl_seen_task_clusters, bfcl_seen_scenario_clusters, alf_seen_trials) in cal300 U anchor90."""
    bfcl_tasks: set[str] = set()
    bfcl_scenarios: set[str] = set()
    alf_trials: set[str] = set()
    for fn in ("states_cal300.jsonl.gz", "states_anchor90.jsonl.gz"):
        p = OFFLINE_BUNDLE_DIR / fn
        if not p.is_file():
            raise RuntimeError(f"OFFLINE_BUNDLE_MISSING: {p}")
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                env = str(r.get("env") or r.get("benchmark") or "").lower()
                cid = str(r.get("cluster_id") or r.get("task_id") or "")
                if "bfcl" in env or cid.startswith("multi_turn_"):
                    bfcl_tasks.add(cid)
                    bfcl_scenarios.add(_scenario_cluster_id(cid))
                elif "alf" in env or cid.startswith("alfworld_"):
                    # cluster_id may be trial_id or slot_id
                    alf_trials.add(cid.split("__", 1)[0])
    return bfcl_tasks, bfcl_scenarios, alf_trials


def build_tgate_manifest(out_path: Path) -> dict[str, Any]:
    frozen_hashes = verify_frozen_t036_assets()
    m05 = json.loads(M05_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    seen_bfcl_tasks, seen_bfcl_scenarios, seen_alf_trials = _load_historical_bundle_seen()

    # 1. BFCL T_gate (`bfcl_stratified_holdout_600` from c8347ac1f12)
    bf_raw = _git_show_json(
        "c8347ac1f12",
        "experiments/exp-20261119-self-judge-and-2x2-matrix/cohorts_k3/bfcl_stratified_holdout_600/manifest.json",
    )
    tdev_bfcl_slots = set(m05["environments"]["bfcl"]["t_dev_seed_slots_66"])
    tdev_stems = {int(x) for x in m05["environments"]["bfcl"]["t_dev_stems_11"]}
    tdemo_stems = {int(x) for x in m05["environments"]["bfcl"]["t_demo_stems_6"]}
    excluded_bfcl_stems = tdev_stems | tdemo_stems

    bfcl_slots: list[dict[str, Any]] = []
    for sid in sorted(bf_raw["slots"].keys()):
        rec = bf_raw["slots"][sid]
        task_id = str(rec["task_id"])
        cat = str(rec["category"])
        seed = int(rec["seed"])
        stem = _bfcl_stem_int(task_id)
        if sid in tdev_bfcl_slots or stem in excluded_bfcl_stems:
            raise RuntimeError(f"BFCL_LEAK_DETECTED: slot={sid} stem={stem}")
        scen_id = _scenario_cluster_id(task_id)
        bfcl_slots.append(
            {
                "env": "bfcl",
                "slot_id": sid,
                "unit_id": sid,
                "category": cat,
                "task_id": task_id,
                "seed": seed,
                "stem": stem,
                "task_cluster_id": task_id,
                "scenario_cluster_id": scen_id,
                "in_bfcl_506": task_id not in seen_bfcl_tasks,
                "in_bfcl_372": scen_id not in seen_bfcl_scenarios,
            }
        )
    if len(bfcl_slots) != 600:
        raise RuntimeError(f"Expected 600 BFCL T_gate slots, got {len(bfcl_slots)}")
    n_bfcl_506 = sum(1 for x in bfcl_slots if x["in_bfcl_506"])
    n_bfcl_372 = sum(1 for x in bfcl_slots if x["in_bfcl_372"])
    if n_bfcl_506 != 506 or n_bfcl_372 != 372:
        raise RuntimeError(f"Expected BFCL 506/372 counts, got {n_bfcl_506}/{n_bfcl_372}")

    # 2. ALFWorld T_gate (`alfworld_disjoint_268` from 33512588886)
    alf_raw = _git_show_json(
        "33512588886",
        "experiments/exp-20261119-entropy-gated-guidance/cohorts_k3/alfworld_disjoint_268/manifest.json",
    )
    alf_data_root = Path(alf_raw["data_root"])
    if not alf_data_root.is_dir():
        raise RuntimeError(f"ALF_DISJOINT_DATA_ROOT_MISSING: {alf_data_root}")
    dev_game_shas = set(m05["environments"]["alfworld"]["dev_gamefile_sha256_by_trial"].values())

    alf_slots: list[dict[str, Any]] = []
    sha_cache: dict[str, str] = {}
    for sid in sorted(alf_raw["slots"].keys()):
        rec = alf_raw["slots"][sid]
        trial_id = str(rec["task_id"])
        seed = int(rec["seed"])
        rel = str(rec["game_relpath"])
        gpath = alf_data_root / rel
        if not gpath.is_file():
            raise RuntimeError(f"ALF_GAMEFILE_MISSING: {gpath}")
        if rel not in sha_cache:
            sha_cache[rel] = hashlib.sha256(gpath.read_bytes()).hexdigest()
        gsha = sha_cache[rel]
        if gsha in dev_game_shas:
            raise RuntimeError(f"ALF_GAMEFILE_LEAK_DETECTED: {sid} sha={gsha}")
        m_fp = FLOORPLAN_RE.search(rel)
        floorplan_id = f"floorplan_{m_fp.group(1)}" if m_fp else trial_id
        alf_slots.append(
            {
                "env": "alfworld",
                "slot_id": sid,
                "unit_id": trial_id,
                "trial_id": trial_id,
                "seed": seed,
                "game_relpath": rel,
                "game_sha256": gsha,
                "family": str(rec.get("family") or ""),
                "task_cluster_id": trial_id,
                "floorplan_id": floorplan_id,
                "in_zero_historical_touch_81": trial_id not in seen_alf_trials,
            }
        )
    if len(alf_slots) != 268:
        raise RuntimeError(f"Expected 268 ALFWorld T_gate slots, got {len(alf_slots)}")
    n_alf_zero_touch = len({x["trial_id"] for x in alf_slots if x["in_zero_historical_touch_81"]})
    if n_alf_zero_touch != 81:
        raise RuntimeError(f"Expected 81 zero-historical-touch ALFWorld trials, got {n_alf_zero_touch}")

    # 3. ToolSandbox T_gate (95 normal packs across 15 disjoint families, strictly excluding unknown_hold)
    ts_raw = _git_show_json(
        "34fd81a6229",
        "experiments/exp-20261118-toolsandbox-v21-3seed/manifest.json",
    )
    ts_m05 = m05["environments"]["toolsandbox_mtc"]
    tgate_families = set(ts_m05["t_gate_families_15"])
    fam_to_scenarios = ts_m05["family_to_scenarios"]
    scen_to_fam: dict[str, str] = {}
    for fam, scens in fam_to_scenarios.items():
        for sc in scens:
            scen_to_fam[str(sc)] = str(fam)
    tdev_ts_packs = set(ts_m05["t_dev_12_packs"]) | set(ts_m05.get("t_demo_teacher_4_packs") or [])

    packs_iter = ts_raw["packs"].values() if isinstance(ts_raw["packs"], dict) else ts_raw["packs"]
    ts_slots: list[dict[str, Any]] = []
    skipped_unknown_hold: list[str] = []
    for rec in sorted(packs_iter, key=lambda x: str(x["pack_id"])):
        pid = str(rec["pack_id"])
        scen = str(rec["scenario_name"])
        seed = int(rec["seed"])
        fam = scen_to_fam.get(scen)
        if fam not in tgate_families:
            continue
        if pid in FORBIDDEN_UNKNOWN_HOLD_PACKS:
            skipped_unknown_hold.append(pid)
            continue
        if pid in tdev_ts_packs:
            raise RuntimeError(f"TS_LEAK_DETECTED: {pid}")
        ts_slots.append(
            {
                "env": "toolsandbox",
                "slot_id": pid,
                "unit_id": pid,
                "pack_id": pid,
                "scenario_name": scen,
                "seed": seed,
                "family": fam,
                "task_cluster_id": fam,
                "scenario_cluster_id": scen,
            }
        )
    if len(ts_slots) != 95:
        raise RuntimeError(f"Expected 95 ToolSandbox T_gate packs, got {len(ts_slots)}")
    if skipped_unknown_hold != ["s0__search_message_with_recency_latest_alt"]:
        raise RuntimeError(f"Unexpected skipped_unknown_hold={skipped_unknown_hold}")

    manifest: dict[str, Any] = {
        "schema_version": "t037-tgate-manifest-v1",
        "task_id": "T-037",
        "user_decision": "S2, J1, G3",
        "judge_slug": FROZEN_JUDGE_SLUG,
        "m_max": FROZEN_M_MAX,
        "arms": list(T037_VALID_ARMS),
        "frozen_t036_assets_sha256": frozen_hashes,
        "total_unique_tgate_slots": len(bfcl_slots) + len(alf_slots) + len(ts_slots),
        "total_planned_arm_slots": (len(bfcl_slots) + len(alf_slots) + len(ts_slots)) * len(T037_VALID_ARMS),
        "zero_leakage_assertions": {
            "bfcl_stem_overlap_with_tdev_tdemo": 0,
            "alfworld_gamefile_sha_overlap_with_dev402": 0,
            "toolsandbox_family_overlap_with_tdev_tdemo": 0,
            "toolsandbox_unknown_hold_excluded_verified": True,
            "toolsandbox_unknown_hold_skipped_packs": skipped_unknown_hold,
        },
        "environments": {
            "bfcl": {
                "source_commit": "c8347ac1f12",
                "cohort_id": "bfcl_stratified_holdout_600",
                "n_slots": len(bfcl_slots),
                "n_bfcl_506": n_bfcl_506,
                "n_bfcl_372": n_bfcl_372,
                "n_task_clusters_600": len({x["task_cluster_id"] for x in bfcl_slots}),
                "n_task_clusters_506": len({x["task_cluster_id"] for x in bfcl_slots if x["in_bfcl_506"]}),
                "n_scenario_clusters_372": len({x["scenario_cluster_id"] for x in bfcl_slots if x["in_bfcl_372"]}),
                "by_category": dict(sorted(Counter(x["category"] for x in bfcl_slots).items())),
                "slots": bfcl_slots,
            },
            "alfworld": {
                "source_commit": "33512588886",
                "cohort_id": "alfworld_disjoint_268",
                "data_root": str(alf_data_root),
                "n_slots": len(alf_slots),
                "n_trials": len({x["trial_id"] for x in alf_slots}),
                "n_floorplans": len({x["floorplan_id"] for x in alf_slots}),
                "n_zero_historical_touch_trials": n_alf_zero_touch,
                "n_zero_historical_touch_slots": sum(1 for x in alf_slots if x["in_zero_historical_touch_81"]),
                "slots": alf_slots,
            },
            "toolsandbox": {
                "source_commit": "34fd81a6229",
                "cohort_id": "toolsandbox_tgate_95_descriptive",
                "role": "descriptive_only",
                "n_slots": len(ts_slots),
                "n_families": len({x["family"] for x in ts_slots}),
                "unknown_hold_excluded": skipped_unknown_hold,
                "slots": ts_slots,
            },
        },
    }
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build frozen T-037 T_gate manifest")
    ap.add_argument("--out", type=Path, default=EXP_DIR / "t037_tgate_manifest.json")
    args = ap.parse_args()
    m = build_tgate_manifest(args.out)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"[OK] Wrote {args.out} (sha256={sha})")
    print(
        f"  BFCL={m['environments']['bfcl']['n_slots']} (506={m['environments']['bfcl']['n_bfcl_506']}, "
        f"372={m['environments']['bfcl']['n_bfcl_372']}, clusters={m['environments']['bfcl']['n_task_clusters_600']})"
    )
    print(
        f"  ALFWorld={m['environments']['alfworld']['n_slots']} (trials={m['environments']['alfworld']['n_trials']}, "
        f"floorplans={m['environments']['alfworld']['n_floorplans']}, zero_touch={m['environments']['alfworld']['n_zero_historical_touch_trials']})"
    )
    print(
        f"  ToolSandbox={m['environments']['toolsandbox']['n_slots']} (families={m['environments']['toolsandbox']['n_families']}, "
        f"excluded_unknown_hold={m['environments']['toolsandbox']['unknown_hold_excluded']})"
    )
    print(f"  Total planned arm-slots = {m['total_planned_arm_slots']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
