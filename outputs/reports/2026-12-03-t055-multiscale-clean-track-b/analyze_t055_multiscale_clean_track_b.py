#!/usr/bin/env python3
"""T-055 Multi-Scale Clean Track B deterministic 10-leaf replay & paired transition analyzer.

Implements the S1.5-frozen specification (`approved_design_spec.md`,
SHA-256 `71c7b6edb22f9d259340d1eb50b68bd97900884c0bdfbe710601a7026d95d24b`; initial `3f893621...`):
1. `WB-01` (`wire_visibility`):
   - Evaluates all 41 frozen BFCL 600 cohorts (24,600 slot JSON files total, 600 per cohort)
     across all 6 Qwen3.5 executor scales (`0.8B`, `2B`, `4B`, `9B`, `35B_A3B`, `27B`) read-only
     from `./data/experiments/`:
       * 3 `4B` anchor cohorts (`T-037 N0`, `T-043 Jev Clean-NoE3`, `T-045 Clef27B Clean-NoE3`),
       * 10 `T-047` commercial `Jev` scaling non-`4B` cohorts,
       * 10 `T-046` local `Clef-27B` scaling non-`4B` cohorts,
       * 18 `T-050 / T-051 / T-052` `2x2` role-division intermediate cohorts.
   - Pairs `T-047` and `T-050/051/052` against `T-047 N0` (`4B__N0_T037` at `4B`) per `H14/H19`,
     pairs `T-046` against contemporaneous `T-046 N0` (`4B__N0_T037` at `4B`) per `H16`, and
     separately tabulates `T-047 N0` vs `T-046 N0` baseline stability on the 5 non-`4B` scales.
2. `WB-02` (`branch_fallback`):
   - Directly imports and invokes `classify_slot_record(...)` from frozen
     `outputs/reports/2026-12-02-t054-clean-track-b-bfcl/analyze_t054_clean_track_b.py`
     with zero modifications, enforcing 100.00% `official_valid` boolean parity across all
     scored slots and 100.00% exact roll-up of the 10 leaves to the 5 upstream native outcomes.
3. `WB-03` (`arm_orthogonality`):
   - Processes all 41 cohorts through the single scale-agnostic, arm-agnostic
     `classify_slot_record(...)`, verifying 100.00% byte-level identity on `4B N0` & `4B Jev` plus
     96/96 slot-level identity on `blind_key_manifest.json`, and auditing the approved 1-slot
     clean-isolation shift on `4B Clef27B` (`N3a 20->19, N4b 17->18`).
   - Splits all `N0 -> intervention arm` paired transitions into `interventions >= 1` vs
     `interventions == 0` sampling drift, splits all `2x2` role-division intervention-to-intervention
     pairwise path transitions (`(Self,Self)->(Self,Jev)`, `(Self,Jev)->(Jev,Jev)`,
     `(Self,Self)->(Jev,Self)`, `(Jev,Self)->(Jev,Jev)`, `(Self,Jev)->(Jev,Self)`,
     `(Self,Self)->(Jev,Jev)`) into `decoded_diff` vs `decoded_identical` on `turns_decoded`,
     and reports uncontaminated sensitivity slices excluding all 25 `T-042` mother scenarios.
4. `WB-04` (`observation_fidelity`):
   - Preserves verbatim `deepcopy` backend public-attribute `_public_state_snapshot` comparison
     (zero function-name prefix heuristics), isolates per-scenario upstream BFCL mutable globals
     (`long_context.py` dicts/lists & `TwitterAPI.post_tweet.__defaults__`), and reports explicit
     `E0_UNSCORED` upstream/runtime subtag counts (`model_contract_error`, `probe_stop_limit`,
     `http_400_or_context_limit`, `error`, `unknown_hold`).
5. `WB-05` (`no_unapproved_additions`):
   - Zero 11th leaf, zero task-ID or model-scale special cases, zero edits to frozen T-054 /
     `scripts/orchestrator/` / historical ledger entries, and multiprocessing micro-profile
     timing gate (`<= 5 min` fast pass or timing gate enforcement if `> 5 min`).

Compatible with both `python3 -B` and `python3 -O` (`_require`, zero bare `assert`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

APPROVED_DESIGN_SPEC_PATH = SCRIPT_DIR / "approved_design_spec.md"
EXPECTED_APPROVED_SPEC_SHA256 = "71c7b6edb22f9d259340d1eb50b68bd97900884c0bdfbe710601a7026d95d24b"
INITIAL_APPROVED_SPEC_SHA256 = "3f8936217b9562991c325b171dcae4f1765852333bc2138ad630c9ea8d1da581"

T054_DIR = REPO_ROOT / "outputs" / "reports" / "2026-12-02-t054-clean-track-b-bfcl"
T054_ANALYZER_PATH = T054_DIR / "analyze_t054_clean_track_b.py"
EXPECTED_T054_ANALYZER_SHA256 = "26e80f12988c38384c78ab5a443b6c6d34f782c812701d04e87f3a1747badb4a"
T054_SUMMARY_PATH = T054_DIR / "t054_layer12_deterministic_summary.json"
T054_BLIND_KEY_PATH = T054_DIR / "blind_key_manifest.json"
T054_RUNTIME_DUMP_PATH = T054_DIR / "whitebox_runtime_dump.json"

T046_SUMMARY_PATH = REPO_ROOT / "outputs" / "reports" / "2026-11-29-t046-executor-scaling-clef27b" / "t046_scaling_summary.json"
T047_SUMMARY_PATH = REPO_ROOT / "outputs" / "reports" / "2026-11-29-t047-executor-scaling-jev" / "t047_scaling_summary.json"
T052_SUMMARY_PATH = REPO_ROOT / "outputs" / "reports" / "2026-12-01-t052-jev-except-mt-self-ablation" / "t052_full6_2x2_ablation_summary.json"

SSD_EXP_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data")) / "experiments"

SCALES_ORDERED: tuple[str, ...] = ("0.8B", "2B", "4B", "9B", "35B_A3B", "27B")
NON_4B_SCALES: tuple[str, ...] = ("0.8B", "2B", "9B", "35B_A3B", "27B")

SCALE_TO_EXECUTOR_SLUG: dict[str, str] = {
    "0.8B": "qwen3.5-0.8b",
    "2B": "qwen3.5-2b",
    "4B": "qwen3.5-4b",
    "9B": "qwen3.5-9b",
    "35B_A3B": "qwen3.5-35b-a3b-awq",
    "27B": "qwen3.5-27b-awq",
}

# Exact 41 frozen BFCL 600 cohorts approved in `WB-01.1` (24,600 slots = 41 x 600)
COHORT_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # 4B anchor cohorts (3 cohorts = 1,800 slots)
    (
        "4B__N0_T037",
        "4B",
        "anchor_4b",
        "exp-20261126-t037-m04-tgate-confirm/artifacts/runs/wave0_n0/slots/N0/bfcl",
    ),
    (
        "4B__Jev_Clean_NoE3_T043",
        "4B",
        "anchor_4b",
        "exp-20261128-t043-thinking-anchor-and-progressive-m04/artifacts/runs/stage2_tgate_1468_main/slots/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "4B__Clef27B_Clean_NoE3_T045",
        "4B",
        "anchor_4b",
        "exp-20261128-t045-m04v2-clean-clef27b/artifacts/runs/wave1_tgate_bfcl_noe3_main/slots/U-Prog-Clean-NoE3/bfcl",
    ),
    # Track 1: Commercial Jev 6-tier scaling non-4B cohorts (T-047, 10 cohorts = 6,000 slots)
    (
        "0.8B__N0_T047",
        "0.8B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_n0_main/slots/qwen3.5-0.8b/N0/bfcl",
    ),
    (
        "0.8B__Jev_Clean_NoE3_T047",
        "0.8B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_noe3_main/slots/qwen3.5-0.8b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "2B__N0_T047",
        "2B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_2b_bfcl_n0_main/slots/qwen3.5-2b/N0/bfcl",
    ),
    (
        "2B__Jev_Clean_NoE3_T047",
        "2B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_2b_bfcl_noe3_main/slots/qwen3.5-2b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "9B__N0_T047",
        "9B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_9b_bfcl_n0_main/slots/qwen3.5-9b/N0/bfcl",
    ),
    (
        "9B__Jev_Clean_NoE3_T047",
        "9B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_9b_bfcl_noe3_main/slots/qwen3.5-9b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "35B_A3B__N0_T047",
        "35B_A3B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_n0_main/slots/qwen3.5-35b-a3b-awq/N0/bfcl",
    ),
    (
        "35B_A3B__Jev_Clean_NoE3_T047",
        "35B_A3B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_noe3_main/slots/qwen3.5-35b-a3b-awq/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "27B__N0_T047",
        "27B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_n0_main/slots/qwen3.5-27b-awq/N0/bfcl",
    ),
    (
        "27B__Jev_Clean_NoE3_T047",
        "27B",
        "track1_jev_scaling",
        "exp-20261129-t047-executor-scaling-jev/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_noe3_main/slots/qwen3.5-27b-awq/U-Prog-Clean-NoE3/bfcl",
    ),
    # Track 2: Local Clef-27B 6-tier scaling non-4B cohorts (T-046, 10 cohorts = 6,000 slots)
    (
        "0.8B__N0_T046",
        "0.8B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_n0_main/slots/qwen3.5-0.8b/N0/bfcl",
    ),
    (
        "0.8B__Clef27B_Clean_NoE3_T046",
        "0.8B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_noe3_main/slots/qwen3.5-0.8b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "2B__N0_T046",
        "2B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_2b_bfcl_n0_main/slots/qwen3.5-2b/N0/bfcl",
    ),
    (
        "2B__Clef27B_Clean_NoE3_T046",
        "2B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_2b_bfcl_noe3_main/slots/qwen3.5-2b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "9B__N0_T046",
        "9B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_9b_bfcl_n0_main/slots/qwen3.5-9b/N0/bfcl",
    ),
    (
        "9B__Clef27B_Clean_NoE3_T046",
        "9B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_9b_bfcl_noe3_main/slots/qwen3.5-9b/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "35B_A3B__N0_T046",
        "35B_A3B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_n0_main/slots/qwen3.5-35b-a3b-awq/N0/bfcl",
    ),
    (
        "35B_A3B__Clef27B_Clean_NoE3_T046",
        "35B_A3B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_noe3_main/slots/qwen3.5-35b-a3b-awq/U-Prog-Clean-NoE3/bfcl",
    ),
    (
        "27B__N0_T046",
        "27B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_n0_main/slots/qwen3.5-27b-awq/N0/bfcl",
    ),
    (
        "27B__Clef27B_Clean_NoE3_T046",
        "27B",
        "track2_clef27b_scaling",
        "exp-20261129-t046-executor-scaling-clef27b/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_noe3_main/slots/qwen3.5-27b-awq/U-Prog-Clean-NoE3/bfcl",
    ),
    # Track 3: Full 6-tier 2x2 role-division intermediate 3 arms (T-050 / T-051 / T-052, 18 cohorts = 10,800 slots)
    (
        "0.8B__SelfExam1_SelfMT_T050",
        "0.8B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_execjudge_main/slots/qwen3.5-0.8b/ExecJudge-NoE3/bfcl",
    ),
    (
        "0.8B__SelfExam1_JevMT_T050",
        "0.8B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_jevmt_main/slots/qwen3.5-0.8b/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "0.8B__JevExam1_SelfMT_T052",
        "0.8B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_0p8b_bfcl_jevexam1_selfmt_main/slots/qwen3.5-0.8b/JevExam1-SelfMT-NoE3/bfcl",
    ),
    (
        "2B__SelfExam1_SelfMT_T050",
        "2B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_2b_bfcl_execjudge_main/slots/qwen3.5-2b/ExecJudge-NoE3/bfcl",
    ),
    (
        "2B__SelfExam1_JevMT_T050",
        "2B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_2b_bfcl_jevmt_main/slots/qwen3.5-2b/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "2B__JevExam1_SelfMT_T052",
        "2B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_2b_bfcl_jevexam1_selfmt_main/slots/qwen3.5-2b/JevExam1-SelfMT-NoE3/bfcl",
    ),
    (
        "4B__SelfExam1_SelfMT_T050",
        "4B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_4b_bfcl_execjudge_main/slots/qwen3.5-4b/ExecJudge-NoE3/bfcl",
    ),
    (
        "4B__SelfExam1_JevMT_T050",
        "4B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_4b_bfcl_jevmt_main/slots/qwen3.5-4b/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "4B__JevExam1_SelfMT_T052",
        "4B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_4b_bfcl_jevexam1_selfmt_main/slots/qwen3.5-4b/JevExam1-SelfMT-NoE3/bfcl",
    ),
    (
        "9B__SelfExam1_SelfMT_T050",
        "9B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_9b_bfcl_execjudge_main/slots/qwen3.5-9b/ExecJudge-NoE3/bfcl",
    ),
    (
        "9B__SelfExam1_JevMT_T050",
        "9B",
        "track3_2x2_ablation",
        "exp-20261130-t050-protocol-and-mt-ablation/artifacts/runs/tgate_qwen3p5_9b_bfcl_jevmt_main/slots/qwen3.5-9b/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "9B__JevExam1_SelfMT_T052",
        "9B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_9b_bfcl_jevexam1_selfmt_main/slots/qwen3.5-9b/JevExam1-SelfMT-NoE3/bfcl",
    ),
    (
        "35B_A3B__SelfExam1_SelfMT_T051",
        "35B_A3B",
        "track3_2x2_ablation",
        "exp-20261201-t051-large-tier-self-and-jevmt-ablation/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_execjudge_main/slots/qwen3.5-35b-a3b-awq/ExecJudge-NoE3/bfcl",
    ),
    (
        "35B_A3B__SelfExam1_JevMT_T051",
        "35B_A3B",
        "track3_2x2_ablation",
        "exp-20261201-t051-large-tier-self-and-jevmt-ablation/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_jevmt_main/slots/qwen3.5-35b-a3b-awq/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "35B_A3B__JevExam1_SelfMT_T052",
        "35B_A3B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_35b_a3b_awq_bfcl_jevexam1_selfmt_main/slots/qwen3.5-35b-a3b-awq/JevExam1-SelfMT-NoE3/bfcl",
    ),
    (
        "27B__SelfExam1_SelfMT_T051",
        "27B",
        "track3_2x2_ablation",
        "exp-20261201-t051-large-tier-self-and-jevmt-ablation/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_execjudge_main/slots/qwen3.5-27b-awq/ExecJudge-NoE3/bfcl",
    ),
    (
        "27B__SelfExam1_JevMT_T051",
        "27B",
        "track3_2x2_ablation",
        "exp-20261201-t051-large-tier-self-and-jevmt-ablation/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_jevmt_main/slots/qwen3.5-27b-awq/ExecJudge-JevMT-NoE3/bfcl",
    ),
    (
        "27B__JevExam1_SelfMT_T052",
        "27B",
        "track3_2x2_ablation",
        "exp-20261201-t052-jev-except-mt-self-ablation/artifacts/runs/tgate_qwen3p5_27b_awq_bfcl_jevexam1_selfmt_main/slots/qwen3.5-27b-awq/JevExam1-SelfMT-NoE3/bfcl",
    ),
)

T054_ANCHOR_NAME_MAP: dict[str, str] = {
    "4B__N0_T037": "N0_4B_T037",
    "4B__Jev_Clean_NoE3_T043": "Jev_Clean_NoE3_T043",
    "4B__Clef27B_Clean_NoE3_T045": "Clef27B_Clean_NoE3_T045",
}

TRACK1_JEV_SCALING_PAIRS: dict[str, tuple[str, str]] = {
    "0.8B": ("0.8B__N0_T047", "0.8B__Jev_Clean_NoE3_T047"),
    "2B": ("2B__N0_T047", "2B__Jev_Clean_NoE3_T047"),
    "4B": ("4B__N0_T037", "4B__Jev_Clean_NoE3_T043"),
    "9B": ("9B__N0_T047", "9B__Jev_Clean_NoE3_T047"),
    "35B_A3B": ("35B_A3B__N0_T047", "35B_A3B__Jev_Clean_NoE3_T047"),
    "27B": ("27B__N0_T047", "27B__Jev_Clean_NoE3_T047"),
}

TRACK2_CLEF27B_SCALING_PAIRS: dict[str, tuple[str, str]] = {
    "0.8B": ("0.8B__N0_T046", "0.8B__Clef27B_Clean_NoE3_T046"),
    "2B": ("2B__N0_T046", "2B__Clef27B_Clean_NoE3_T046"),
    "4B": ("4B__N0_T037", "4B__Clef27B_Clean_NoE3_T045"),
    "9B": ("9B__N0_T046", "9B__Clef27B_Clean_NoE3_T046"),
    "35B_A3B": ("35B_A3B__N0_T046", "35B_A3B__Clef27B_Clean_NoE3_T046"),
    "27B": ("27B__N0_T046", "27B__Clef27B_Clean_NoE3_T046"),
}

TRACK3_2X2_ARMS_BY_SCALE: dict[str, dict[str, str]] = {
    "0.8B": {
        "N0": "0.8B__N0_T047",
        "Self_Self": "0.8B__SelfExam1_SelfMT_T050",
        "Self_Jev": "0.8B__SelfExam1_JevMT_T050",
        "Jev_Self": "0.8B__JevExam1_SelfMT_T052",
        "Jev_Jev": "0.8B__Jev_Clean_NoE3_T047",
    },
    "2B": {
        "N0": "2B__N0_T047",
        "Self_Self": "2B__SelfExam1_SelfMT_T050",
        "Self_Jev": "2B__SelfExam1_JevMT_T050",
        "Jev_Self": "2B__JevExam1_SelfMT_T052",
        "Jev_Jev": "2B__Jev_Clean_NoE3_T047",
    },
    "4B": {
        "N0": "4B__N0_T037",
        "Self_Self": "4B__SelfExam1_SelfMT_T050",
        "Self_Jev": "4B__SelfExam1_JevMT_T050",
        "Jev_Self": "4B__JevExam1_SelfMT_T052",
        "Jev_Jev": "4B__Jev_Clean_NoE3_T043",
    },
    "9B": {
        "N0": "9B__N0_T047",
        "Self_Self": "9B__SelfExam1_SelfMT_T050",
        "Self_Jev": "9B__SelfExam1_JevMT_T050",
        "Jev_Self": "9B__JevExam1_SelfMT_T052",
        "Jev_Jev": "9B__Jev_Clean_NoE3_T047",
    },
    "35B_A3B": {
        "N0": "35B_A3B__N0_T047",
        "Self_Self": "35B_A3B__SelfExam1_SelfMT_T051",
        "Self_Jev": "35B_A3B__SelfExam1_JevMT_T051",
        "Jev_Self": "35B_A3B__JevExam1_SelfMT_T052",
        "Jev_Jev": "35B_A3B__Jev_Clean_NoE3_T047",
    },
    "27B": {
        "N0": "27B__N0_T047",
        "Self_Self": "27B__SelfExam1_SelfMT_T051",
        "Self_Jev": "27B__SelfExam1_JevMT_T051",
        "Jev_Self": "27B__JevExam1_SelfMT_T052",
        "Jev_Jev": "27B__Jev_Clean_NoE3_T047",
    },
}

N0_STABILITY_PAIRS: dict[str, tuple[str, str]] = {
    "0.8B": ("0.8B__N0_T047", "0.8B__N0_T046"),
    "2B": ("2B__N0_T047", "2B__N0_T046"),
    "9B": ("9B__N0_T047", "9B__N0_T046"),
    "35B_A3B": ("35B_A3B__N0_T047", "35B_A3B__N0_T046"),
    "27B": ("27B__N0_T047", "27B__N0_T046"),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"T055_MULTISCALE_CLEAN_TRACK_B_ERROR: {msg}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_t054_module() -> Any:
    _require(T054_ANALYZER_PATH.is_file(), f"Missing frozen T-054 analyzer: {T054_ANALYZER_PATH}")
    actual_sha = _sha256_file(T054_ANALYZER_PATH)
    _require(
        actual_sha == EXPECTED_T054_ANALYZER_SHA256,
        f"Frozen T-054 analyzer SHA-256 mismatch: {actual_sha} != {EXPECTED_T054_ANALYZER_SHA256}",
    )
    mod_name = "analyze_t054_clean_track_b_frozen"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, T054_ANALYZER_PATH)
    _require(spec is not None and spec.loader is not None, f"Failed to load spec for {T054_ANALYZER_PATH}")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _verify_s15_spec_pin() -> str:
    _require(APPROVED_DESIGN_SPEC_PATH.is_file(), f"Missing S1.5 spec: {APPROVED_DESIGN_SPEC_PATH}")
    sha = _sha256_file(APPROVED_DESIGN_SPEC_PATH)
    _require(
        sha == EXPECTED_APPROVED_SPEC_SHA256,
        f"S1.5 approved_design_spec.md SHA-256 mismatch: {sha} != {EXPECTED_APPROVED_SPEC_SHA256}",
    )
    return sha


def _extract_turns_decoded(
    slot_dict: dict[str, Any],
    sig_to_bfcl_calls_fn: Any,
    max_step_limit: int = 20,
) -> list[list[list[str]]]:
    """Decode `turns_decoded` identically to `classify_slot_record` (`analyze_t054_clean_track_b.py:L479-L503`)."""
    turns_decoded: list[list[list[str]]] = []
    cur_turn: list[list[str]] = []
    step_in_turn = 0
    for st in slot_dict.get("step_traces") or []:
        kind = st.get("chosen_kind") or st.get("draft_a0_kind")
        sig = st["chosen_sig"] if "chosen_sig" in st else st.get("draft_a0_sig")
        if kind == "tool_call":
            step_in_turn += 1
            if step_in_turn > max_step_limit:
                turns_decoded.append(cur_turn)
                break
            calls = sig_to_bfcl_calls_fn(sig)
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
    return turns_decoded


def _classify_e0_runtime_cause(slot_dict: dict[str, Any]) -> str:
    """Detailed runtime error source subtag inside `E0_UNSCORED` (`WB-04.2`)."""
    status = str(slot_dict.get("status", "ok"))
    err_txt = str(slot_dict.get("error") or "")
    if status == "unknown_hold":
        if "HTTP_504" in err_txt or "504" in err_txt:
            return "unknown_hold::http_504"
        if "post_send_RemoteDisconnected" in err_txt or "RemoteDisconnected" in err_txt:
            return "unknown_hold::post_send_remote_disconnected"
        return "unknown_hold::other"
    if (
        "maximum context length" in err_txt
        or "131072" in err_txt
        or "196608" in err_txt
        or "max_tokens" in err_txt
        or "HTTP 400" in err_txt
    ):
        return f"{status}::http_400_or_context_limit"
    if "ProbeStop" in err_txt or "outer_query_limit" in err_txt:
        return f"{status}::probe_stop_limit"
    return f"{status}::other_unscored"


# Worker-process global state initialized once per worker
_WORKER_T054: Any = None
_WORKER_ENV: dict[str, Any] | None = None
_WORKER_LC_MOD: Any = None
_WORKER_LC_SNAPSHOT: dict[str, Any] | None = None


def _snapshot_long_context_module() -> tuple[Any, dict[str, Any]]:
    """Snapshot mutable globals in upstream BFCL `long_context.py` to isolate slots in persistent workers."""
    import bfcl_eval.eval_checker.multi_turn_eval.func_source_code.long_context as lc_mod  # type: ignore

    snap = {
        k: deepcopy(v)
        for k, v in vars(lc_mod).items()
        if k.isupper() and isinstance(v, (dict, list))
    }
    return lc_mod, snap


def _restore_long_context_module_in_place(lc_mod: Any, snap: dict[str, Any]) -> None:
    """Restore upstream `long_context.py` dicts/lists in-place so imported references stay pristine per slot."""
    for k, orig_val in snap.items():
        cur_val = getattr(lc_mod, k)
        if isinstance(orig_val, dict) and isinstance(cur_val, dict):
            cur_val.clear()
            cur_val.update(deepcopy(orig_val))
        elif isinstance(orig_val, list) and isinstance(cur_val, list):
            cur_val[:] = deepcopy(orig_val)


STATEFUL_BFCL_CLASSES: tuple[str, ...] = (
    "GorillaFileSystem",
    "MessageAPI",
    "TicketAPI",
    "TradingBot",
    "TravelAPI",
    "TwitterAPI",
    "VehicleControlAPI",
)


def _install_per_scenario_clean_hooks(
    lc_mod: Any,
    lc_snap: dict[str, Any],
    hook_counters: Counter[str] | None = None,
) -> list[str]:
    """Install unified per-`_load_scenario` clean resets across all stateful BFCL backends (`WB-04.1`).

    1. Resets `TwitterAPI.post_tweet.__defaults__ = ([], [])` on every `TwitterAPI._load_scenario`
       (upstream `posting_api.py:77,170` mutates default `mentions=[]` in-place inside `mention()`).
    2. Restores `long_context.py` module-level dicts/lists in-place on every `_load_scenario(..., long_context=True)`
       so `multi_turn_checker`, `model_backends`, and `gt_backends` each start from an identical pristine state
       without intra-slot `checker -> step-tracer` leakage (`travel_booking.py:100,109`, `vehicle_control.py:302`).
    """
    from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING  # type: ignore

    installed: list[str] = []
    for cls_name in STATEFUL_BFCL_CLASSES:
        mod = importlib.import_module(CLASS_FILE_PATH_MAPPING[cls_name])
        cls = getattr(mod, cls_name)
        orig_load = getattr(cls, "_t055_orig_load_scenario", cls._load_scenario)
        setattr(cls, "_t055_orig_load_scenario", orig_load)

        def _make_clean_loader(orig_fn: Any, target_cls: Any, is_twitter: bool) -> Any:
            def _clean_load_scenario(self: Any, scenario: dict[str, Any], long_context: bool = False) -> Any:
                if is_twitter:
                    target_cls.post_tweet.__defaults__ = ([], [])
                    if hook_counters is not None:
                        hook_counters["twitter_defaults_resets"] += 1
                if long_context:
                    _restore_long_context_module_in_place(lc_mod, lc_snap)
                    if hook_counters is not None:
                        hook_counters["long_context_resets"] += 1
                return orig_fn(self, scenario, long_context=long_context)

            return _clean_load_scenario

        cls._load_scenario = _make_clean_loader(orig_load, cls, cls_name == "TwitterAPI")
        installed.append(cls_name)
    return installed


def _run_unhooked_t054_4b_worker(
    cohort_file_lists: list[tuple[str, list[str]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Replay the 3 4B anchor cohorts sequentially in an unhooked child process to reproduce T-054 slot-by-slot."""
    t054_local = _load_t054_module()
    env_local = t054_local._load_bfcl_environment(REPO_ROOT)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for cname, fp_strs in cohort_file_lists:
        recs: dict[str, dict[str, Any]] = {}
        for idx, fp_str in enumerate(fp_strs):
            fp = Path(fp_str)
            sk = fp.stem
            raw_d = json.loads(fp.read_text(encoding="utf-8"))
            recs[sk] = t054_local.classify_slot_record(
                raw_d,
                sk,
                env_local,
                uid_prefix=f"t054_ref_{cname}_{idx}",
                capture_detailed_trace=False,
            )
        out[cname] = dict(sorted(recs.items()))
    return out


def _init_replay_worker() -> None:
    global _WORKER_T054, _WORKER_ENV, _WORKER_LC_MOD, _WORKER_LC_SNAPSHOT
    _WORKER_T054 = _load_t054_module()
    _WORKER_ENV = _WORKER_T054._load_bfcl_environment(REPO_ROOT)
    _WORKER_LC_MOD, _WORKER_LC_SNAPSHOT = _snapshot_long_context_module()
    _install_per_scenario_clean_hooks(_WORKER_LC_MOD, _WORKER_LC_SNAPSHOT)


def _process_slot_chunk(
    chunk: list[tuple[str, int, str]],
) -> list[tuple[str, str, dict[str, Any], list[list[list[str]]], str | None]]:
    _require(
        _WORKER_T054 is not None and _WORKER_ENV is not None and _WORKER_LC_SNAPSHOT is not None,
        "Worker not initialized",
    )
    out: list[tuple[str, str, dict[str, Any], list[list[list[str]]], str | None]] = []
    max_step_limit = int(_WORKER_ENV["max_step_limit"])
    for cname, idx, fp_str in chunk:
        fp = Path(fp_str)
        slot_key = fp.stem
        raw_d = json.loads(fp.read_text(encoding="utf-8"))
        rec = _WORKER_T054.classify_slot_record(
            raw_d,
            slot_key,
            _WORKER_ENV,
            uid_prefix=f"t055_{cname}_{idx}",
            capture_detailed_trace=False,
        )
        turns_dec = _extract_turns_decoded(raw_d, _WORKER_T054._sig_to_bfcl_calls, max_step_limit)
        e0_cause = _classify_e0_runtime_cause(raw_d) if not rec["scored"] else None
        out.append((cname, slot_key, rec, turns_dec, e0_cause))
    return out


def _verify_and_list_all_cohort_files() -> tuple[dict[str, list[Path]], list[str]]:
    _require(len(COHORT_SPECS) == 41, f"Expected 41 cohorts in COHORT_SPECS, got {len(COHORT_SPECS)}")
    seen_names: set[str] = set()
    files_by_cohort: dict[str, list[Path]] = {}
    canonical_slot_keys: list[str] | None = None
    for cname, scale, group, rel_dir in COHORT_SPECS:
        _require(cname not in seen_names, f"Duplicate cohort name: {cname}")
        seen_names.add(cname)
        _require(scale in SCALES_ORDERED, f"Unknown scale {scale} for {cname}")
        _ = group
        sdir = SSD_EXP_ROOT / rel_dir
        _require(sdir.is_dir(), f"Missing cohort directory for {cname}: {sdir}")
        files = sorted(sdir.glob("*.json"))
        _require(len(files) == 600, f"Expected 600 slot JSON files in {sdir}, got {len(files)}")
        keys = [fp.stem for fp in files]
        if canonical_slot_keys is None:
            canonical_slot_keys = keys
        else:
            _require(keys == canonical_slot_keys, f"Slot key set mismatch in cohort {cname}")
        files_by_cohort[cname] = files
    _require(canonical_slot_keys is not None and len(canonical_slot_keys) == 600, "Failed to load canonical 600 slot keys")
    return files_by_cohort, canonical_slot_keys  # type: ignore[return-value]


def _summarize_cohort_t055(
    t054_mod: Any,
    cname: str,
    scale: str,
    group: str,
    rel_dir: str,
    records: dict[str, dict[str, Any]],
    e0_causes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(pure_t054_summary, extended_t055_summary)` while enforcing `WB-02` & `WB-04`."""
    pure_t054 = t054_mod._summarize_cohort(records)

    # Verify 100% official_valid boolean parity on all scored slots (`WB-02.2`)
    scored_parity_ok = sum(
        1 for r in records.values() if r["scored"] and (bool(r["replay_valid"]) == bool(r["official_valid"]))
    )
    _require(
        scored_parity_ok == pure_t054["scored_slots"],
        f"Boolean parity count mismatch in {cname}: {scored_parity_ok} != {pure_t054['scored_slots']}",
    )

    # Detailed E0_UNSCORED breakdown (`WB-04.2`)
    by_up_status: Counter[str] = Counter()
    by_cls_subtag: Counter[str] = Counter()
    by_status_and_cause: Counter[str] = Counter()
    for sk, r in records.items():
        if not r["scored"]:
            up_out = str(r["upstream_outcome"])
            up_st = up_out.split(":", 1)[1] if ":" in up_out else up_out
            by_up_status[up_st] += 1
            by_cls_subtag[str(r["subtag"])] += 1
            by_status_and_cause[e0_causes[sk]] += 1

    unscored_n = int(pure_t054["unscored_slots"])
    _require(sum(by_up_status.values()) == unscored_n, f"E0 upstream status sum mismatch in {cname}")
    _require(sum(by_cls_subtag.values()) == unscored_n, f"E0 subtag sum mismatch in {cname}")
    _require(sum(by_status_and_cause.values()) == unscored_n, f"E0 cause sum mismatch in {cname}")

    # Uncontaminated single-cohort slice excluding T-042 25 mother scenarios (`WB-03.2`)
    excluded_bnums = t054_mod.T042_EXCLUDED_BASE_NUMS
    uncontam_recs = [r for r in records.values() if int(r["base_num"]) not in excluded_bnums]
    uncontam_leaf_c = Counter(r["leaf"] for r in uncontam_recs)

    ext = dict(pure_t054)
    ext["scale"] = scale
    ext["track_group"] = group
    ext["relative_slot_dir"] = rel_dir
    ext["e0_unscored_breakdown"] = {
        "total_unscored": unscored_n,
        "by_upstream_status": dict(sorted(by_up_status.items())),
        "by_classifier_subtag": dict(sorted(by_cls_subtag.items())),
        "by_status_and_cause": dict(sorted(by_status_and_cause.items())),
    }
    ext["uncontaminated_excl_t042_25_scenarios"] = {
        "total_slots": len(uncontam_recs),
        "scored_slots": sum(1 for r in uncontam_recs if r["scored"]),
        "itt_pass": int(uncontam_leaf_c.get("PASS", 0)),
        "itt_pass_rate": round(uncontam_leaf_c.get("PASS", 0) / float(len(uncontam_recs)), 6),
        "leaf_counts": {lf: int(uncontam_leaf_c.get(lf, 0)) for lf in t054_mod.CANONICAL_LEAVES},
    }
    return pure_t054, ext


def _compute_n0_to_arm_transitions_t055(
    t054_mod: Any,
    base_records: dict[str, dict[str, Any]],
    treat_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute `N0 -> intervention arm` transitions splitting `interventions >= 1` vs `== 0` (`WB-03.2`).

    Uses T-054's exact `_compute_paired_transitions` (including `full_transition_edges*` and
    `uncontaminated_doubly_scored_excl_t042_25_scenarios`) and adds
    `uncontaminated_itt_excl_t042_25_scenarios` while keeping all T-054 keys intact.
    """
    base_dict = t054_mod._compute_paired_transitions(base_records, treat_records)
    keys = sorted(base_records.keys())
    excluded_bnums = t054_mod.T042_EXCLUDED_BASE_NUMS
    uncontam_itt_keys = [k for k in keys if int(base_records[k]["base_num"]) not in excluded_bnums]

    def _uncontam_itt_quads(pkeys: list[str]) -> dict[str, Any]:
        q_all: Counter[str] = Counter()
        q_ge1: Counter[str] = Counter()
        q_eq0: Counter[str] = Counter()
        for k in pkeys:
            lb, lt = base_records[k]["leaf"], treat_records[k]["leaf"]
            ge1 = int(treat_records[k]["interventions"]) >= 1
            if lb == "PASS" and lt == "PASS":
                q = "both_pass"
            elif lb != "PASS" and lt == "PASS":
                q = "helped"
            elif lb == "PASS" and lt != "PASS":
                q = "hurt"
            else:
                q = "both_fail"
            q_all[q] += 1
            if ge1:
                q_ge1[q] += 1
            else:
                q_eq0[q] += 1
        return {
            "pair_count": len(pkeys),
            "quadrants_all": dict(sorted(q_all.items())),
            "quadrants_interventions_ge1": dict(sorted(q_ge1.items())),
            "quadrants_interventions_eq0_sampling_drift": dict(sorted(q_eq0.items())),
        }

    out = dict(base_dict)
    out["uncontaminated_itt_excl_t042_25_scenarios"] = _uncontam_itt_quads(uncontam_itt_keys)
    return out


def _compute_decoded_divergence_transitions(
    t054_mod: Any,
    arm_a_records: dict[str, dict[str, Any]],
    arm_a_decoded: dict[str, list[list[list[str]]]],
    arm_b_records: dict[str, dict[str, Any]],
    arm_b_decoded: dict[str, list[list[list[str]]]],
) -> dict[str, Any]:
    """Pairwise `arm_a -> arm_b` transition splitting `decoded_diff` vs `decoded_identical` (`WB-03.2`)."""
    keys = sorted(arm_a_records.keys())
    _require(keys == sorted(arm_b_records.keys()), "Mismatched slot keys in arm-to-arm comparison")

    def _slice_decoded_summary(pair_keys: list[str]) -> dict[str, Any]:
        quad = Counter()
        quad_diff = Counter()
        quad_ident = Counter()
        matrix: Counter[str] = Counter()
        matrix_diff: Counter[str] = Counter()
        matrix_ident: Counter[str] = Counter()
        helped_from = Counter()
        helped_from_diff = Counter()
        helped_from_ident = Counter()
        hurt_to = Counter()
        hurt_to_diff = Counter()
        hurt_to_ident = Counter()
        both_fail = Counter()
        both_fail_diff = Counter()
        both_fail_ident = Counter()

        for k in pair_keys:
            ra, rb = arm_a_records[k], arm_b_records[k]
            la, lb = ra["leaf"], rb["leaf"]
            # Two slot runs are decoded_identical iff their decoded tool-call sequences turns_decoded match (WB-03.2)
            is_ident = arm_a_decoded[k] == arm_b_decoded[k]
            is_diff = not is_ident
            edge = f"{la} -> {lb}"
            matrix[edge] += 1
            if is_diff:
                matrix_diff[edge] += 1
            else:
                matrix_ident[edge] += 1

            if la == "PASS" and lb == "PASS":
                q = "both_pass"
            elif la != "PASS" and lb == "PASS":
                q = "helped"
                helped_from[la] += 1
                if is_diff:
                    helped_from_diff[la] += 1
                else:
                    helped_from_ident[la] += 1
            elif la == "PASS" and lb != "PASS":
                q = "hurt"
                hurt_to[lb] += 1
                if is_diff:
                    hurt_to_diff[lb] += 1
                else:
                    hurt_to_ident[lb] += 1
            else:
                q = "both_fail"
                both_fail[edge] += 1
                if is_diff:
                    both_fail_diff[edge] += 1
                else:
                    both_fail_ident[edge] += 1

            quad[q] += 1
            if is_diff:
                quad_diff[q] += 1
            else:
                quad_ident[q] += 1

        # On doubly-scored pairs, deterministic replay implies identical `turns_decoded` cannot flip PASS/fail
        return {
            "pair_count": len(pair_keys),
            "decoded_diff_count": sum(quad_diff.values()),
            "decoded_identical_count": sum(quad_ident.values()),
            "quadrants_all": dict(sorted(quad.items())),
            "quadrants_decoded_diff": dict(sorted(quad_diff.items())),
            "quadrants_decoded_identical": dict(sorted(quad_ident.items())),
            "helped_origin_leaf_all": dict(sorted(helped_from.items())),
            "helped_origin_leaf_decoded_diff": dict(sorted(helped_from_diff.items())),
            "helped_origin_leaf_decoded_identical": dict(sorted(helped_from_ident.items())),
            "hurt_destination_leaf_all": dict(sorted(hurt_to.items())),
            "hurt_destination_leaf_decoded_diff": dict(sorted(hurt_to_diff.items())),
            "hurt_destination_leaf_decoded_identical": dict(sorted(hurt_to_ident.items())),
            "top_both_fail_transitions": dict(both_fail.most_common(15)),
            "top_both_fail_transitions_decoded_diff": dict(both_fail_diff.most_common(15)),
            "top_both_fail_transitions_decoded_identical": dict(both_fail_ident.most_common(15)),
            "full_transition_edges": dict(sorted(matrix.items())),
            "full_transition_edges_decoded_diff": dict(sorted(matrix_diff.items())),
            "full_transition_edges_decoded_identical": dict(sorted(matrix_ident.items())),
        }

    doubly_scored = [k for k in keys if arm_a_records[k]["scored"] and arm_b_records[k]["scored"]]
    non_doubly_scored = [k for k in keys if not (arm_a_records[k]["scored"] and arm_b_records[k]["scored"])]
    excluded_bnums = t054_mod.T042_EXCLUDED_BASE_NUMS
    uncontam_itt = [k for k in keys if int(arm_a_records[k]["base_num"]) not in excluded_bnums]
    uncontam_doubly_scored = [
        k for k in doubly_scored if int(arm_a_records[k]["base_num"]) not in excluded_bnums
    ]

    res_ds = _slice_decoded_summary(doubly_scored)
    _require(
        res_ds["quadrants_decoded_identical"].get("helped", 0) == 0
        and res_ds["quadrants_decoded_identical"].get("hurt", 0) == 0,
        "Doubly-scored identical turns_decoded must have 0 helped/hurt flips under deterministic classifier",
    )

    return {
        "itt_600": _slice_decoded_summary(keys),
        "doubly_scored": res_ds,
        "non_doubly_scored_count": len(non_doubly_scored),
        "non_doubly_scored_edges": dict(
            sorted(
                Counter(
                    f"{arm_a_records[k]['leaf']} -> {arm_b_records[k]['leaf']}"
                    for k in non_doubly_scored
                ).items()
            )
        ),
        "uncontaminated_itt_excl_t042_25_scenarios": _slice_decoded_summary(uncontam_itt),
        "uncontaminated_doubly_scored_excl_t042_25_scenarios": _slice_decoded_summary(uncontam_doubly_scored),
    }


def _compute_leaf_2x2_decomposition(
    canonical_leaves: tuple[str, ...],
    cohort_summaries: dict[str, dict[str, Any]],
    arms_map: dict[str, str],
) -> dict[str, Any]:
    """Exact leaf-by-leaf dual-path telescopic & `2x2` interaction decomposition across 5 arms."""
    l_n0 = cohort_summaries[arms_map["N0"]]["leaf_counts"]
    l_ss = cohort_summaries[arms_map["Self_Self"]]["leaf_counts"]
    l_sj = cohort_summaries[arms_map["Self_Jev"]]["leaf_counts"]
    l_js = cohort_summaries[arms_map["Jev_Self"]]["leaf_counts"]
    l_jj = cohort_summaries[arms_map["Jev_Jev"]]["leaf_counts"]

    per_leaf: dict[str, dict[str, int]] = {}
    inter_sum = 0
    for lf in canonical_leaves:
        v_n0, v_ss, v_sj, v_js, v_jj = l_n0[lf], l_ss[lf], l_sj[lf], l_js[lf], l_jj[lf]
        c_proto = v_ss - v_n0
        c_mt_given_self = v_sj - v_ss
        c_exam1_given_jev_mt = v_jj - v_sj
        c_exam1_given_self_mt = v_js - v_ss
        c_mt_given_jev_exam1 = v_jj - v_js
        c_total = v_jj - v_n0
        diag_swap = v_js - v_sj
        inter_a = c_mt_given_jev_exam1 - c_mt_given_self
        inter_b = c_exam1_given_jev_mt - c_exam1_given_self_mt
        _require(inter_a == inter_b, f"2x2 interaction symmetry broken on leaf {lf}")
        _require(
            c_proto + c_mt_given_self + c_exam1_given_jev_mt == c_total,
            f"Path A telescopic mismatch on leaf {lf}",
        )
        _require(
            c_proto + c_exam1_given_self_mt + c_mt_given_jev_exam1 == c_total,
            f"Path B telescopic mismatch on leaf {lf}",
        )
        inter_sum += inter_a
        per_leaf[lf] = {
            "N0": v_n0,
            "Self_Self": v_ss,
            "Self_Jev": v_sj,
            "Jev_Self": v_js,
            "Jev_Jev": v_jj,
            "C_total__JJ_minus_N0": c_total,
            "C_proto__SS_minus_N0": c_proto,
            "PathA_C_mt_jev_given_self_exam1__SJ_minus_SS": c_mt_given_self,
            "PathA_C_exam1_jev_given_jev_mt__JJ_minus_SJ": c_exam1_given_jev_mt,
            "PathB_C_exam1_jev_given_self_mt__JS_minus_SS": c_exam1_given_self_mt,
            "PathB_C_mt_jev_given_jev_exam1__JJ_minus_JS": c_mt_given_jev_exam1,
            "Diagonal_swap__JS_minus_SJ": diag_swap,
            "Interaction_2x2": inter_a,
        }
    _require(inter_sum == 0, f"10-leaf interaction terms must sum to 0, got {inter_sum}")
    return per_leaf


def _verify_cross_report_pass_counts(cohort_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Cross-verify all 41 cohort `scored_slots` and `itt_pass` against frozen T-046, T-047, T-052 summaries."""
    t46 = json.loads(T046_SUMMARY_PATH.read_text(encoding="utf-8"))
    t47 = json.loads(T047_SUMMARY_PATH.read_text(encoding="utf-8"))
    t52 = json.loads(T052_SUMMARY_PATH.read_text(encoding="utf-8"))

    verified_cohorts = 0
    # Verify Track 2 + 4B Clef against T-046
    for scale, (n0_c, cl_c) in TRACK2_CLEF27B_SCALING_PAIRS.items():
        slug = SCALE_TO_EXECUTOR_SLUG[scale]
        ref_n0 = t46["tier_summaries"][slug]["N0"]["bfcl_600"]
        ref_cl = t46["tier_summaries"][slug]["U-Prog-Clean-NoE3"]["bfcl_600"]
        _require(
            cohort_summaries[n0_c]["itt_pass"] == int(ref_n0["n_pass"])
            and cohort_summaries[n0_c]["scored_slots"] == int(ref_n0["n_scored_ok"]),
            f"T-046 parity mismatch on {n0_c}",
        )
        _require(
            cohort_summaries[cl_c]["itt_pass"] == int(ref_cl["n_pass"])
            and cohort_summaries[cl_c]["scored_slots"] == int(ref_cl["n_scored_ok"]),
            f"T-046 parity mismatch on {cl_c}",
        )
        verified_cohorts += 2

    # Verify Track 1 against T-047
    for scale, (n0_c, jv_c) in TRACK1_JEV_SCALING_PAIRS.items():
        slug = SCALE_TO_EXECUTOR_SLUG[scale]
        ref_n0 = t47["tier_summaries"][slug]["N0"]["bfcl_600"]
        ref_jv = t47["tier_summaries"][slug]["U-Prog-Clean-NoE3"]["bfcl_600"]
        _require(
            cohort_summaries[n0_c]["itt_pass"] == int(ref_n0["n_pass"])
            and cohort_summaries[n0_c]["scored_slots"] == int(ref_n0["n_scored_ok"]),
            f"T-047 parity mismatch on {n0_c}",
        )
        _require(
            cohort_summaries[jv_c]["itt_pass"] == int(ref_jv["n_pass"])
            and cohort_summaries[jv_c]["scored_slots"] == int(ref_jv["n_scored_ok"]),
            f"T-047 parity mismatch on {jv_c}",
        )
        verified_cohorts += 2

    # Verify all 30 cohorts of 6 x 5 matrix against T-052
    t52_arm_key_map = {
        "N0": "N0",
        "Self_Self": "ExecJudge-NoE3",
        "Self_Jev": "ExecJudge-JevMT-NoE3",
        "Jev_Self": "JevExam1-SelfMT-NoE3",
        "Jev_Jev": "U-Prog-Clean-NoE3",
    }
    for scale, amap in TRACK3_2X2_ARMS_BY_SCALE.items():
        slug = SCALE_TO_EXECUTOR_SLUG[scale]
        for short_arm, cname in amap.items():
            ref_a = t52["arms_by_tier_bfcl_600"][slug][t52_arm_key_map[short_arm]]
            _require(
                cohort_summaries[cname]["itt_pass"] == int(ref_a["n_pass"])
                and cohort_summaries[cname]["scored_slots"] == int(ref_a["n_scored_ok"]),
                f"T-052 parity mismatch on {cname}",
            )
            verified_cohorts += 1

    return {
        "t046_scaling_summary_verified": True,
        "t047_scaling_summary_verified": True,
        "t052_full6_2x2_summary_verified": True,
        "cross_checked_arm_checks": verified_cohorts,
    }


def run_probe_1_slot(out_dir: Path) -> dict[str, Any]:
    """Generate S2.5 wire-level runtime dump on 1 real slot across all 41 cohorts (`WB-01`..`WB-05`)."""
    spec_sha = _verify_s15_spec_pin()
    t054_mod = _load_t054_module()
    env = t054_mod._load_bfcl_environment(REPO_ROOT)
    lc_mod, lc_snap = _snapshot_long_context_module()
    hook_counters: Counter[str] = Counter()
    installed_hook_classes = _install_per_scenario_clean_hooks(lc_mod, lc_snap, hook_counters=hook_counters)
    files_by_cohort, canonical_keys = _verify_and_list_all_cohort_files()
    out_dir.mkdir(parents=True, exist_ok=True)

    t054_dump = json.loads(T054_RUNTIME_DUMP_PATH.read_text(encoding="utf-8"))
    probed_slot_key = str(t054_dump["probed_slot_key"])
    _require(probed_slot_key in canonical_keys, f"Probed slot {probed_slot_key} not in canonical 600 keys")

    max_step_limit = int(env["max_step_limit"])
    classifications_41: dict[str, dict[str, Any]] = {}
    decoded_41: dict[str, list[list[list[str]]]] = {}
    detailed_samples: dict[str, Any] = {}

    for cname, _scale, _grp, _rel in COHORT_SPECS:
        slot_fp = SSD_EXP_ROOT / _rel / f"{probed_slot_key}.json"
        raw_d = json.loads(slot_fp.read_text(encoding="utf-8"))
        want_det = cname in ("4B__N0_T037", "4B__Jev_Clean_NoE3_T043", "4B__JevExam1_SelfMT_T052")
        rec = t054_mod.classify_slot_record(
            raw_d,
            probed_slot_key,
            env,
            uid_prefix=f"s25_t055_{cname}",
            capture_detailed_trace=want_det,
        )
        if want_det:
            detailed_samples[cname] = rec["detailed_trace"]
        classifications_41[cname] = {k: v for k, v in rec.items() if k != "detailed_trace"}
        decoded_41[cname] = _extract_turns_decoded(raw_d, t054_mod._sig_to_bfcl_calls, max_step_limit)

    # Probe 1 real long_context slot to prove intra-slot per-`_load_scenario` resets fire across checker + tracers (`WB-04.1`)
    lc_probe_fp = next(fp for fp in files_by_cohort["4B__N0_T037"] if "long_context" in fp.stem)
    lc_before = int(hook_counters["long_context_resets"])
    lc_rec = t054_mod.classify_slot_record(
        json.loads(lc_probe_fp.read_text(encoding="utf-8")),
        lc_probe_fp.stem,
        env,
        uid_prefix="s25_lc_boundary_probe",
        capture_detailed_trace=False,
    )
    lc_resets_in_single_slot = int(hook_counters["long_context_resets"]) - lc_before
    _require(
        lc_resets_in_single_slot >= 3,
        f"Expected >=3 intra-slot _load_scenario(..., long_context=True) resets, got {lc_resets_in_single_slot}",
    )

    # Verify 4B 3-cohort byte-for-byte parity on probed slot against T-054 runtime dump (`WB-03.1`)
    for t055_name, t054_name in T054_ANCHOR_NAME_MAP.items():
        got_j = json.dumps(classifications_41[t055_name], ensure_ascii=False, sort_keys=True)
        exp_j = json.dumps(
            t054_dump["three_cohort_classifications_on_same_slot"][t054_name],
            ensure_ascii=False,
            sort_keys=True,
        )
        _require(got_j == exp_j, f"4B probed slot mismatch vs T-054 on {t055_name}")

    # Dynamically discover first observed unscored slot per distinct runtime error source (`WB-04.2`, 0 task_id hardcodes)
    seen_e0_causes: set[str] = set()
    e0_probes: list[dict[str, Any]] = []
    for cname, _scale, _grp, rel_dir in COHORT_SPECS:
        for fp in files_by_cohort[cname]:
            raw_u = json.loads(fp.read_text(encoding="utf-8"))
            if (not raw_u.get("scored", True)) or raw_u.get("status", "ok") != "ok":
                cause = _classify_e0_runtime_cause(raw_u)
                if cause not in seen_e0_causes:
                    seen_e0_causes.add(cause)
                    sk = fp.stem
                    rec_u = t054_mod.classify_slot_record(raw_u, sk, env, uid_prefix=f"s25_e0_{len(e0_probes)}")
                    _require(
                        rec_u["leaf"] == "E0_UNSCORED" and not rec_u["scored"],
                        f"Expected E0_UNSCORED on {cname}/{sk}",
                    )
                    e0_probes.append(
                        {
                            "cohort": cname,
                            "slot_key": sk,
                            "classify_slot_record_output": rec_u,
                            "detailed_runtime_cause": cause,
                        }
                    )
        if len(seen_e0_causes) >= 6:
            break
    _require(len(e0_probes) == 6, f"Expected all 6 distinct E0 runtime causes in probe, got {len(e0_probes)}")

    # Demonstrate both paired splitters (`interventions >= 1/== 0` and `decoded_diff / decoded_identical`) on probed slot
    demo_n0_to_jev_4b = _compute_n0_to_arm_transitions_t055(
        t054_mod,
        {probed_slot_key: classifications_41["4B__N0_T037"]},
        {probed_slot_key: classifications_41["4B__Jev_Clean_NoE3_T043"]},
    )
    demo_2x2_js_to_jj_4b = _compute_decoded_divergence_transitions(
        t054_mod,
        {probed_slot_key: classifications_41["4B__JevExam1_SelfMT_T052"]},
        {probed_slot_key: decoded_41["4B__JevExam1_SelfMT_T052"]},
        {probed_slot_key: classifications_41["4B__Jev_Clean_NoE3_T043"]},
        {probed_slot_key: decoded_41["4B__Jev_Clean_NoE3_T043"]},
    )

    dump = {
        "schema_version": 1,
        "task_id": "T-055",
        "approved_design_spec_sha256": spec_sha,
        "imported_t054_analyzer_path": str(T054_ANALYZER_PATH.relative_to(REPO_ROOT)),
        "imported_t054_analyzer_sha256": EXPECTED_T054_ANALYZER_SHA256,
        "shared_classifier_function": "analyze_t054_clean_track_b.classify_slot_record",
        "verified_cohort_count": len(files_by_cohort),
        "verified_total_slot_files": sum(len(v) for v in files_by_cohort.values()),
        "probed_slot_key": probed_slot_key,
        "t054_4b_three_cohort_byte_match_on_probed_slot": True,
        "per_scenario_clean_hook_probe": {
            "installed_stateful_classes": installed_hook_classes,
            "probed_long_context_slot_key": lc_probe_fp.stem,
            "probed_long_context_leaf": lc_rec["leaf"],
            "intra_slot_long_context_resets_fired": lc_resets_in_single_slot,
            "total_probe_hook_counts": dict(sorted(hook_counters.items())),
        },
        "all_41_cohorts_classifications_on_probed_slot": classifications_41,
        "sample_deepcopy_public_state_traces_on_probed_slot": {
            cname: {
                "section_B_category": det["section_B"]["category"],
                "section_B_upstream_outcome": det["section_B"]["upstream_outcome"],
                "section_B_trace_steps_on_t_eval": det["section_B"]["trace_steps_on_t_eval"],
                "section_B_native_checker_details": det["section_B"]["native_checker_details"],
            }
            for cname, det in detailed_samples.items()
        },
        "e0_unscored_subtag_fidelity_probes": e0_probes,
        "splitter_probe_n0_to_jev_4b": demo_n0_to_jev_4b["doubly_scored"],
        "splitter_probe_2x2_js_to_jj_4b": demo_2x2_js_to_jj_4b["doubly_scored"],
    }
    dump_path = out_dir / "whitebox_runtime_dump.json"
    dump_path.write_text(
        json.dumps(dump, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return dump


def _execute_multiprocessing_replay(
    cohort_subset: list[tuple[str, str, str, str]],
    workers: int,
    chunk_size: int = 50,
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, list[list[list[str]]]]],
    dict[str, dict[str, str]],
    float,
]:
    chunks: list[list[tuple[str, int, str]]] = []
    cur: list[tuple[str, int, str]] = []
    for cname, _scale, _grp, rel_dir in cohort_subset:
        sdir = SSD_EXP_ROOT / rel_dir
        files = sorted(sdir.glob("*.json"))
        _require(len(files) == 600, f"Expected 600 files in {sdir}, got {len(files)}")
        for idx, fp in enumerate(files):
            cur.append((cname, idx, str(fp)))
            if len(cur) >= chunk_size:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)

    records_by_cohort: dict[str, dict[str, dict[str, Any]]] = {c[0]: {} for c in cohort_subset}
    decoded_by_cohort: dict[str, dict[str, list[list[list[str]]]]] = {c[0]: {} for c in cohort_subset}
    e0_causes_by_cohort: dict[str, dict[str, str]] = {c[0]: {} for c in cohort_subset}

    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_replay_worker) as pool:
        for batch_out in pool.imap_unordered(_process_slot_chunk, chunks):
            for cname, slot_key, rec, turns_dec, e0_cause in batch_out:
                records_by_cohort[cname][slot_key] = rec
                decoded_by_cohort[cname][slot_key] = turns_dec
                if e0_cause is not None:
                    e0_causes_by_cohort[cname][slot_key] = e0_cause
    wall_sec = time.monotonic() - t0

    # Normalize key order deterministically
    for cname in list(records_by_cohort.keys()):
        records_by_cohort[cname] = dict(sorted(records_by_cohort[cname].items()))
        decoded_by_cohort[cname] = dict(sorted(decoded_by_cohort[cname].items()))
        e0_causes_by_cohort[cname] = dict(sorted(e0_causes_by_cohort[cname].items()))

    return records_by_cohort, decoded_by_cohort, e0_causes_by_cohort, wall_sec


def run_micro_profile(out_dir: Path, workers: int) -> dict[str, Any]:
    """Small-sample multiprocessing benchmark (`WB-05.3`) to verify wall-clock before full 24,600-slot replay."""
    _verify_s15_spec_pin()
    _verify_and_list_all_cohort_files()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample 2 diverse cohorts (1,200 slots): 4B N0 + 27B Jev Clean-NoE3
    sample_specs = [c for c in COHORT_SPECS if c[0] in ("4B__N0_T037", "27B__Jev_Clean_NoE3_T047")]
    _require(len(sample_specs) == 2, "Failed to select 2 micro-profile cohorts")
    recs, _dec, _e0, wall_sec = _execute_multiprocessing_replay(sample_specs, workers=workers, chunk_size=50)
    evaluated = sum(len(v) for v in recs.values())
    _require(evaluated == 1200, f"Expected 1,200 micro-profile slots, got {evaluated}")

    slots_per_sec = evaluated / max(wall_sec, 1e-9)
    projected_full_sec = 24600.0 / slots_per_sec
    profile = {
        "schema_version": 1,
        "task_id": "T-055",
        "workers": workers,
        "sample_cohorts": [c[0] for c in sample_specs],
        "sample_slots": evaluated,
        "sample_wall_sec": round(wall_sec, 4),
        "sample_slots_per_sec": round(slots_per_sec, 2),
        "projected_24600_wall_sec": round(projected_full_sec, 2),
        "projected_24600_wall_min": round(projected_full_sec / 60.0, 3),
        "exceeds_5min_gate": bool(projected_full_sec > 300.0),
    }
    (out_dir / "t055_micro_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return profile


def build_full_summary_payload(
    out_dir: Path,
    workers: int,
) -> tuple[dict[str, Any], float]:
    spec_sha = _verify_s15_spec_pin()
    t054_mod = _load_t054_module()
    _verify_and_list_all_cohort_files()

    # Check WB-05.3 micro-profile gate before full 24,600-slot run
    mp_path = out_dir / "t055_micro_profile.json"
    _require(mp_path.is_file(), "Run --micro-profile before --run-full per WB-05.3")
    mp_doc = json.loads(mp_path.read_text(encoding="utf-8"))
    _require(
        not mp_doc.get("exceeds_5min_gate", True),
        f"Projected wall-clock {mp_doc.get('projected_24600_wall_sec')}s > 300s; run timing gate first",
    )

    records_by_cohort, decoded_by_cohort, e0_causes_by_cohort, wall_sec = _execute_multiprocessing_replay(
        list(COHORT_SPECS), workers=workers, chunk_size=50
    )

    pure_t054_summaries: dict[str, dict[str, Any]] = {}
    cohort_summaries: dict[str, dict[str, Any]] = {}
    for cname, scale, grp, rel_dir in COHORT_SPECS:
        pure_s, ext_s = _summarize_cohort_t055(
            t054_mod=t054_mod,
            cname=cname,
            scale=scale,
            group=grp,
            rel_dir=rel_dir,
            records=records_by_cohort[cname],
            e0_causes=e0_causes_by_cohort[cname],
        )
        pure_t054_summaries[cname] = pure_s
        cohort_summaries[cname] = ext_s

    total_slots = sum(cs["total_slots"] for cs in cohort_summaries.values())
    total_scored = sum(cs["scored_slots"] for cs in cohort_summaries.values())
    total_unscored = sum(cs["unscored_slots"] for cs in cohort_summaries.values())
    _require(total_slots == 24600, f"Expected 24,600 total slots, got {total_slots}")
    _require(total_scored + total_unscored == 24600, "Scored + unscored slots != 24,600")

    # WB-03.1: Verify true 600/600 slot-by-slot byte identity on 4B N0 & 4B Jev,
    # 599/600 slot-by-slot byte identity + sole 1-slot clean-isolation delta on 4B Clef27B,
    # and 96/96 blind-trace slot-record & key-field identity against T-054 (Approval A, 2026-12-03)
    files_by_cohort_map, _ = _verify_and_list_all_cohort_files()
    t054_4b_file_lists = [
        ("4B__N0_T037", [str(p) for p in files_by_cohort_map["4B__N0_T037"]]),
        ("4B__Jev_Clean_NoE3_T043", [str(p) for p in files_by_cohort_map["4B__Jev_Clean_NoE3_T043"]]),
        ("4B__Clef27B_Clean_NoE3_T045", [str(p) for p in files_by_cohort_map["4B__Clef27B_Clean_NoE3_T045"]]),
    ]
    ref_ctx = mp.get_context("spawn")
    with ref_ctx.Pool(processes=1) as ref_pool:
        unhooked_4b_records = ref_pool.apply(_run_unhooked_t054_4b_worker, (t054_4b_file_lists,))

    t054_ref = json.loads(T054_SUMMARY_PATH.read_text(encoding="utf-8"))
    for t055_name, t054_name in T054_ANCHOR_NAME_MAP.items():
        unhooked_sum = t054_mod._summarize_cohort(unhooked_4b_records[t055_name])
        _require(
            json.dumps(unhooked_sum, ensure_ascii=False, sort_keys=True)
            == json.dumps(t054_ref["cohorts"][t054_name], ensure_ascii=False, sort_keys=True),
            f"Unhooked T-054 sequential reference did not reproduce T-054 summary on {t055_name}",
        )

    def _slot_level_byte_diffs(
        clean_recs: dict[str, dict[str, Any]],
        unhooked_recs: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        _require(clean_recs.keys() == unhooked_recs.keys(), "4B slot key set mismatch")
        diffs_out: list[dict[str, Any]] = []
        for sk in sorted(clean_recs.keys()):
            b_clean = json.dumps(clean_recs[sk], ensure_ascii=False, sort_keys=True)
            b_unhook = json.dumps(unhooked_recs[sk], ensure_ascii=False, sort_keys=True)
            if b_clean != b_unhook:
                diffs_out.append(
                    {
                        "slot_key": sk,
                        "t054_unhooked_leaf": unhooked_recs[sk]["leaf"],
                        "t055_clean_leaf": clean_recs[sk]["leaf"],
                        "t054_unhooked_subtag": unhooked_recs[sk]["subtag"],
                        "t055_clean_subtag": clean_recs[sk]["subtag"],
                    }
                )
        return diffs_out

    n0_slot_diffs = _slot_level_byte_diffs(records_by_cohort["4B__N0_T037"], unhooked_4b_records["4B__N0_T037"])
    jev_slot_diffs = _slot_level_byte_diffs(
        records_by_cohort["4B__Jev_Clean_NoE3_T043"], unhooked_4b_records["4B__Jev_Clean_NoE3_T043"]
    )
    clef_slot_diffs = _slot_level_byte_diffs(
        records_by_cohort["4B__Clef27B_Clean_NoE3_T045"], unhooked_4b_records["4B__Clef27B_Clean_NoE3_T045"]
    )
    _require(len(n0_slot_diffs) == 0, f"Expected 0 slot diffs on 4B N0, got {n0_slot_diffs}")
    _require(len(jev_slot_diffs) == 0, f"Expected 0 slot diffs on 4B Jev, got {jev_slot_diffs}")
    _require(len(clef_slot_diffs) == 1, f"Expected exactly 1 clean-isolation slot diff on 4B Clef27B, got {clef_slot_diffs}")
    _require(
        clef_slot_diffs[0]["t054_unhooked_leaf"] == "N3a_EMPTY_TURN_DIRTY_WRITE"
        and clef_slot_diffs[0]["t055_clean_leaf"] == "N4b_QUERY_ARG_MISMATCH",
        f"Unexpected 4B Clef27B single-slot transition: {clef_slot_diffs[0]}",
    )

    for t055_name, t054_name in (
        ("4B__N0_T037", "N0_4B_T037"),
        ("4B__Jev_Clean_NoE3_T043", "Jev_Clean_NoE3_T043"),
    ):
        got_bytes = json.dumps(pure_t054_summaries[t055_name], ensure_ascii=False, sort_keys=True)
        exp_bytes = json.dumps(t054_ref["cohorts"][t054_name], ensure_ascii=False, sort_keys=True)
        _require(got_bytes == exp_bytes, f"Byte-level cohort summary mismatch vs T-054 on {t055_name}")

    pure_4b_n0_to_jev = t054_mod._compute_paired_transitions(
        records_by_cohort["4B__N0_T037"], records_by_cohort["4B__Jev_Clean_NoE3_T043"]
    )
    _require(
        json.dumps(pure_4b_n0_to_jev, ensure_ascii=False, sort_keys=True)
        == json.dumps(t054_ref["paired_transitions"]["N0_to_Jev_Clean_NoE3"], ensure_ascii=False, sort_keys=True),
        "Byte-level paired transition mismatch vs T-054 on N0_to_Jev_Clean_NoE3",
    )

    clef_pure_lc = pure_t054_summaries["4B__Clef27B_Clean_NoE3_T045"]["leaf_counts"]
    clef_t054_lc = t054_ref["cohorts"]["Clef27B_Clean_NoE3_T045"]["leaf_counts"]
    clef_leaf_deltas = {
        lf: int(clef_pure_lc[lf]) - int(clef_t054_lc[lf])
        for lf in t054_mod.CANONICAL_LEAVES
        if int(clef_pure_lc[lf]) != int(clef_t054_lc[lf])
    }
    _require(
        clef_leaf_deltas == {"N3a_EMPTY_TURN_DIRTY_WRITE": -1, "N4b_QUERY_ARG_MISMATCH": 1},
        f"Unexpected 4B Clef27B leaf delta vs T-054: {clef_leaf_deltas}",
    )

    blind_key_doc = json.loads(T054_BLIND_KEY_PATH.read_text(encoding="utf-8"))
    _require(len(blind_key_doc["pairs"]) == 48, "Expected 48 pairs in T-054 blind_key_manifest.json")
    blind_96_record_byte_matches = 0
    blind_96_key_field_matches = 0
    for p_entry in blind_key_doc["pairs"]:
        sk = str(p_entry["slot_key"])
        r_n0 = records_by_cohort["4B__N0_T037"][sk]
        r_jv = records_by_cohort["4B__Jev_Clean_NoE3_T043"][sk]
        u_n0 = unhooked_4b_records["4B__N0_T037"][sk]
        u_jv = unhooked_4b_records["4B__Jev_Clean_NoE3_T043"][sk]
        _require(
            json.dumps(r_n0, ensure_ascii=False, sort_keys=True) == json.dumps(u_n0, ensure_ascii=False, sort_keys=True)
            and json.dumps(r_jv, ensure_ascii=False, sort_keys=True) == json.dumps(u_jv, ensure_ascii=False, sort_keys=True),
            f"Blind-pair slot record byte mismatch on {sk}",
        )
        blind_96_record_byte_matches += 2
        tx_arm, ty_arm = str(p_entry["Trace_X_arm"]), str(p_entry["Trace_Y_arm"])
        _require({tx_arm, ty_arm} == {"N0_4B_T037", "Jev_Clean_NoE3_T043"}, f"Unexpected blind arms on {sk}")
        tx_exp = r_n0["leaf"] if tx_arm == "N0_4B_T037" else r_jv["leaf"]
        ty_exp = r_n0["leaf"] if ty_arm == "N0_4B_T037" else r_jv["leaf"]
        iv_n = int(r_jv["interventions"])
        if r_n0["leaf"] == "PASS" and r_jv["leaf"] == "PASS":
            exp_st = "both_pass"
        elif r_n0["leaf"] != "PASS" and r_jv["leaf"] == "PASS":
            exp_st = "helped_int_ge1" if iv_n >= 1 else "helped_int_eq0"
        elif r_n0["leaf"] == "PASS" and r_jv["leaf"] != "PASS":
            exp_st = "hurt_int_ge1" if iv_n >= 1 else "hurt_int_eq0"
        else:
            exp_st = "both_fail"
        exp_w = round(
            blind_key_doc["population_strata_uncontaminated_485"][exp_st]
            / float(blind_key_doc["sampled_strata_quotas_48"][exp_st]),
            6,
        )
        _require(
            r_n0["task_id"] == p_entry["task_id"]
            and r_n0["category"] == p_entry["category"]
            and int(r_n0["base_num"]) == int(p_entry["base_num"])
            and int(r_n0["seed"]) == int(p_entry["seed"])
            and iv_n == int(p_entry["jev_interventions"])
            and exp_st == p_entry["stratum"]
            and exp_w == p_entry["post_stratified_weight_uncontam_4strata"]
            and r_n0["leaf"] == p_entry["N0_programmatic_Q1"]
            and r_jv["leaf"] == p_entry["Jev_Clean_NoE3_programmatic_Q1"]
            and tx_exp == p_entry["Trace_X_programmatic_Q1"]
            and ty_exp == p_entry["Trace_Y_programmatic_Q1"],
            f"Slot-level key-field mismatch vs T-054 blind_key_manifest on {sk}",
        )
        blind_96_key_field_matches += 2
    _require(blind_96_record_byte_matches == 96 and blind_96_key_field_matches == 96, "Expected 96/96 blind trace matches")

    t054_clef_isolation_audit = {
        "unhooked_t054_3cohort_summaries_reproduced_byte_identical": True,
        "n0_4b_600_byte_identical": True,
        "n0_4b_slot_byte_identical_count": "600/600",
        "jev_4b_600_byte_identical": True,
        "jev_4b_slot_byte_identical_count": "600/600",
        "n0_to_jev_4b_paired_byte_identical": True,
        "blind_48_pairs_96_traces_slot_record_byte_identical": f"{blind_96_record_byte_matches}/96",
        "blind_48_pairs_96_traces_key_fields_identical": f"{blind_96_key_field_matches}/96",
        "clef27b_4b_unchanged_slot_byte_identical_count": "599/600",
        "clef27b_4b_sole_changed_slot": clef_slot_diffs[0],
        "clef27b_4b_pass_count": int(clef_pure_lc["PASS"]),
        "clef27b_4b_n3_n4_six_leaf_sum": sum(
            int(clef_pure_lc[lf])
            for lf in (
                "N3a_EMPTY_TURN_DIRTY_WRITE",
                "N3b_MISSING_STATE_TOOL",
                "N3c_POST_GOAL_OVERWRITE",
                "N3d_INNER_PARAM_OR_ORDER_ERR",
                "N4a_MISSING_QUERY_TOOL",
                "N4b_QUERY_ARG_MISMATCH",
            )
        ),
        "clef27b_4b_clean_minus_t054_leaf_deltas": clef_leaf_deltas,
    }

    cross_report_audit = _verify_cross_report_pass_counts(cohort_summaries)

    # Track 1: Commercial Jev 6-tier scaling law (`H14` pairing)
    track1_jev: dict[str, Any] = {}
    for scale in SCALES_ORDERED:
        n0_c, jv_c = TRACK1_JEV_SCALING_PAIRS[scale]
        n0_l = cohort_summaries[n0_c]["leaf_counts"]
        jv_l = cohort_summaries[jv_c]["leaf_counts"]
        track1_jev[scale] = {
            "n0_cohort": n0_c,
            "jev_cohort": jv_c,
            "n0_leaf_counts": n0_l,
            "jev_leaf_counts": jv_l,
            "net_leaf_deltas_jev_minus_n0": {lf: jv_l[lf] - n0_l[lf] for lf in t054_mod.CANONICAL_LEAVES},
            "paired_transitions": _compute_n0_to_arm_transitions_t055(
                t054_mod, records_by_cohort[n0_c], records_by_cohort[jv_c]
            ),
        }

    # Track 2: Local Clef-27B 6-tier scaling law (`H16` pairing) + cross-judge leaf comparison vs Jev
    track2_clef: dict[str, Any] = {}
    cross_judge_clef_vs_jev: dict[str, Any] = {}
    for scale in SCALES_ORDERED:
        n0_c, cl_c = TRACK2_CLEF27B_SCALING_PAIRS[scale]
        _n0_j, jv_c = TRACK1_JEV_SCALING_PAIRS[scale]
        n0_l = cohort_summaries[n0_c]["leaf_counts"]
        cl_l = cohort_summaries[cl_c]["leaf_counts"]
        jv_l = cohort_summaries[jv_c]["leaf_counts"]
        track2_clef[scale] = {
            "n0_cohort": n0_c,
            "clef27b_cohort": cl_c,
            "n0_leaf_counts": n0_l,
            "clef27b_leaf_counts": cl_l,
            "net_leaf_deltas_clef27b_minus_n0": {lf: cl_l[lf] - n0_l[lf] for lf in t054_mod.CANONICAL_LEAVES},
            "paired_transitions": _compute_n0_to_arm_transitions_t055(
                t054_mod, records_by_cohort[n0_c], records_by_cohort[cl_c]
            ),
        }
        cross_judge_clef_vs_jev[scale] = {
            "clef27b_cohort": cl_c,
            "jev_cohort": jv_c,
            "marginal_leaf_deltas_clef27b_minus_jev": {
                lf: cl_l[lf] - jv_l[lf] for lf in t054_mod.CANONICAL_LEAVES
            },
            "n3_n4_six_leaf_sum_clef27b": sum(
                cl_l[lf]
                for lf in (
                    "N3a_EMPTY_TURN_DIRTY_WRITE",
                    "N3b_MISSING_STATE_TOOL",
                    "N3c_POST_GOAL_OVERWRITE",
                    "N3d_INNER_PARAM_OR_ORDER_ERR",
                    "N4a_MISSING_QUERY_TOOL",
                    "N4b_QUERY_ARG_MISMATCH",
                )
            ),
            "n3_n4_six_leaf_sum_jev": sum(
                jv_l[lf]
                for lf in (
                    "N3a_EMPTY_TURN_DIRTY_WRITE",
                    "N3b_MISSING_STATE_TOOL",
                    "N3c_POST_GOAL_OVERWRITE",
                    "N3d_INNER_PARAM_OR_ORDER_ERR",
                    "N4a_MISSING_QUERY_TOOL",
                    "N4b_QUERY_ARG_MISMATCH",
                )
            ),
        }

    # Baseline stability control (`WB-01.2`: `T-047 N0` vs `T-046 N0` on the 5 non-4B scales)
    n0_stability: dict[str, Any] = {}
    for scale in NON_4B_SCALES:
        c47, c46 = N0_STABILITY_PAIRS[scale]
        l47 = cohort_summaries[c47]["leaf_counts"]
        l46 = cohort_summaries[c46]["leaf_counts"]
        n0_stability[scale] = {
            "n0_t047_cohort": c47,
            "n0_t046_cohort": c46,
            "n0_t047_leaf_counts": l47,
            "n0_t046_leaf_counts": l46,
            "marginal_leaf_deltas_t046_minus_t047": {
                lf: l46[lf] - l47[lf] for lf in t054_mod.CANONICAL_LEAVES
            },
            "max_abs_leaf_delta": max(abs(l46[lf] - l47[lf]) for lf in t054_mod.CANONICAL_LEAVES),
            "l1_total_variation_slots": sum(abs(l46[lf] - l47[lf]) for lf in t054_mod.CANONICAL_LEAVES) // 2,
            "paired_decoded_divergence": _compute_decoded_divergence_transitions(
                t054_mod,
                records_by_cohort[c47],
                decoded_by_cohort[c47],
                records_by_cohort[c46],
                decoded_by_cohort[c46],
            ),
        }

    # Track 3: Full 6-tier `2x2` role-division matrix (`H19` pairing, 5 arms per scale)
    track3_2x2: dict[str, Any] = {}
    arm_pair_specs = (
        ("PathA_step2__SelfSelf_to_SelfJev", "Self_Self", "Self_Jev"),
        ("PathA_step3__SelfJev_to_JevJev", "Self_Jev", "Jev_Jev"),
        ("PathB_step2__SelfSelf_to_JevSelf", "Self_Self", "Jev_Self"),
        ("PathB_step3__JevSelf_to_JevJev", "Jev_Self", "Jev_Jev"),
        ("Diagonal__SelfJev_to_JevSelf", "Self_Jev", "Jev_Self"),
        ("Full2x2__SelfSelf_to_JevJev", "Self_Self", "Jev_Jev"),
    )
    for scale in SCALES_ORDERED:
        amap = TRACK3_2X2_ARMS_BY_SCALE[scale]
        c_n0 = amap["N0"]
        n0_to_arms = {
            f"N0_to_{arm_key}": _compute_n0_to_arm_transitions_t055(
                t054_mod, records_by_cohort[c_n0], records_by_cohort[cname]
            )
            for arm_key, cname in amap.items()
            if arm_key != "N0"
        }
        inter_arm_paths = {
            edge_name: _compute_decoded_divergence_transitions(
                t054_mod,
                records_by_cohort[amap[src_k]],
                decoded_by_cohort[amap[src_k]],
                records_by_cohort[amap[dst_k]],
                decoded_by_cohort[amap[dst_k]],
            )
            for edge_name, src_k, dst_k in arm_pair_specs
        }
        track3_2x2[scale] = {
            "cohorts": amap,
            "leaf_2x2_decomposition": _compute_leaf_2x2_decomposition(
                t054_mod.CANONICAL_LEAVES, cohort_summaries, amap
            ),
            "n0_to_intervention_arms": n0_to_arms,
            "pairwise_role_division_paths": inter_arm_paths,
        }

    # Global E0_UNSCORED roll-up across all 24,600 slots (`WB-04.2`)
    global_e0_status: Counter[str] = Counter()
    global_e0_subtag: Counter[str] = Counter()
    global_e0_cause: Counter[str] = Counter()
    for cs in cohort_summaries.values():
        eb = cs["e0_unscored_breakdown"]
        for k, v in eb["by_upstream_status"].items():
            global_e0_status[k] += int(v)
        for k, v in eb["by_classifier_subtag"].items():
            global_e0_subtag[k] += int(v)
        for k, v in eb["by_status_and_cause"].items():
            global_e0_cause[k] += int(v)

    summary = {
        "schema_version": 1,
        "task_id": "T-055",
        "approved_design_spec_sha256": spec_sha,
        "initial_approved_design_spec_sha256": INITIAL_APPROVED_SPEC_SHA256,
        "imported_t054_analyzer_sha256": EXPECTED_T054_ANALYZER_SHA256,
        "total_cohorts_evaluated": len(COHORT_SPECS),
        "total_slots_evaluated": total_slots,
        "total_scored_slots": total_scored,
        "total_unscored_slots": total_unscored,
        "boolean_parity_matches": f"{total_scored}/{total_scored}",
        "exact_rollup_verified_all_41_cohorts": True,
        "t054_4b_anchor_parity_and_clean_isolation_audit": t054_clef_isolation_audit,
        "t054_48_pair_96_trace_slot_identical": True,
        "cross_report_parity_audit": cross_report_audit,
        "t042_excluded_mother_scenario_count": len(t054_mod.T042_EXCLUDED_BASE_NUMS),
        "t042_excluded_mother_scenarios": sorted(t054_mod.T042_EXCLUDED_BASE_NUMS),
        "global_e0_unscored_breakdown": {
            "total_unscored": total_unscored,
            "by_upstream_status": dict(sorted(global_e0_status.items())),
            "by_classifier_subtag": dict(sorted(global_e0_subtag.items())),
            "by_status_and_cause": dict(sorted(global_e0_cause.items())),
        },
        "cohorts": cohort_summaries,
        "track1_jev_scaling": track1_jev,
        "track2_clef27b_scaling": track2_clef,
        "cross_judge_clef27b_vs_jev": cross_judge_clef_vs_jev,
        "n0_baseline_stability_t047_vs_t046": n0_stability,
        "track3_2x2_role_division": track3_2x2,
    }
    return summary, wall_sec


def main() -> None:
    parser = argparse.ArgumentParser(description="T-055 Multi-Scale Clean Track B Analyzer")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--probe-1-slot", action="store_true", help="Run S2.5 1-slot wire-level runtime dump")
    parser.add_argument("--micro-profile", action="store_true", help="Run WB-05.3 multiprocessing micro-profile")
    parser.add_argument("--run-full", action="store_true", help="Run full 41-cohort (24,600-slot) replay")
    parser.add_argument("--verify-only", action="store_true", help="Recompute and verify byte parity vs saved summary")
    args = parser.parse_args()

    _require(
        args.probe_1_slot or args.micro_profile or args.run_full or args.verify_only,
        "Specify at least one of --probe-1-slot, --micro-profile, --run-full, --verify-only",
    )

    if args.probe_1_slot:
        dump = run_probe_1_slot(args.out_dir)
        print(
            json.dumps(
                {
                    "stage": "probe_1_slot",
                    "probed_slot_key": dump["probed_slot_key"],
                    "verified_cohorts": dump["verified_cohort_count"],
                    "verified_slot_files": dump["verified_total_slot_files"],
                    "t054_4b_byte_match": dump["t054_4b_three_cohort_byte_match_on_probed_slot"],
                },
                ensure_ascii=False,
            )
        )

    if args.micro_profile:
        prof = run_micro_profile(args.out_dir, workers=args.workers)
        print(json.dumps({"stage": "micro_profile", **prof}, ensure_ascii=False))

    if args.run_full:
        summary, wall_sec = build_full_summary_payload(args.out_dir, workers=args.workers)
        out_path = args.out_dir / "t055_multiscale_clean_track_b_summary.json"
        payload_txt = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        out_path.write_text(payload_txt, encoding="utf-8")
        print(
            json.dumps(
                {
                    "stage": "run_full",
                    "wall_sec": round(wall_sec, 2),
                    "total_slots_evaluated": summary["total_slots_evaluated"],
                    "boolean_parity_matches": summary["boolean_parity_matches"],
                    "summary_bytes": len(payload_txt.encode("utf-8")),
                    "summary_sha256": hashlib.sha256(payload_txt.encode("utf-8")).hexdigest(),
                },
                ensure_ascii=False,
            )
        )

    if args.verify_only:
        out_path = args.out_dir / "t055_multiscale_clean_track_b_summary.json"
        _require(out_path.is_file(), f"Missing summary file for --verify-only: {out_path}")
        expected_bytes = out_path.read_bytes()
        summary, wall_sec = build_full_summary_payload(args.out_dir, workers=args.workers)
        actual_bytes = (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _require(actual_bytes == expected_bytes, "Byte-level mismatch on --verify-only recomputation")
        print(
            json.dumps(
                {
                    "stage": "verify_only",
                    "byte_identical": True,
                    "wall_sec": round(wall_sec, 2),
                    "sha256": hashlib.sha256(actual_bytes).hexdigest(),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
