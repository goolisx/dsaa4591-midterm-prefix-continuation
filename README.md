# DSAA 4591 Final-Year Project — Midterm Milestone Source Code

**Project Title:** *Evaluation and Training Optimization of Agent Capabilities in Small Language Models under Resource-Constrained Environments*  
**Project ID:** `#385` · **Course:** DSAA 4591 Final-Year Capstone Project (2026–27)  
**Author:** Jianxi LI (`50013394`) · **Supervisor:** Prof. Xiaowen CHU · **Affiliation:** DSA Thrust, HKUST(GZ)  
**Milestone Snapshot:** 15 December 2026

---

## 1. Overview

This repository contains the self-contained source code, frozen calibration profiles, evaluation/attribution scripts, aggregate summary artifacts, offline contract tests, and LaTeX/figure sources corresponding **strictly to the submitted DSAA 4591 Midterm Milestone Report and Supplementary Technical Appendix**.

We study a training-free, intra-step **Prefix–Continuation** collaboration protocol for multi-turn tool-use agents:

$$a_t = (f_{\mathrm{III}} \circ f_{\mathrm{II}} \circ f_{\mathrm{I}})(s_t)$$

1. **Stage I ($f_{\mathrm{I}}$, Isolated Prefix Nomination):** The frozen SLM Executor ($E$) samples an unconstrained initial action $a_0 = (\phi_0, \theta_0)$ concurrently with an isolated System-1 Judge ($J$: commercial `Jev` or local open-weights `Clef-27B`) scoring discrete prefixes $\mathcal{A}_t = \{\text{tool}_1, \dots, \text{tool}_K\} \cup \{\text{ASK}, \text{COMPLETE}\}$ with **0 characters of $a_0$ exposed** and **0 generated argument tokens**.
2. **Stage II ($f_{\mathrm{II}}$, Confidence-Cliff Gate):** Whenever $q_t$ has low top-3 mass ($M_3(q_t) < \tau_{\text{mass}}$) or agrees in prefix family with $\phi_0$, the gate returns $\mathcal{E}_t = \varnothing$ and adopts $a_0$ directly at zero regeneration cost ($\sim 78\%$ of `Qwen3.5-4B` steps); otherwise it forwards only confident disagreeing prefixes across the calibrated probability cliff ($m^* \le 3$).
3. **Stage III ($f_{\mathrm{III}}$, Prefix-Pinned Continuation & Unlabeled Arbitration):** Each nominated prefix $\phi \in \mathcal{E}_t$ is pinned via serving-layer FSM grammar masks (`tool_choice`) on untouched conversation history $s_t$ (100% syntax compliance, 100% KV-cache prefix reuse; empty-argument tools emitted directly as `{}`). Retaining $a_0$ alongside completed continuations in a provenance-stripped permuted candidate pool, $J$ selects the final action $a_t$ (ties or singletons fall back to $a_0$).

---

## 2. Report & Technical Appendix → Source Code Mapping

| Report / Appendix Location | Reported Artifact / Finding | Primary Source Files |
| :--- | :--- | :--- |
| **Report §3.1, Fig. 1; App. §A.1–A.2** | Formal 3-stage architecture $a_t = (f_{\mathrm{III}} \circ f_{\mathrm{II}} \circ f_{\mathrm{I}})(s_t)$, FSM `tool_choice` masks, confidence-cliff gate & frozen calibration profiles (`Jev`, `Clef-27B`, `Self`) | **Final Clean 3-Stage Controllers:** `experiments/exp-20261214-t064-nosandbox-2x2-scaling/m04_v2_3_split_judge_nosandbox_controller.py`, `experiments/exp-20261204-t057-m04v23-component-ablation/m04_v2_3_component_ablation_controller.py`, `experiments/exp-20261128-t045-m04v2-clean-clef27b/m04_v2_3_controller.py`; **Gate & Shared Primitives:** `experiments/exp-20261125-t036-m04-online-harness/{calibrate_m04_thresholds.py,m04_core.py}` *(Note: `m04_core.py` provides shared action/schema primitives and the early pre-Clean T-036 baseline harness)*; **Calibration Profiles:** `**/t*_calibrated_profile*.json` |
| **Report §3.2, §4.1, Table 1; App. §A.3, Table B.1** | `Qwen3.5-4B` *BFCL v4* 600-run / 325-cluster benchmark (`35.8% → 55.7% Jev / 51.5% Clef-27B`), `4B Self-Judged 41.0%`, 4-sample voting `43.8%`, `4B-Thinking (32k) 46.8%`, Entry-Only `52.5%/50.2%`, LOO ablations (`w/o Stage-I Isolation`, `w/o FSM Lock`), `311` zero-contact slice (`57.9%/56.6%`) | `experiments/exp-20261126-t037-m04-tgate-confirm/t037_tgate_manifest.json`, `experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json`, `experiments/exp-20261128-t043-thinking-anchor-and-progressive-m04/run_bfcl_t043_episode.py`, `experiments/exp-20261204-t057-m04v23-component-ablation/{run_bfcl_t057_episode.py,analyze_t057_component_ablation.py}`, `outputs/reports/2026-11-28-t043-thinking-anchor-and-progressive-m04/t043_analysis_summary.json`, `outputs/reports/2026-12-04-t057-m04v23-component-ablation/t057_component_ablation_summary.json` |
| **Report §4.1, Table 1** | Pure 1-Way Cascade (`50.8% Jev / 50.3% Clef-27B`) without $a_0$ retention or Stage-III arbitration | `experiments/exp-20261209-t061-pure-draftless-judge-argmax/{pure_draftless_controller.py,run_bfcl_t061_episode.py,analyze_t061_pure_draftless.py}`, `outputs/reports/2026-12-09-t061-pure-draftless-judge-argmax/t061_pure_draftless_summary.json` |
| **Report §4.2, Fig. 2; App. §B.2** | Preview-free `2×2` multi-scale role-swap sweep across `0.8B–27B` (`18,000` paired runs), Holm–Bonferroni & 20,000 cluster sign-flip permutation tests, 3 collaboration regimes, `27B [Self, Jev] 62.5%` (`1/11` API cost) | `experiments/exp-20261214-t064-nosandbox-2x2-scaling/{m04_v2_3_split_judge_nosandbox_controller.py,run_bfcl_t064_episode.py,analyze_t064_nosandbox_2x2_scaling.py}`, `experiments/exp-20261129-t047-executor-scaling-jev/{run_bfcl_t047_episode.py,analyze_t047_scaling.py}`, `experiments/exp-20261201-t052-jev-except-mt-self-ablation/run_bfcl_t052_episode.py`, `outputs/reports/2026-12-01-t051-large-tier-self-and-jevmt-ablation/t051_full6_ablation_summary.json`, `outputs/reports/2026-12-14-t064-nosandbox-2x2-scaling/t064_nosandbox_2x2_scaling_summary.json` |
| **Report §4.2; App. §B.3, Table B.2** | Inverted-U post-unlock refusal peak (`9B: 111 → 13`), exhaustive 600-run 4-bucket failure partition, deterministic ground-truth suffix replay (`89.1% Jev / 91.4% Clef-27B`), theory–empirics closure | `outputs/reports/2026-12-02-t054-clean-track-b-bfcl/{analyze_t054_clean_track_b.py,t054_clean_track_b_full_summary.json}`, `outputs/reports/2026-12-03-t055-multiscale-clean-track-b/analyze_t055_multiscale_clean_track_b.py`, `outputs/reports/2026-12-05-t058-m04v23-mathematical-foundations/analyze_t058_math_foundations.py`, `outputs/reports/2026-12-06-t059-unified-theory-empirics-reconciliation/{analyze_t059_unified_reconciliation.py,t059_unified_reconciliation_summary.json}` |
| **Report §3.1, §4.2; App. §B.3** | Left-pole boundary audit on *ALFWorld* (`1,999` legal commands, `0` open parameter slots; `25%–29%` soft-prompt compliance) | `outputs/reports/2026-11-30-t048-alfworld-degeneracy-and-benchmark-replacement/{dissect_alfworld_degeneracy_and_candidates.py,t048_degeneracy_and_benchmark_matrix.json}`, `experiments/exp-20261125-t036-m04-online-harness/run_alfworld_episode.py` |
| **Early Exploration Lineage (Oct–Nov 2026)** | Progression from SLM on-demand delegation and per-step Route-Fill / stepwise tool planning to derived parameter views, bounded subtask execution, isolated numbered local planning, and normalized-entropy-gated micro-trees | `src/benchmark_probe/` (`on_demand.py`, `stepwise.py`, `planning_processor.py`, `parameter_views.py`, `goal_window.py`, `subtask_executor.py`, `numbered_local_planner.py`, `affordance_projector.py`, `entropy_gated_core.py`, `self_judge_and_2x2_core.py`) |
| **Shared Environment Layer** | *BFCL v4* programmatic AST/state checkers, per-episode instance isolation, and *ALFWorld* TextWorld adapters | `src/benchmark_probe/` (`bfcl_round_probe.py`, `bfcl_instance_isolation.py`, `alfworld_direct.py`, etc.) & `src/fyp_pilot/` |
| **Report, Appendix & Figures** | XeLaTeX report/appendix sources, standalone TikZ Fig. 1 white-box graph, prebuilt vector PDFs, and Fig. 2 vector generator reading `t064_nosandbox_2x2_scaling_summary.json` | `outputs/reports/2026-12-15-dsaa4591-midterm-submission-archive/{DSAA4591_Midterm_Report_Jianxi_LI.tex,DSAA4591_Midterm_Technical_Appendix_Jianxi_LI.tex,figures/fig1_protocol.tex,figures/fig1_protocol.pdf,figures/fig2_regimes.pdf,figures/build_paper_figures.py,figures/svg_to_pdf.swift}` |

### 2.1 Code-Level Operator Notes (Exact Implementation Correspondence)

For transparent white-box traceability between the compact notation in `Report §3.1` / `App. §A.2` and the exact executed Python operators:
- **Stage-II Gate (`calibrate_m04_thresholds.py:route_action_state` & `compute_m_star`):** Before cliff truncation, a high-confidence top-1 rule (`2-3_force`: $p_{(1)} \ge \tau_{\text{abs\_top1}}$ and $\Delta_1 \ge \tau_{\text{abs\_gap}}$) pins the single top-1 prefix `[phi_(1)]`. Otherwise, if $M_3(q_t) < \tau_{\text{mass}}$ or no cliff qualifies (`m_star == 0`), the gate adopts $a_0$ (`2-1_pass`). When a cliff qualifies, `compute_m_star` iterates $r = 1 \dots \min(m_{\max}, K-1)$ ($m_{\max}=3$) and selects the deepest index $r$ satisfying $\Delta_r \ge \tau_{\text{cliff}}$ and $p_{(r)} > 1/K$, followed by prefix-family agreement (`TERMINAL_ACTIONS` / same tool) and allowed-action / zero-arg schema guards in the controllers.
- **Stage-III Dialogue Modes (`ASK` / `COMPLETE`):** Controllers enforce `tool_choice="none"` while appending an ephemeral `role="system"` mode directive to `messages[0]` on that single decoding request; persistent append-only conversation history $s_t$ remains untouched with zero injected user turns (`_assert_zero_fake_user_injection`).

---

## 3. Repository Structure

```text
src/                        # Shared BFCL v4 & ALFWorld environment-isolation, early planning lineage & checkers
experiments/                # Three-stage protocol controllers, serving clients, frozen configs, runners & tests
outputs/reports/            # Track B deterministic state-replay scripts, aggregate summary JSONs, LaTeX & figures
SOURCE_MANIFEST.json        # Complete file list with byte sizes and SHA-256 digests
README.md                   # This document
```

---

## 4. Offline Verification & Build Notes

### Quick Offline Verification (Zero GPU / Zero External API Required)

```bash
# 1. Verify 100% Python syntax compilation
find src experiments outputs -name "*.py" -print0 | xargs -0 python3 -m py_compile

# 2. Run pure offline protocol, affordance, ablation, and mathematical contract tests (51 run & pass; 3 internal-archive tests skipped)
(PYTHONPATH=src python3 -m unittest discover -s src/benchmark_probe -p "test_*.py")
(cd experiments/exp-20261125-t036-m04-online-harness/tests && python3 -m unittest test_t036_m04_contracts.py)
(cd experiments/exp-20261204-t057-m04v23-component-ablation/tests && python3 -m unittest test_t057_component_ablation.py)
(cd outputs/reports/2026-12-05-t058-m04v23-mathematical-foundations/tests && python3 -m unittest test_t058_math_foundations.py)

# 3. Compile Midterm Report / Technical Appendix PDFs with XeLaTeX (requires Times New Roman, Arial, Courier New)
(cd outputs/reports/2026-12-15-dsaa4591-midterm-submission-archive && TEXINPUTS=./figures: xelatex DSAA4591_Midterm_Report_Jianxi_LI.tex)
(cd outputs/reports/2026-12-15-dsaa4591-midterm-submission-archive && xelatex DSAA4591_Midterm_Technical_Appendix_Jianxi_LI.tex)
```

### Runtime Configuration (for Re-Running Live Benchmark Evaluations)

- `FYP_REPO_ROOT`: Optional override for repository root (defaults automatically to checkout root).
- `FYP_DATA_ROOT`: Directory holding external benchmark datasets (*BFCL v4* upstream checkout, *ALFWorld* game files) and run outputs (defaults to `./data`).
- `TYPESAFE_API_KEY` or `TYPESAFE_API_KEY_FILE`: Credentials for the commercial `Jev` API (never bundled).
- OpenAI-compatible `vLLM` serving URLs (e.g., `--vllm-urls http://127.0.0.1:8000`) for frozen `Qwen3.5` (`0.8B–27B`) executors and local `Clef-27B` judge server (`t045_clef_decision_server.py`).

### Scope & Exclusions

To keep this public milestone snapshot clean, focused, and privacy-safe:
- **Excluded:** Raw per-episode trace logs, model weights, API credentials, private cluster SSH/deployment scripts, third-party benchmark datasets, internal project worklogs, and unreleased Spring 2027 external-suite pilots (`tau2-bench`, `WorkBench`, OS/DB suites).
- **Included:** Complete midterm algorithm implementations, serving adapters, frozen calibration profiles, task manifests, deterministic state-replay attribution scripts, aggregate summary JSONs backing every table and figure, pure offline unit tests, and LaTeX/figure sources (including prebuilt vector figure PDFs).
