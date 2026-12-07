"""T-059 offline reconciliation of the frozen BFCL ablations and calibration data."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPS = ROOT / "experiments"
T057 = EXPS / "exp-20261204-t057-m04v23-component-ablation"
sys.path[:0] = [str(T057), str(HERE.parent / "2026-12-05-t058-m04v23-mathematical-foundations")]
import analyze_t058_math_foundations as t58
import analyze_t057_component_ablation as t57
import analyze_t054_clean_track_b as t54
import analyze_t055_multiscale_clean_track_b as t55
from calibrate_t041_jev_tdev import TERMINAL_ACTIONS, is_offline_same_as_draft, nll_quantized
from calibrate_m04_thresholds import scale_probs_temp, sorted_distribution

SPEC = HERE / "approved_design_spec.md"
PIN = "e490ed5144d2faf7049582c376e9027cbf329f64c3e548c914ce5a95d54054a4"
SUMMARY = HERE / "t059_unified_reconciliation_summary.json"
PROFILE = HERE / "t059_micro_profile.json"
DUMP = HERE / "whitebox_runtime_dump.json"
ANCHOR_SLOT = "multi_turn_miss_func__s2__multi_turn_miss_func_87"
DOOMED_ANCHOR_SLOT = "multi_turn_miss_param__s0__multi_turn_miss_param_33"
HOLDOUT_ANCHOR_SLOT = "multi_turn_miss_func__s0__multi_turn_miss_func_45"
MODEL_RECONCILED_PASS_SLOT = "multi_turn_miss_param__s0__multi_turn_miss_param_27"
SELF_CLEANED_SLOT = "multi_turn_miss_param__s1__multi_turn_miss_param_29"
THINK = "B4-Think-T1"
JEV = "Jev-Clean-NoE3"
CLEF = "Clef-Clean-NoE3"
BO4 = "4B-Bo4-Sandbox"
MODELS = {"Jev": "Jev", "Clef-27B": "Clef"}
CLEAN = "S_EXEC_CLEAN"
WRITE = "S_EXEC_PRIOR_RECONCILABLE_WRITE"
DOOMED = "U_DOOMED_IRREVERSIBLE"
HOLD = "S_ABSTAIN_HOLDOUT"
STATES = (CLEAN, WRITE, DOOMED, HOLD)
SLICES = ("bfcl_600", "bfcl_311_zero_contact", "bfcl_le16k_567")
WORKERS = min(10, os.cpu_count() or 4)
read = t58.read


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def frozen_files():
    raw = SPEC.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == PIN, "T-059 approved design SHA-256")
    block = raw.decode().split("### `WB-01`")[1].split("### `WB-02`")[0]
    pairs = re.findall(r"`([^`\n]+)`（SHA-256: `([a-f0-9]{64})`", block)
    _require(len(pairs) == 21, "WB-01 requires 21 hashes")
    files = {}
    for name, digest in pairs:
        path = ROOT / name
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        files[path.name] = path
    return files


def verify_frozen_inputs():
    files = frozen_files()
    manifest = read(files["t037_tgate_manifest.json"])["environments"]["bfcl"]["slots"]
    entries = {row["slot_id"]: row for row in manifest}
    _require(len(manifest) == len(entries) == 600, "BFCL manifest")
    reference = read(files["t057_component_ablation_summary.json"])
    paths = t57.cohort_files(t55.SSD_EXP_ROOT / T057.name / "artifacts/runs",
                             ["bfcl::" + key for key in entries])
    paths[THINK] = list((t55.SSD_EXP_ROOT / t57.T043 / "artifacts/runs/stage0_tgate_868_main/slots"
                         / THINK / "bfcl").glob("*.json"))
    directories, outcomes, short_keys = {}, {}, set()
    for arm, arm_paths in paths.items():
        directory, = {p.parent for p in arm_paths}
        directories[arm] = directory
        _require(len(arm_paths) == 600 and {p.stem for p in arm_paths} == entries.keys(), arm)
        outcomes[arm] = {}
        for p in arm_paths:
            slot = read(p)
            _require(slot["slot_id"] == p.stem, str(p))
            outcomes[arm][p.stem] = {k: slot[k] for k in ("task_success", "status", "scored")}
            if arm == JEV and max((int((s.get("draft_a0_usage") or {}).get("prompt_tokens") or 0)
                                   for s in slot["step_traces"]), default=0) <= 16384:
                short_keys.add(p.stem)
        expected = 281 if arm == THINK else reference["cohorts"][arm]["slices"]["bfcl_600"]["itt_pass"]
        _require(sum(t57._strict_slot_outcome(r)[0] for r in outcomes[arm].values()) == expected, arm)
    _require(len(directories) == 19 and len(short_keys) == 567, "cohort and context counts")
    return files, entries, directories, outcomes, short_keys


def classify_prefix_salvageability(slot_dict, slot_key, env, uid_prefix):
    rec = t54.classify_slot_record(slot_dict, slot_key, env, uid_prefix)
    if not rec["scored"]:
        return rec
    tid, cat = rec["task_id"], rec["category"]
    entry, gt = env["data_by_id"][tid], env["gt_by_id"][tid]
    t_eval = rec["t_fail"] if rec["t_fail"] is not None else max(i for i, g in enumerate(gt) if g)
    turns = t55._extract_turns_decoded(slot_dict, t54._sig_to_bfcl_calls, env["max_step_limit"])
    utils = env["mt_utils"]
    m_uid, g_uid = uid_prefix + "_prefix_m", uid_prefix + "_prefix_g"
    initial = entry["initial_config"], entry["involved_classes"]
    arguments = tid, "long_context" in cat, True
    cumulative = []
    dirty = False
    suffix_ok = None
    try:
        _, m_inst = utils.execute_multi_turn_func_call([], *initial, m_uid, *arguments)
        _, g_inst = utils.execute_multi_turn_func_call([], *initial, g_uid, *arguments)
        for tr in range(t_eval):
            before = t54._public_state_snapshot(m_inst) if not gt[tr] else None
            for calls in turns[tr]:
                result, m_inst = utils.execute_multi_turn_func_call(calls, *initial, m_uid, *arguments)
                cumulative.extend(result)
            if not gt[tr] and before != t54._public_state_snapshot(m_inst):
                dirty = True
            if gt[tr]:
                _, g_inst = utils.execute_multi_turn_func_call(gt[tr], *initial, g_uid, *arguments)
        if not gt[t_eval]:
            dq2 = HOLD
            missing_tool = cat == "multi_turn_miss_func" and t_eval < min(map(int, entry["missed_function"]))
            tag = "holdout_missing_tool" if missing_tool else "holdout_missing_param"
        else:
            suffix_ok = True
            cum_m_res = list(cumulative)
            for tr in range(t_eval, len(gt)):
                if not gt[tr]:
                    continue
                m_out, m_inst = t54._run_calls_on_cloned_instances(
                    utils, m_inst, gt[tr], *initial, tid, arguments[1], m_uid + "_suffix")
                g_out, g_inst = t54._run_calls_on_cloned_instances(
                    utils, g_inst, gt[tr], *initial, tid, arguments[1], g_uid + "_suffix")
                cum_m_res.extend(m_out)
                if not (env["state_checker"](m_inst, g_inst)["valid"]
                        and env["response_checker"](cum_m_res, g_out, tr)["valid"]):
                    suffix_ok = False
                    break
            if rec["leaf"] != "PASS" and not suffix_ok:
                dq2 = DOOMED
                tag = "prior_empty_gt_doomed" if dirty else "prior_active_turn_hidden_state_doomed"
            elif dirty:
                dq2 = WRITE
                tag = "reconciled_by_model_pass" if rec["leaf"] == "PASS" and not suffix_ok else "reconciled_by_gt_suffix"
            else:
                dq2, tag = CLEAN, "clean_prefix"
    finally:
        for uid in (m_uid, g_uid):
            t54._cleanup_mt_globals(utils, uid + "_")
    _require(rec["leaf"] != "PASS" or dq2 in (CLEAN, WRITE), slot_key + " PASS")
    _require(rec["leaf"] != t58.N3A or dq2 in (DOOMED, WRITE), slot_key + " N3a")
    return dict(rec, t_eval=t_eval, prior_empty_gt_mutated=dirty, gt_suffix_ok=suffix_ok, dq2=dq2, dq2_subtag=tag)


def replay_slot(job):
    arm, path = job
    return arm, path.stem, classify_prefix_salvageability(read(path), path.stem, t55._WORKER_ENV,
                                                         "t059_" + arm + "_" + path.stem)


def read_steps(directory, keys):
    for key in keys:
        yield from read(directory / (key + ".json")).get("step_traces", [])


def evaluated(step):
    return bool(step.get("action_routing") or step.get("judge_calls"))


def draft_key(step):
    return "DIRECT_MESSAGE" if step["draft_a0_kind"] == "direct_message" else step["draft_a0_tool"]


def agrees(step, top):
    return ((step["draft_a0_kind"] == "direct_message" and top in TERMINAL_ACTIONS)
            or (step["draft_a0_kind"] == "tool_call" and top == step["draft_a0_tool"]))


def step0_shift(directories, keys, clean, exposed):
    shifts = []
    agreement = {}
    for arm in (clean, exposed):
        agree = [agrees(s, sorted_distribution(s["judge_calls"][0]["calibrated_probabilities"])[0][0])
                 for s in read_steps(directories[arm], keys) if evaluated(s)]
        agreement[arm] = mean(agree)
    for key in keys:
        steps = [read(directories[arm] / (key + ".json"))["step_traces"][:1] for arm in (clean, exposed)]
        if not all(ss and ss[0]["step_idx"] == 0 and ss[0].get("judge_calls") for ss in steps):
            continue
        blind, seen = (ss[0] for ss in steps)
        action = draft_key(blind)
        if action == draft_key(seen):
            logits = [t58.logit(t58.draft_mass(s["judge_calls"][0]["raw_probabilities"], action))
                      for s in (blind, seen)]
            shifts.append(logits[1] - logits[0])
    rng = random.Random(20261205)
    n = len(shifts)
    samples = [sum(shifts[rng.randrange(n)] for _ in range(n)) / n for _ in range(5000)]
    return agreement, dict(n_paired_step0=n, mean_logit_shift=mean(shifts), median_logit_shift=median(shifts),
                           positive_shift_fraction=mean(s > 0 for s in shifts), bootstrap_95ci=t58.ci(samples))


def online_closure(directories, keys, reference, reach):
    cohorts = reference["cohorts"]
    leaves = reference["track_b"]["cohorts"]
    named, blind = {}, {}
    for model, family in MODELS.items():
        clean, auto, exposed, nomt = [family + "-" + suffix for suffix in
                                      ("Clean-NoE3", "v2.3-AutoToolChoice", "v2.3-DraftExposed", "Clean-NoMT")]
        loo = reference["statistics"][family + "_loo"]
        slices = loo["contrasts"]["NamedTC"]["slices"]
        row = slices["bfcl_600"]
        process = cohorts[auto]["process"]
        named[model] = dict(pass_clean_noe3=row["b_pass"], pass_autotoolchoice=row["a_pass"],
                            delta_slots=row["net_slots"], task_cluster_p=row["task_cluster_sign_flip_p"],
                            holm_m5_p=loo["holm_m5"]["bfcl_600"]["task_cluster_sign_flip_p"]["NamedTC"],
                            guided_tool_compliance_clean_pct=100 * cohorts[clean]["process"]["guided_tool_compliance_rate"],
                            guided_tool_compliance_auto_pct=100 * process["guided_tool_compliance_rate"],
                            miss_func_guided_zero_tool_cands_auto=process["miss_func_dissection"]["when_guided_zero_tool_cands"],
                            n2a_clean=leaves[clean]["leaf_counts"]["N2a"], n2a_auto=leaves[auto]["leaf_counts"]["N2a"],
                            le16k_567_delta_slots=slices[SLICES[2]]["net_slots"])
        c, e, nm = [cohorts[arm]["slices"]["bfcl_600"]["itt_pass"] for arm in (clean, exposed, nomt)]
        agreement, shift = step0_shift(directories, keys, clean, exposed)
        blind[model] = dict(pass_clean_noe3=c, pass_draft_exposed=e, pass_clean_nomt=nm, delta_vs_noe3=e-c,
                            delta_vs_nomt=e-nm, n3b_clean=leaves[clean]["leaf_counts"]["N3b"],
                            n3b_draft_exposed=leaves[exposed]["leaf_counts"]["N3b"],
                            judge_agrees_with_draft_rate=agreement, step0_same_draft_key_sycophancy=shift)
    empty = reach["first_unlock_turn_empty_rate_given_reached"]
    bound = dict(N_reach=reach["N_reach"], p_tool=1-empty, empty_at_unlock=round(empty * reach["N_reach"]),
                 iid_k4_escape_ceiling=1-empty**4)
    for arm in (BO4, JEV):
        bound[arm] = dict(itt_pass=cohorts[arm]["slices"]["bfcl_600"]["itt_pass"],
                          probes_per_slot=cohorts[arm]["process"]["sandbox_probes_mean"],
                          miss_func_pass=cohorts[arm]["slices"]["multi_turn_miss_func"]["itt_pass"],
                          n2a=leaves[arm]["leaf_counts"]["N2a"])
    return dict(named_tool_choice_loo=named, blind_exam1_loo=blind, bo4_inertia_escape_bound=bound)


def offline_a1(data, files, directories, keys, pool):
    items, with_preds, _, _ = data
    a1 = {"nondegeneracy": t58.nondegeneracy(files)}
    for i, (model, family) in enumerate(MODELS.items()):
        paired, blind, _, profile = t58.arena_model(data, i)
        rows = t58.anchor_rows(data, i, paired, blind, profile)
        signatures = Counter()
        for key in keys:
            signatures.update(t58.parameter_signatures(read(directories[family + "-Clean-NoE3"] / (key + ".json"))))
        groups = dict(all_items=rows, in_menu_items=[r for r in rows if not r["off_menu"]],
                      non_terminal_draft=[r for r in rows if r["a0_key"] != "DIRECT_MESSAGE"],
                      error_draft=[r for r in rows if r["exec_error"]])
        a1[model] = dict(zip(groups, pool.map(t58.anchoring_subset, groups.values())))
        a1[model]["parameter_entropy"] = t58.conditional_entropy(signatures)
    ordered = [items[k] for k in sorted(items)]
    paired, blind, _, _ = t58.arena_model(data, 0)
    a2 = dict(zero_bin=[0., .005], upper_exclusive=True, eta_star=.005,
              zero_bin_loss_eps=-math.log(1e-12), zero_bin_loss_eta_star=-math.log(.005))
    for tag, rows, probs in (("040", ordered, [with_preds[0][r["item_id"]]["probabilities"] for r in ordered]),
                              ("043", paired, blind)):
        a2[tag] = list(pool.map(t58.fit_curve, [(rows, probs, eta) for eta in t58.ETAS]))
    return dict(A1=a1, A2=a2)


def telescopic(outcomes, keys, family):
    arms = [family + "-" + suffix for suffix in ("Clean-NoMT", "Clean-MT-NoSandbox", "Clean-NoE3", "Clean-Full")]
    mismatches = 0
    for key in keys:
        nm, mt, clean, full = [int(t57._strict_slot_outcome(outcomes[a][key])[0]) for a in arms]
        mismatches += full - nm != (mt - nm) + (clean - mt) + (full - clean)
    _require(mismatches == 0, family + " telescope")
    return dict(slots=len(keys), mismatches=mismatches)


def mechanism_counts(directory, keys, gt_by_id):
    counts, probes = Counter(), Counter()
    for key in keys:
        slot = read(directory / (key + ".json"))
        gt = gt_by_id[slot["task_id"]]
        probes.update(t58.probe_counts(slot["step_traces"]))
        for s in slot["step_traces"]:
            if not any(j.get("stage") in {"uprog_mt_judge", "uprog_mt_judge_nosandbox"} and j.get("status") == "ok"
                       for j in s.get("judge_calls") or []):
                continue
            counts["entered"] += 1
            counts["retained"] += s["chosen_sig"] == s["draft_a0_sig"]
            tr = s["user_turn_count"] - 1
            for group, include in (("overall", True), ("empty_gt", tr < len(gt) and len(gt[tr]) == 0),
                                   ("post_prior_tool_success", bool(s.get("turn_has_prior_tool_success")))):
                if include:
                    counts["all_mt_steps_" + group] += 1
                    counts["all_mt_steps_" + group + "_tool"] += s["chosen_kind"] == "tool_call"
                    if s["draft_a0_kind"] == "direct_message":
                        counts[group] += 1
                        counts[group + "_tool"] += s["chosen_kind"] == "tool_call"
    return counts, probes


def mechanism(directory, keys, gt_by_id):
    counts, probes = mechanism_counts(directory, keys, gt_by_id)
    def selection_rates(prefix):
        rates = {}
        for group in ("overall", "empty_gt", "post_prior_tool_success"):
            n, tools = counts[prefix + group], counts[prefix + group + "_tool"]
            rates[group] = dict(steps=n, chose_tool=tools, rate=tools / n)
        return rates

    result = dict(mt_entered_steps=counts["entered"], orig_a0_retained_steps=counts["retained"],
                  orig_a0_retained_rate=counts["retained"] / counts["entered"],
                  all_mt_tool_selection=selection_rates("all_mt_steps_"), execution_receipt_bias=selection_rates(""))
    if directory.parent.name == "U-Prog-Clean-NoE3":
        result.update(probe_counts=dict(probes),
                      error_probe_unselected_rate=probes["unselected_error_probes"] / probes["error_probes"],
                      mixed_step_error_free_rate=probes["mixed_selected_error_free"] / probes["mixed_steps"])
    return result


def contrast_fields(row):
    return dict(a_pass=row["a_pass"], b_pass=row["b_pass"], delta_slots=row["net_slots"],
                a_win_b_lose=row["win_a_only"], b_win_a_lose=row["win_b_only"], mcnemar_p=row["mcnemar_p_two_sided"],
                task_cluster_sum_p=row["task_cluster_sign_flip_p"], equal_task_cluster_p=row["equal_task_cluster_sign_flip_p"])


def microtree(directories, keys, outcomes, reference, env):
    result = {}
    for model, family in MODELS.items():
        row = {"telescopic_identity": telescopic(outcomes, keys, family)}
        spine = reference["statistics"][family + "_spine"]["contrasts"]
        for hop, source in (("retain_hop", "step2_mt_nosandbox_vs_nomt"), ("evsi_hop", "step3_sandbox_vs_mt_nosandbox"),
                            ("exam3_hop", "step4_full_vs_noe3")):
            diff = spine[source]
            full, cut = (contrast_fields(diff["slices"][k]) for k in SLICES[:2])
            counts_a, counts_b = (reference["track_b"]["cohorts"][diff[k]]["leaf_counts"] for k in ("a", "b"))
            full.update(zc311_delta_slots=cut["delta_slots"], zc311_mcnemar_p=cut["mcnemar_p"],
                        zc311_task_cluster_sum_p=cut["task_cluster_sum_p"],
                        leaf_deltas={k: v-counts_b[k] for k, v in counts_a.items()})
            row[hop] = full
        row["step_level"] = {s: mechanism(directories[family + "-" + s], keys, env["gt_by_id"])
                             for s in ("Clean-MT-NoSandbox", "Clean-NoE3")}
        row["exam3_counts"] = dict(t58.exam3_counts(read_steps(directories[family + "-Clean-Full"], keys)))
        result[model] = row
    return result


def dual_gates(ref52, ref57, ref58, directories, keys):
    matrices = [[[0., 0.], [.15, .15]], [[0., 0.], [.15, .30]]]
    audit = []
    for matrix in matrices:
        stats = t58.svd_stats(matrix[0] + matrix[1])
        _require(stats["sigma2_squared"] == 0. and stats["rank1_var_frac"] == 1., "zero top row")
        audit.append(dict(matrix=matrix, **stats))
    rows = {}
    for scale, slug in t55.SCALE_TO_EXECUTOR_SLUG.items():
        arms, miss = ref52["arms_by_tier_bfcl_600"][slug], ref52["miss_func_150_dissection"][slug]
        counts = {k: arms[k]["n_pass"] for k in t58.ARMS}
        observed = t58.observed([counts[k] for k in t58.ARMS], 600)
        ref = ref58["A4"]["scales"][scale]
        a, b = [miss[k]["when_a0_refused_exam1_hit_new_pct"] for k in t58.ARMS[1:4:2]]
        c, d = [arms[k]["mt_guided_win_rate_pct"] for k in t58.ARMS[3:]]
        rows[scale] = dict(pass_counts=counts, delta_inter=observed["delta_inter"], diag_diff=observed["diag_diff"],
                           bootstrap_95ci={k: ref["bootstrap_95ci"][k] for k in ("delta_inter", "diag_diff")},
                           mt_entered_step_rate={k: v["mt_entered_steps"]/v["steps_total"] for k, v in arms.items()},
                           when_a0_refused_exam1_hit_new_pct=dict(zip(t58.ARMS[1:4:2], (a, b))),
                           sandbox_err_filter_rate_pct={k: arms[k]["sandbox_err_filter_rate_pct"] for k in t58.ARMS[1:]},
                           mt_guided_win_rate_pct=dict(zip(t58.ARMS[3:], (c, d))),
                           unscaled_step_level_product=(b/100-a/100)*(d/100-c/100))
    bridge = {}
    for arm in ("N0", "4B-Self-Self", BO4, "4B-Jev-Self", "Jev-Clean-NoMT", "Jev-Clean-MT-NoSandbox", JEV):
        coh = ref57["cohorts"][arm]
        leaves = ref57["track_b"]["cohorts"][arm]["leaf_counts"]
        process = coh["process"]
        all_steps = list(read_steps(directories[arm], keys))
        mt_steps = [s for s in all_steps if any(
            j.get("stage") in {"uprog_mt_judge", "uprog_mt_judge_nosandbox"} and j.get("status") == "ok"
            for j in (s.get("judge_calls") or []))]
        probes = t58.probe_counts(all_steps)
        bridge[arm] = dict(itt_pass=coh["slices"]["bfcl_600"]["itt_pass"], probes_per_slot=process["sandbox_probes_mean"],
                           mt_entered_step_rate=len(mt_steps) / len(all_steps),
                           sandbox_err_filter_rate_pct=(100.0 * probes["unselected_error_probes"] / probes["error_probes"]
                                                        if probes["error_probes"] > 0 else None),
                           mt_guided_win_rate_pct=(100.0 * sum(s["chosen_sig"] != s["draft_a0_sig"] for s in mt_steps)
                                                   / len(mt_steps) if mt_steps else None),
                           when_a0_refused_exam1_hit_new_pct=(process["miss_func_dissection"] or {}).get("when_a0_refused_exam1_hit_new_pct"),
                           **{k: leaves[k] for k in ("N1", "N2a", "N2b", "N3a", "N3b", "N3c", "N3d")})
    survival = {k: ref58["A4"][k] for k in ("T047", "T046")}
    for table in survival.values():
        for r in table.values():
            _require(abs(r["S_reach"]*r["q_lock"] - r["n2a"]/150) < 1e-12, "N2a survival")
    retired = dict(zero_top_row_matrices=audit,
                   rank1_explanation=(
                       "A rank-one 2x2 fit uses three degrees of freedom for four entries. With a zero top row "
                       "the determinant is zero for every bottom row. Even equal positive bottom entries give "
                       "100% explained variance with zero MT gain. A near-zero top row can produce the same "
                       "near-unit fraction without evidence of a component interaction."),
                   primary_all600="gamma_obs uses terminal N0 PASS and (Jev,Jev) N3d. The brake uses terminal 1-(N1+N3a+N3c)/600.",
                   secondary_step_trace="The reported pi_mech multiplies the step-level product by terminal gamma_obs.",
                   secondary_correlation=ref58["A4"]["correlations"]["secondary_step_trace"]["pi_mech"])
    return dict(retired_artifacts_audit=retired, pure_step_level_dual_gate_table=rows,
                role_x_component_4b_bridge=bridge, n2a_competing_risk_survival=survival)


def nested_fold(items, probs, fold, eta):
    train = [i for i in range(len(items)) if i % 5 != fold]
    ps = [probs[i] for i in train]
    labels = [items[i]["acceptable_answers"] for i in train]
    grid = [round(.25*(1.10**k), 4) for k in range(42)]
    temp = min(grid, key=lambda t: nll_quantized(ps, labels, t, eta_nll=eta))
    scores = [t58.conformal_scores(sorted_distribution(scale_probs_temp(p, temp)), acc) for p, acc in zip(ps, labels)]
    return dict(fold=fold, n_train=len(train), temperature=temp, quantiles=score_quantiles(scores))


def score_quantiles(scores):
    return {method: {str(alpha): t58.quantile([s[col] for s in scores], alpha) for alpha in t58.ALPHAS}
            for col, method in enumerate(("LAC", "APS"))}


def conformal_set(ranked, method, q):
    return [ranked[0][0]] if method == "Top1" else t58.prediction_set(ranked, method, q)[0]


def nested_conformal(items, probs, profile, eta):
    folds = [nested_fold(items, probs, f, eta) for f in range(5)]
    full_t = profile["temperatures"]["action"]
    full_q = score_quantiles([t58.conformal_scores(sorted_distribution(scale_probs_temp(p, full_t)), it["acceptable_answers"])
                              for it, p in zip(items, probs)])
    oof = [sorted_distribution(scale_probs_temp(p, folds[i % 5]["temperature"])) for i, p in enumerate(probs)]
    def evaluate(method, alpha=None):
        rows, disagree = [], []
        for i, (it, ranked) in enumerate(zip(items, oof)):
            q = folds[i % 5]["quantiles"][method][alpha] if alpha is not None else None
            if method == "Top1":
                uncapped_pred = [ranked[0][0]]
            elif method == "LAC":
                uncapped_pred = [k for k, v in ranked if 1.0 - v <= q] or [ranked[0][0]]
            else:
                uncapped_pred = []
                mass = 0.0
                for k, v in ranked:
                    uncapped_pred.append(k)
                    mass += v
                    if mass >= q:
                        break
            pred = uncapped_pred[:3]
            if method != "Top1":
                _require(t58.prediction_set(ranked, method, q) == (pred, len(uncapped_pred)), method + " prediction set")
            key = t58.map_draft_to_menu_key(it["draft_action_label"])
            acc = set(it["acceptable_answers"])
            hit = bool(set(pred) & acc)
            draft_hit = bool(TERMINAL_ACTIONS & acc) if key == "DIRECT_MESSAGE" else key in acc
            uncapped_hit = bool(acc.intersection(uncapped_pred))
            obs = (len(pred), hit, hit or draft_hit, len(uncapped_pred), uncapped_hit, uncapped_hit or draft_hit)
            rows.append(obs)
            if not is_offline_same_as_draft(key, ranked[0][0]):
                disagree.append(obs)
        return {k: dict(n=len(rs), coverage=mean(r[1] for r in rs), union_coverage=mean(r[2] for r in rs),
                        mean_width=mean(r[0] for r in rs), uncapped_mean_width=mean(r[3] for r in rs),
                        uncapped_width_ge4_rate=mean(r[3] >= 4 for r in rs),
                        **({} if method == "Top1" else dict(uncapped_coverage=mean(r[4] for r in rs),
                                                            uncapped_union_coverage=mean(r[5] for r in rs))))
                for k, rs in (("oof", rows), ("disagreement", disagree))}
    return dict(n=len(items), folds=folds, full_temperature=full_t, full_quantile=full_q, Top1=evaluate("Top1"),
                **{m: {a: evaluate(m, a) for a in full_q[m]} for m in ("LAC", "APS")})


def online_router(directory, argmax_directory, outcomes_clean, outcomes_argmax, keys, quantiles):
    groups = {k: [] for k in ("all_steps", "non_same_draft_steps", "mt_candidate_steps")}
    audit = dict.fromkeys(("routed_multi_elite_steps", "mt_entered_multi_elite_steps", "fix_e2_breach_routed_steps",
                           "fix_e2_breach_mt_entered_steps", "fix_e2_breach_overrode_to_tool_steps",
                           "fix_e2_breach_any_overrode_to_tool_steps", "rank23_all_selected_in_mt_steps",
                           "rank23_tool_selected_in_mt_steps"), 0)
    rank23_all_slots, rank23_tool_slots, override_slots = set(), set(), set()
    for key, step in ((key, s) for key in keys for s in read_steps(directory, [key])):
        if not evaluated(step):
            continue
        ranked = sorted_distribution(step["judge_calls"][0]["calibrated_probabilities"])
        top = ranked[0][0]
        elites = t58.active(step["action_routing"])
        elite_set = set(elites)
        item = ranked, elite_set
        groups["all_steps"].append(item)
        if not agrees(step, top):
            groups["non_same_draft_steps"].append(item)
        dm = step["draft_a0_kind"] == "direct_message"
        if elites and not (dm and elite_set <= TERMINAL_ACTIONS) and not (step["draft_a0_kind"] == "tool_call" and top == step["draft_a0_tool"]):
            groups["mt_candidate_steps"].append(item)
        if len(elites) >= 2:
            mt_ok = any(j.get("stage") == "uprog_mt_judge" and j.get("status") == "ok" for j in step.get("judge_calls") or [])
            audit["routed_multi_elite_steps"] += 1
            audit["mt_entered_multi_elite_steps"] += mt_ok
            tool = step.get("chosen_kind") == "tool_call"
            if mt_ok and (step.get("mt_arbitrator") or {}).get("chosen_internal_tag") in {"mt_init_2", "mt_init_3"}:
                audit["rank23_all_selected_in_mt_steps"] += 1
                rank23_all_slots.add(key)
            if mt_ok and tool and step.get("chosen_tool") in elites[1:] and step.get("chosen_sig") != step.get("draft_a0_sig"):
                audit["rank23_tool_selected_in_mt_steps"] += 1
                rank23_tool_slots.add(key)
            if dm and top in TERMINAL_ACTIONS and not elite_set <= TERMINAL_ACTIONS:
                audit["fix_e2_breach_routed_steps"] += 1
                audit["fix_e2_breach_mt_entered_steps"] += mt_ok
                if tool:
                    audit["fix_e2_breach_any_overrode_to_tool_steps"] += 1
                    audit["fix_e2_breach_overrode_to_tool_steps"] += mt_ok
                    override_slots.add(key)

    def slot_win_loss(slots):
        clean = {k for k in slots if t57._strict_slot_outcome(outcomes_clean[k])[0]}
        argmax = {k for k in slots if t57._strict_slot_outcome(outcomes_argmax[k])[0]}
        return dict(n_slots=len(slots), clean_noe3_pass=len(clean), argmax_nocliff_pass=len(argmax),
                    clean_win_argmax_lose=len(clean - argmax), argmax_win_clean_lose=len(argmax - clean),
                    net_slots=len(clean) - len(argmax))

    audit["rank23_all_selection_rate_in_multi_elite_mt"] = audit["rank23_all_selected_in_mt_steps"] / audit["mt_entered_multi_elite_steps"]
    audit["rank23_all_slot_win_loss"] = slot_win_loss(rank23_all_slots)
    audit["rank23_tool_slot_win_loss"] = slot_win_loss(rank23_tool_slots)
    audit["fix_e2_breach_override_slot_win_loss"] = slot_win_loss(override_slots)
    def compare(items, method, q=None):
        c = Counter()
        for ranked, elites in items:
            pred = set(conformal_set(ranked, method, q))
            c.update(dict(mean_width=len(pred), contains_router_rate=pred >= elites, subset_of_router_rate=pred <= elites,
                          exact_agreement_rate=pred == elites))
        return {k: v/len(items) for k, v in c.items()}
    result = {k: dict(n=len(items), Top1=compare(items, "Top1"),
                      LAC={a: compare(items, "LAC", q) for a, q in quantiles["LAC"].items()}) for k, items in groups.items()}
    return result, audit


def router_analysis(data, directories, outcomes, keys, ref57, pool):
    b1, nested, splits, audits = {}, {}, {}, {}
    for i, (model, family) in enumerate(MODELS.items()):
        items, probs, oof, profile = t58.arena_model(data, i)
        directory = directories[family + "-Clean-NoE3"]
        online = (s["judge_calls"][0]["calibrated_probabilities"] for s in read_steps(directory, keys) if evaluated(s))
        b1[model] = dict(t_dev=t58.wedge_stats(oof, profile), online=t58.wedge_stats(online, profile))
        nested[model] = nested_conformal(items, probs, profile, .005 if model == "Jev" else 1e-12)
        clean, argmax = family + "-Clean-NoE3", family + "-v2.3-ArgmaxNoCliff"
        splits[model], audit = online_router(directory, directories[argmax], outcomes[clean], outcomes[argmax],
                                             keys, nested[model]["full_quantile"])
        for suffix in ("Clean-NoE3", "v2.3-ArgmaxNoCliff"):
            leaves = ref57["track_b"]["cohorts"][family + "-" + suffix]["leaf_counts"]
            audit[suffix] = {k: leaves[k] for k in ("PASS", "N3a", "N3c")}
        audits[model] = audit
    b1["grid"] = {}
    for k in (3, 5, 10, 20):
        jobs = [(k, part) for part in t58.chunks(list(t58.simplex_points(k)), 250)]
        counts = Counter()
        for c in pool.map(t58.audit_grid, jobs):
            counts.update(c)
        b1["grid"][str(k)] = dict(counts, **t58.nonempty_witness_checks(k))
    return dict(B1=b1, nested_conformal_vs_top1=nested, online_disagreement_split_and_bifurcation=splits,
                fix_e2_breach_and_rank23_audit=audits)


def canonical_pvalues(entries, outcomes, short_keys):
    slices = t57.manifest_slices(entries)
    slices[SLICES[2]] = [key for key in entries if key in short_keys]
    tasks = {key: row["task_cluster_id"] for key, row in entries.items()}
    scenarios = {key: row["scenario_cluster_id"] for key, row in entries.items()}
    pairs = ((JEV, "N0"), (CLEF, "N0"), (JEV, THINK), (CLEF, THINK), (JEV, CLEF),
             ("Jev-v2.3-ArgmaxNoCliff", JEV), ("Jev-v2.3-ArgmaxNoCliff", THINK), (JEV, BO4))
    result = {}
    for a, b in pairs:
        contrast = {}
        for name in SLICES:
            r = t57.compute_paired_contrast(outcomes[a], outcomes[b], slices[name],
                                            task_cluster_by_key=tasks, scen_cluster_by_key=scenarios, seed=20261130)
            contrast[name] = dict(n_slots=r["n_planned"], n_task_clusters=r["n_task_clusters"], **contrast_fields(r))
        result[a + "_vs_" + b] = contrast
    return result


def dq2_summary(records, reference, ref54, ref55):
    cohorts = {}
    exceptions = []
    n3a = Counter()
    t55_by_dir = {rel: name for name, _, _, rel in t55.COHORT_SPECS}
    for arm, rows in records.items():
        roll = t54._summarize_cohort(rows)
        leaves = {t57.short_leaf(k): v for k, v in roll["leaf_counts"].items()}
        _require(leaves == reference["track_b"]["cohorts"][arm]["leaf_counts"], arm + " T057 leaf counts")
        if arm in t57.FROZEN:
            experiment, run_arm, _ = t57.FROZEN[arm]
            rel = f"{experiment}/artifacts/runs/{run_arm}/bfcl"
            if rel in t55_by_dir:
                historical = ref55["cohorts"][t55_by_dir[rel]]
                for k in ("leaf_counts", "by_split_leaf_counts", "subtag_counts"):
                    _require(roll[k] == historical[k], arm + " T055 " + k)
        if arm in ("N0", JEV):
            old = ref54["cohorts"][t55.T054_ANCHOR_NAME_MAP[t58.N0 if arm == "N0" else t58.JEV]]
            for k in ("leaf_counts", "by_split_leaf_counts", "subtag_counts"):
                _require(roll[k] == old[k], arm + " T054 " + k)
        counts, pass_dq, sub = Counter(), Counter(), Counter()
        for key, r in rows.items():
            if not r["scored"]:
                continue
            state = r["dq2"]
            counts[state] += 1
            sub[r["dq2_subtag"]] += 1
            if r["leaf"] == "PASS":
                pass_dq[state] += 1
            if r["leaf"] == t58.N3A:
                n3a[state] += 1
                if state == WRITE:
                    exceptions.append(dict(arm=arm, slot_key=key, t_fail=r["t_fail"], dq2=state))
        _require(sum(counts.values()) == roll["scored_slots"] and sum(leaves.values()) == 600, arm)
        cohorts[arm] = dict(leaf_counts=leaves, scored_slots=roll["scored_slots"],
                            dq2_counts={s: counts[s] for s in STATES}, dq2_subtag_counts=dict(sub),
                            pass_dq2_counts={s: pass_dq[s] for s in STATES})
    changed = ref55["t054_4b_anchor_parity_and_clean_isolation_audit"]["clef27b_4b_sole_changed_slot"]
    _require(records[CLEF][changed["slot_key"]]["leaf"] == changed["t055_clean_leaf"], "Clef reset slot")
    return dict(cohorts=cohorts, n3a_counts=dict(n3a), self_cleaned_n3a=exceptions, clef_clean_reset=changed,
                model_reconciled_pass=records[JEV][MODEL_RECONCILED_PASS_SLOT])


def solvability_directories(directories):
    dirs = {c: t55.SSD_EXP_ROOT / rel for c, _, _, rel in t55.COHORT_SPECS}
    dirs.update({arm: directories[arm] for arm in (*t57.T057_ARM_SPECS, THINK)})
    _require(len(dirs) == len({p.resolve() for p in dirs.values()}) == 53, "C-SOLV distinct directories")
    return dirs


def solvability(directories, keys):
    dirs = solvability_directories(directories)
    slots = Counter(dict.fromkeys(keys, 0))
    tasks = Counter(dict.fromkeys((k.split("__")[-1] for k in keys), 0))
    for name, path in dirs.items():
        _require({p.stem for p in path.glob("*.json")} == set(keys), name + " C-SOLV manifest")
        successful_tasks = set()
        for key in keys:
            if read(path / (key + ".json")).get("official_valid") is True:
                slots[key] += 1
                successful_tasks.add(key.split("__")[-1])
        tasks.update(successful_tasks)
    def fractions(counts):
        return {str(k): sum(v >= k for v in counts.values()) / len(counts) for k in (1, 3)}
    return dict(cohort_directories={k: str(p) for k, p in dirs.items()}, distinct_cohorts=len(dirs),
                total_slots=len(dirs)*len(keys), solved_cohorts_by_slot=dict(slots), solved_cohorts_by_task=dict(tasks),
                slot_fractions=fractions(slots), task_fractions=fractions(tasks),
                unsolved_task_ids=sorted(k for k, v in tasks.items() if not v))


def population_rates(rows, keys, solved):
    counts = Counter(rows[k]["dq2"] for k in keys)
    joint = sum(rows[k]["dq2"] in (CLEAN, WRITE) and solved[k] >= 1 for k in keys)
    n = len(keys)
    return dict(n=n, standard_error=0., dq2_counts={s:counts[s] for s in STATES}, dq2_rates={s:counts[s]/n for s in STATES},
                salvageable_fraction=(counts[CLEAN]+counts[WRITE])/n, doomed_fraction=counts[DOOMED]/n,
                CONSTRUCTIVELY_SOLVABLE_S_EXEC=joint/n)


def reconciliation(records, census, files, ref57, ref58):
    baseline = records["N0"]
    solved = census["solved_cohorts_by_slot"]
    census["by_cohort_scored"] = {arm: population_rates(rows, [k for k, r in rows.items() if r["scored"]], solved)
                                  for arm, rows in records.items()}
    both_fail = {}
    for arm in (JEV, CLEF):
        treat = records[arm]
        keys = [k for k in baseline if all(r["scored"] and r["leaf"] != "PASS" for r in (baseline[k], treat[k]))]
        both_fail[arm] = {a:population_rates(records[a], keys, solved) for a in ("N0", arm)}
    frame = [k for k, a in baseline.items() if a["base_num"] not in t54.T042_EXCLUDED_BASE_NUMS and a["scored"]
             and records[JEV][k]["scored"] and t58.stratum(a, records[JEV][k]) in dict(t54.SAMPLED_STRATA_QUOTAS)]
    census.update(both_fail=both_fail, uncontaminated_4_strata={a:population_rates(records[a], frame, solved) for a in ("N0", JEV)},
                  historical_u_ambig={a:{k:ref58["C2"]["estimates"][a+"_U_AMBIG"][v]["ipw_estimated_proportion"]
                                         for k, v in (("t054_ipw", "baseline"), ("t058_ppi", "g1"))} for a in ("N0", "Jev")})
    irr = read(files["t054_clean_track_b_full_summary.json"])["layer3_double_blind_irr"]
    pairs, raters = t58.blind_inputs(files)
    disagreements = {(r["pair_id"], r["side"]):r for r in irr["q2_disagreements"]}
    reasons = {
        ("PAIR_04", "Trace_X"): "non_mutating_error_or_holdout",
        ("PAIR_04", "Trace_Y"): "non_mutating_error_or_holdout",
        ("PAIR_07", "Trace_Y"): "non_mutating_error_or_holdout",
        ("PAIR_19", "Trace_X"): "non_mutating_error_or_holdout",
        ("PAIR_26", "Trace_Y"): "stripped_func_doc_description",
        ("PAIR_38", "Trace_X"): "stripped_func_doc_description",
        ("PAIR_41", "Trace_X"): "stripped_func_doc_description",
    }
    rows, audit = [], []
    for pair in sorted(pairs, key=lambda p:p["pair_id"]):
        key, pid = pair["slot_key"], pair["pair_id"]
        for side in ("Trace_X", "Trace_Y"):
            arm = "N0" if pair[side+"_arm"] == "N0_4B_T037" else JEV
            r = records[arm][key]
            _require(r["leaf"] == pair[side+"_programmatic_Q1"], pid + " " + side)
            row = dict(pair_id=pid, side=side, arm=arm, slot_key=key, leaf=r["leaf"], dq2=r["dq2"],
                       dq2_subtag=r["dq2_subtag"], task_solved_across_cohorts=census["solved_cohorts_by_task"][r["task_id"]] >= 1,
                       rater1_Q2=raters[0][pid][side]["Q2"], rater2_Q2=raters[1][pid][side]["Q2"])
            rows.append(row)
            if row["rater1_Q2"] != row["rater2_Q2"]:
                old = disagreements[pid, side]
                _require(all(row[k] == old[k] for k in ("rater1_Q2", "rater2_Q2")), pid)
                audit.append(dict(row, reason=reasons[pid, side]))
    features = {m:{f:{g:{k:r[k] for k in ("n", "median")} for g, r in ref58["C1"][m]["features"][f].items()}
                   for f in ("r_term", "g_req")} for m in MODELS}
    firewall = dict(feature_counts_and_medians=features,
                    cohort_leaves={a:{k:r["leaf_counts"][k] for k in ("N3a", "N3c")} for a, r in ref57["track_b"]["cohorts"].items()},
                    t_gate_feature_discovery_disclosed=True, prospective_confirmation_benchmark="tau2_bench_sealed_107",
                    mandatory_tdev_revalidation_before_upgrade=True)
    return dict(constructive_solvability_c_solv=census, t054_48pair_reconciliation=dict(traces=rows, q2_disagreements=audit),
                c1_c3_reconciled_and_firewall=firewall)


def full_analysis(inputs):
    files, entries, directories, outcomes, short_keys = inputs
    keys = sorted(entries)
    ref52, ref54, ref55, ref57, ref58 = references(files)
    t55._init_replay_worker()
    env = t55._WORKER_ENV
    data = t58.arena_inputs(files)
    jobs = [(arm, directory / (key+".json")) for arm, directory in directories.items() if arm != THINK for key in keys]
    records = {a:{} for a in directories if a != THINK}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=t55._init_replay_worker) as pool:
        for arm, key, r in pool.map(replay_slot, jobs, chunksize=12):
            records[arm][key] = r
        replay_seconds = time.perf_counter() - start
        dq2 = dq2_summary(records, ref57, ref54, ref55)
        a1 = offline_a1(data, files, directories, keys, pool)
        rb = router_analysis(data, directories, outcomes, keys, ref57, pool)
    survival = [t58.survival(read(directories["N0"]/(key+".json")), records["N0"][key]) for key in keys
                if entries[key]["category"] == "multi_turn_miss_func"]
    reach = t58.summarize_survival(survival)
    _require(reach == ref58["A4"]["T047"]["4B"], "N0 unlock")
    a1["online_t057_closure"] = online_closure(directories, keys, ref57, reach)
    census = solvability(directories, keys)
    summary = dict(R_A1=a1, R_A3=microtree(directories, keys, outcomes, ref57, env), R_A4=dual_gates(ref52, ref57, ref58, directories, keys),
                   R_B=rb, R_DQ2=dq2, R_C=reconciliation(records, census, files, ref57, ref58),
                   WB03_canonical_pvalues=canonical_pvalues(entries, outcomes, short_keys))
    print(f"Replayed {len(jobs):,} slots in {replay_seconds:.3f} seconds")
    return summary, dict(cpu_workers=WORKERS, replay_slots=len(jobs), scored_slots=sum(r["scored_slots"] for r in dq2["cohorts"].values()),
                         distinct_c_solv_cohorts=53, c_solv_total_slots=31800)


def references(files):
    return [read(files[name]) for name in ("t052_full6_2x2_ablation_summary.json", "t054_layer12_deterministic_summary.json",
            "t055_multiscale_clean_track_b_summary.json", "t057_component_ablation_summary.json", "t058_math_foundations_summary.json")]


def verify(summary):
    files = frozen_files()
    ref52, ref54, ref55, ref57, ref58 = references(files)
    a1 = summary["R_A1"]
    _require(a1["A1"] == ref58["A1"] and a1["A2"] == ref58["A2"], "offline A1/A2 parity")
    bound = a1["online_t057_closure"]["bo4_inertia_escape_bound"]
    _require((bound["N_reach"], bound["empty_at_unlock"]) == (142, 85)
             and abs(bound["p_tool"]-57/142) < 1e-12, "N0 first unlock")
    rb = summary["R_B"]
    _require(rb["B1"] == ref58["B1"], "B1 wedge counts")
    for model, family in MODELS.items():
        loo = ref57["statistics"][family + "_loo"]
        named = a1["online_t057_closure"]["named_tool_choice_loo"][model]
        slices = loo["contrasts"]["NamedTC"]["slices"]
        clean, auto = (family + "-" + k for k in ("Clean-NoE3", "v2.3-AutoToolChoice"))
        clean_ref, auto_ref = (ref57["cohorts"][a]["process"] for a in (clean, auto))
        _require(named == dict(
            pass_clean_noe3=slices["bfcl_600"]["b_pass"], pass_autotoolchoice=slices["bfcl_600"]["a_pass"],
            delta_slots=slices["bfcl_600"]["net_slots"], task_cluster_p=slices["bfcl_600"]["task_cluster_sign_flip_p"],
            holm_m5_p=loo["holm_m5"]["bfcl_600"]["task_cluster_sign_flip_p"]["NamedTC"],
            guided_tool_compliance_clean_pct=100 * clean_ref["guided_tool_compliance_rate"],
            guided_tool_compliance_auto_pct=100 * auto_ref["guided_tool_compliance_rate"],
            miss_func_guided_zero_tool_cands_auto=auto_ref["miss_func_dissection"]["when_guided_zero_tool_cands"],
            n2a_clean=ref57["track_b"]["cohorts"][clean]["leaf_counts"]["N2a"],
            n2a_auto=ref57["track_b"]["cohorts"][auto]["leaf_counts"]["N2a"],
            le16k_567_delta_slots=slices["bfcl_le16k_567"]["net_slots"]), model + " NamedTC")
        a3 = summary["R_A3"][model]
        _require(a3["telescopic_identity"] == {"slots":600, "mismatches":0}, family + " telescope")
        hop_delta = sum(a3[hop]["delta_slots"] for hop in ("retain_hop", "evsi_hop", "exam3_hop"))
        _require(hop_delta == a3["exam3_hop"]["a_pass"]-a3["retain_hop"]["b_pass"], model + " telescopic sum")
        for hop, contrast in (("retain_hop", "step2_mt_nosandbox_vs_nomt"),
                              ("evsi_hop", "step3_sandbox_vs_mt_nosandbox"),
                              ("exam3_hop", "step4_full_vs_noe3")):
            diff = a3[hop]
            stats = ref57["statistics"][family + "_spine"]["contrasts"][contrast]["slices"]
            _require(all(diff[k] == v for k, v in contrast_fields(stats["bfcl_600"]).items()), model + hop)
            _require(all(diff["zc311_" + k] == v for k, v in contrast_fields(stats[SLICES[1]]).items()
                         if k in ("mcnemar_p", "delta_slots", "task_cluster_sum_p")), model + hop + " 311")
            _require(len(diff["leaf_deltas"]) == 11 and sum(diff["leaf_deltas"].values()) == 0
                     and diff["leaf_deltas"]["PASS"] == diff["delta_slots"], model + " leaf shifts")
        t58_mt = ref58["A3"][model]
        mt = a3["step_level"]["Clean-NoE3"]
        _require(mt["error_probe_unselected_rate"] == t58_mt["noe3"]["error_filter_fraction"]
                 and mt["mixed_step_error_free_rate"] == t58_mt["noe3"]["mixed_error_free_fraction"]
                 and a3["exam3_counts"] == t58_mt["full"], model + " sandbox parity")
        blind = a1["online_t057_closure"]["blind_exam1_loo"][model]
        expected = (312, 315) if family == "Jev" else (270, 301)
        _require((blind["pass_draft_exposed"], blind["pass_clean_nomt"]) == expected, model + " BlindExam1")
        nested = rb["nested_conformal_vs_top1"][model]
        _require(nested["n"] == ref58["B1"][model]["t_dev"]["total_steps"] and len(nested["folds"]) == 5
                 and nested["Top1"]["oof"]["mean_width"] == 1, model + " T_dev")
        _require(rb["online_disagreement_split_and_bifurcation"][model]["all_steps"]["n"]
                 == ref58["B1"][model]["online"]["total_steps"], model + " online steps")
    a4 = summary["R_A4"]
    bridge = a4["role_x_component_4b_bridge"][JEV]
    _require((bridge["mt_entered_step_rate"], bridge["sandbox_err_filter_rate_pct"], bridge["mt_guided_win_rate_pct"])
             == (1583 / 7244, 100 * 459 / 471, 100 * 1055 / 1583), "Jev-Clean-NoE3 bridge rates")
    for scale, slug in t55.SCALE_TO_EXECUTOR_SLUG.items():
        row = a4["pure_step_level_dual_gate_table"][scale]
        _require(row["pass_counts"] == {k:v["n_pass"] for k, v in ref52["arms_by_tier_bfcl_600"][slug].items()},
                 scale + " T052")
        _require(all(row[k] == ref58["A4"]["scales"][scale][k] for k in ("delta_inter", "diag_diff")), scale)
        for group in ("T046", "T047"):
            r = a4["n2a_competing_risk_survival"][group][scale]
            _require(r == ref58["A4"][group][scale] and abs(r["S_reach"]*r["q_lock"]-r["n2a"]/150) < 1e-12, group)
    dq = summary["R_DQ2"]
    _require(dq["clef_clean_reset"] == ref55["t054_4b_anchor_parity_and_clean_isolation_audit"]["clef27b_4b_sole_changed_slot"],
             "T055 clean replay reset")
    _require(dq["cohorts"].keys() == ref57["track_b"]["cohorts"].keys(), "18 cohorts")
    for arm, row in dq["cohorts"].items():
        _require(row["leaf_counts"] == ref57["track_b"]["cohorts"][arm]["leaf_counts"]
                 and sum(row["leaf_counts"].values()) == 600
                 and sum(row["dq2_counts"].values()) == row["scored_slots"] == 600-row["leaf_counts"]["E0_UNSCORED"], arm)
        _require(row["pass_dq2_counts"][DOOMED] == row["pass_dq2_counts"][HOLD] == 0
                 and sum(row["pass_dq2_counts"].values()) == row["leaf_counts"]["PASS"], arm + " PASS")
    _require(sum(r["scored_slots"] for r in dq["cohorts"].values()) == 10711, "D-Q2 scored census")
    _require(dq["n3a_counts"] == {DOOMED:341, WRITE:1}
             and dq["self_cleaned_n3a"] == [dict(arm="Jev-v2.3-DraftExposed", slot_key=SELF_CLEANED_SLOT, t_fail=3, dq2=WRITE)],
             "N3a intermediate recovery")
    c = summary["R_C"]
    census = c["constructive_solvability_c_solv"]
    _require(len(set(census["cohort_directories"].values())) == census["distinct_cohorts"] == 53
             and census["total_slots"] == 31800 and len(census["solved_cohorts_by_task"]) == 325
             and len(census["solved_cohorts_by_slot"]) == 600, "C-SOLV census")
    by_cohort = census["by_cohort_scored"]
    _require(by_cohort.keys() == dq["cohorts"].keys(), "C-SOLV scored cohorts")
    slot_counts = census["solved_cohorts_by_slot"]
    unsolved = {k for k, count in slot_counts.items() if count == 0}
    paths = t57.cohort_files(t55.SSD_EXP_ROOT / T057.name / "artifacts/runs", ["bfcl::" + k for k in slot_counts])
    directories = {arm: files_for_arm[0].parent for arm, files_for_arm in paths.items()}
    _require(a4 == dual_gates(ref52, ref57, ref58, directories, sorted(slot_counts)), "T052/T057/T058 dual gates")
    t55._init_replay_worker()
    for arm, row in dq["cohorts"].items():
        counts, n = row["dq2_counts"], row["scored_slots"]
        salvageable = counts[CLEAN] + counts[WRITE]
        unsolved_salvageable = 0
        for path in paths[arm]:
            if path.stem in unsolved:
                _, _, record = replay_slot((arm, path))
                unsolved_salvageable += record["scored"] and record["dq2"] in (CLEAN, WRITE)
        _require(by_cohort[arm] == dict(n=n, standard_error=0., dq2_counts=counts,
                                        dq2_rates={s: counts[s] / n for s in STATES},
                                        salvageable_fraction=salvageable / n, doomed_fraction=counts[DOOMED] / n,
                                        CONSTRUCTIVELY_SOLVABLE_S_EXEC=(salvageable - unsolved_salvageable) / n),
                 arm + " C-SOLV scored population")
    for arm, old in ((JEV, "N0_to_Jev_Clean_NoE3"), (CLEF, "N0_to_Clef27B_Clean_NoE3")):
        expected = ref54["paired_transitions"][old]["doubly_scored"]["quadrants_all"]["both_fail"]
        _require(census["both_fail"][arm][arm]["n"] == expected, "Both-Fail " + arm)
    _require(all(row["n"] == 473 for row in census["uncontaminated_4_strata"].values()), "T054 four strata")
    for level in ("slot", "task"):
        solved = census["solved_cohorts_by_" + level]
        fractions = {str(k): sum(v >= k for v in solved.values()) / len(solved) for k in (1, 3)}
        _require(census[level + "_fractions"] == fractions, "C-SOLV " + level)
    _require(census["unsolved_task_ids"] == sorted(k for k, n in census["solved_cohorts_by_task"].items() if n == 0),
             "C-SOLV unsolved tasks")
    historical = c["t054_48pair_reconciliation"]
    locked = read(files["t054_clean_track_b_full_summary.json"])["layer3_double_blind_irr"]
    historical_pairs = {p["pair_id"]: p for p in locked["unblinded_48_pairs"]}
    for trace in historical["traces"]:
        pair = historical_pairs[trace["pair_id"]]
        arm = pair["N0" if trace["arm"] == "N0" else "Jev_Clean_NoE3"]
        _require(trace["slot_key"] == pair["slot_key"] and trace["leaf"] == arm["programmatic_Q1"]
                 and all(trace[k] == arm[k] for k in ("rater1_Q2", "rater2_Q2")), trace["pair_id"])
    _require(len(historical["traces"]) == 96 and Counter(r["reason"] for r in historical["q2_disagreements"]) ==
             {"stripped_func_doc_description":3, "non_mutating_error_or_holdout":4}, "48-pair reconciliation")
    firewall = c["c1_c3_reconciled_and_firewall"]
    _require(firewall["t_gate_feature_discovery_disclosed"] is True
             and firewall["prospective_confirmation_benchmark"] == "tau2_bench_sealed_107"
             and firewall["mandatory_tdev_revalidation_before_upgrade"] is True, "prospective confirmation")
    for model, features in firewall["feature_counts_and_medians"].items():
        for field, groups in features.items():
            for group, values in groups.items():
                source = ref58["C1"][model]["features"][field][group]
                _require(values == {k: source[k] for k in ("n", "median")}, model + field + group)
    table = summary["WB03_canonical_pvalues"]
    for contrast, slices in table.items():
        a, b = contrast.split("_vs_")
        for name, row in slices.items():
            for arm, field in ((a, "a_pass"), (b, "b_pass")):
                if arm != THINK:
                    _require(row[field] == ref57["cohorts"][arm]["slices"][name]["itt_pass"], contrast + name)
                elif name == "bfcl_600":
                    _require(row[field] == 281, THINK)
    _require(len(table) == 8 and all(set(row) == set(SLICES) for row in table.values()), "canonical contrasts")


def probe(inputs):
    files, entries, directories, outcomes, short_keys = inputs
    t55._init_replay_worker()
    env = t55._WORKER_ENV
    keys = [ANCHOR_SLOT, DOOMED_ANCHOR_SLOT, HOLDOUT_ANCHOR_SLOT, MODEL_RECONCILED_PASS_SLOT]
    ref52, _, _, ref57, ref58 = references(files)
    pairs, raters = t58.blind_inputs(files)
    data = t58.arena_inputs(files)
    dirs = solvability_directories(directories)
    records = {k:{a:classify_prefix_salvageability(read(directories[a]/(k+".json")), k, env, "probe_"+a+"_"+k)
                  for a in ("N0", JEV, CLEF)} for k in keys}
    result = dict(R_DQ2=records, R_A1={}, R_A3={}, R_A4={}, R_B={}, R_C={}, WB03_canonical_pvalues={})
    for i, (model, family) in enumerate(MODELS.items()):
        clean = family+"-Clean-NoE3"
        items, ps, oof, profile = t58.arena_model(data, i)
        top_steps = read(directories[clean]/(ANCHOR_SLOT+".json"))["step_traces"]
        exposed = read(directories[family+"-v2.3-DraftExposed"]/(ANCHOR_SLOT+".json"))["step_traces"][0]
        first = top_steps[0]
        result["R_A1"][model] = dict(item=t58.anchor_rows(data, i, items[:1], ps[:1], profile)[0],
                                     slot=ANCHOR_SLOT, step_idx=first["step_idx"],
                                     clean_key=draft_key(first), exposed_key=draft_key(exposed),
                                     raw_probabilities=[s["judge_calls"][0]["raw_probabilities"] for s in (first, exposed)])
        shift_inputs = result["R_A1"][model]
        if shift_inputs["clean_key"] == shift_inputs["exposed_key"]:
            key = shift_inputs["clean_key"]
            blind_mass, exposed_mass = [t58.draft_mass(p, key) for p in shift_inputs["raw_probabilities"]]
            shift_inputs["step0_logit_shift"] = t58.logit(exposed_mass) - t58.logit(blind_mass)
        result["R_A3"][model] = dict(telescopic_identity=telescopic(outcomes, [ANCHOR_SLOT], family),
                                     itt={s:t57._strict_slot_outcome(outcomes[family+"-"+s][ANCHOR_SLOT])[0] for s in
                                          ("Clean-NoMT", "Clean-MT-NoSandbox", "Clean-NoE3", "Clean-Full")},
                                     step_level={
                                         s: dict(zip(("decision_counts", "probe_counts"), mechanism_counts(
                                             directories[family + "-" + s], [ANCHOR_SLOT], env["gt_by_id"])))
                                         for s in ("Clean-MT-NoSandbox", "Clean-NoE3")})
        fold = nested_fold(items, ps, 0, .005 if i == 0 else 1e-12)
        ranked = sorted_distribution(scale_probs_temp(ps[0], fold["temperature"]))
        result["R_B"][model] = dict(fold=fold, item_id=items[0]["item_id"], ranked=ranked, Top1=[ranked[0][0]],
                                    LAC={a:conformal_set(ranked, "LAC", q) for a, q in fold["quantiles"]["LAC"].items()},
                                    APS={a:conformal_set(ranked, "APS", q) for a, q in fold["quantiles"]["APS"].items()},
                                    wedge=t58.wedge_stats(oof[:1], profile))
        result["R_A3"][model]["decision_steps"] = [
            {k: st.get(k) for k in ("step_idx", "draft_a0_kind", "draft_a0_sig", "chosen_kind", "chosen_sig",
                                    "action_routing", "sandbox_probes", "judge_calls")}
            for st in top_steps if any(j.get("stage") == "uprog_mt_judge" and j.get("status") == "ok"
                                       for j in st.get("judge_calls") or [])
        ]
    gates = dual_gates(ref52, ref57, ref58, directories, sorted(entries))
    result["R_A4"] = dict(retired_artifacts_audit=gates["retired_artifacts_audit"],
                          role_x_component_4b_bridge=gates["role_x_component_4b_bridge"],
                          observed_4b=gates["pure_step_level_dual_gate_table"]["4B"],
                          first_unlock=t58.survival(read(directories["N0"] / (ANCHOR_SLOT + ".json")),
                                                    records[ANCHOR_SLOT]["N0"]))
    for pair in pairs:
        if pair["pair_id"] in ("PAIR_04", "PAIR_34"):
            key, pid = pair["slot_key"], pair["pair_id"]
            task_keys = [k for k in entries if entries[k]["task_id"] == entries[key]["task_id"]]
            result["R_C"][pid] = dict(slot_key=key, replay=records[key],
                historical_q2={side:[r[pid][side]["Q2"] for r in raters] for side in ("Trace_X", "Trace_Y")},
                solved_cohorts=sum(read(p/(key+".json")).get("official_valid") is True for p in dirs.values()),
                task_solved_cohorts=sum(any(read(p/(k+".json")).get("official_valid") is True for k in task_keys) for p in dirs.values()))
    result["WB03_canonical_pvalues"] = dict(slot_key=ANCHOR_SLOT, task_cluster=entries[ANCHOR_SLOT]["task_cluster_id"],
        in_zero_contact=ANCHOR_SLOT in t57.manifest_slices(entries)[SLICES[1]], in_le16k=ANCHOR_SLOT in short_keys,
        one_slot=contrast_fields(t57.compute_paired_contrast(outcomes[JEV], outcomes[THINK], [ANCHOR_SLOT],
        task_cluster_by_key={ANCHOR_SLOT:entries[ANCHOR_SLOT]["task_cluster_id"]},
        scen_cluster_by_key={ANCHOR_SLOT:entries[ANCHOR_SLOT]["scenario_cluster_id"]}, seed=20261130)))
    return result


def normalize_zero(value):
    if isinstance(value, dict):
        return {k: normalize_zero(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_zero(v) for v in value]
    if isinstance(value, float) and value == 0:
        return 0.0
    return value


def encode(obj):
    payload = json.dumps(normalize_zero(obj), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    return (payload + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("run-all", "probe-1-item", "verify-only"):
        actions.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    inputs = verify_frozen_inputs()
    if args.verify_only:
        _require(SUMMARY.stat().st_size < 500000, "summary byte limit")
        summary = read(SUMMARY)
        verify(summary)
        _require(SUMMARY.read_bytes() == encode(summary), "canonical summary JSON")
    elif args.probe_1_item:
        DUMP.write_bytes(encode(probe(inputs)))
    else:
        summary, profile = full_analysis(inputs)
        verify(summary)
        payload = encode(summary)
        _require(len(payload) < 500000, "summary byte limit")
        SUMMARY.write_bytes(payload)
        PROFILE.write_bytes(encode(profile))


if __name__ == "__main__":
    main()
