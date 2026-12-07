"""Offline T-058 mathematical foundations analysis on frozen T_dev and BFCL records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPS = ROOT / "experiments"
REPORTS = HERE.parent
T054 = REPORTS / "2026-12-02-t054-clean-track-b-bfcl"
sys.path[:0] = list(map(str, [
    T054, REPORTS / "2026-12-03-t055-multiscale-clean-track-b",
    EXPS / "exp-20261127-t041-m04-jev-dequant-confirm",
    EXPS / "exp-20261125-t036-m04-online-harness",
]))
import analyze_t054_clean_track_b as t54
import analyze_t055_multiscale_clean_track_b as t55
from calibrate_t041_jev_tdev import fit_cv5_temperature_quantized, is_offline_same_as_draft
from calibrate_m04_thresholds import route_action_state, scale_probs_temp, sorted_distribution
from run_alfworld_episode import _alf_cmd_renderer

SPEC = HERE / "approved_design_spec.md"
PIN = "e50ade87fabd7e26a94ca8e4d57bd5193ac4bd7ae7492a0b921e771b9929d17e"
SUMMARY = HERE / "t058_math_foundations_summary.json"
ANCHOR = "multi_turn_miss_func__s2__multi_turn_miss_func_87"
REWRITE_ANCHOR = "multi_turn_base__s1__multi_turn_base_185"
SEED = 20261205
WORKERS = min(8, os.cpu_count() or 4)
ETAS = (1e-12, 1e-9, 1e-6, 1e-4, 1e-3, .0025, .005, .01, .02, .05)
ALPHAS = (.05, .10, .15, .20)
MODELS = ("Jev", "Clef-27B")
N0, JEV, CLEF = t55.T054_ANCHOR_NAME_MAP
ARMS = ("N0", "ExecJudge-NoE3", "ExecJudge-JevMT-NoE3", "JevExam1-SelfMT-NoE3", "U-Prog-Clean-NoE3")
SLOTS = {c: t55.SSD_EXP_ROOT / rel for c, _, _, rel in t55.COHORT_SPECS}
FULL = {
    JEV: SLOTS[JEV].parents[1] / "U-Prog-Clean-Full/bfcl",
    CLEF: SLOTS[CLEF].parents[3] / "wave3_tgate_bfcl_full_main/slots/U-Prog-Clean-Full/bfcl",
}
N2A, N3A, N3C, N3D = (
    "N2a_RESTORE_INERTIA", "N3a_EMPTY_TURN_DIRTY_WRITE", "N3c_POST_GOAL_OVERWRITE", "N3d_INNER_PARAM_OR_ORDER_ERR",
)
C3 = {
    "formula_latex": r"\Lambda(f, \theta \mid s_t) = \log\frac{q_J(f \mid s_t)}{q_J(\text{ASK}\mid s_t)+q_J(\text{COMPLETE}\mid s_t)} - \lambda\,\bar{\ell}_E(\theta_{\mathcal{R}_f} \mid s_t, f) \ge \tau",
    "required_value_token_mask": "character-offset span alignment from JSON value nodes of keys r in R_f to vLLM response token offsets, averaging -log p_E(z_t | s_t, f, z_<t) over value tokens I_val(R_f)",
    "calibration_protocol": "5-fold out-of-fold grid fit of (lambda >= 0, tau) on T_dev only with 0% T_gate contact",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def frozen_inputs():
    data = SPEC.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == PIN, "T-058 approved design hash")
    visibility = data.decode().split("### `WB-01`")[1].split("### `WB-02`")[0]
    records = re.findall(r"`([^`\n]+(?:\.jsonl?|\.py))`（(?:SHA-256: )?`([a-f0-9]{64})`", visibility)
    _require(len(records) == 18, "WB-01 frozen input count")
    files = {}
    for name, digest in records:
        p = Path(name)
        path = (T054 if len(p.parts) == 1 else ROOT) / p
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        files[path.name] = path
    return files


def map_draft_to_menu_key(draft_action_label):
    if draft_action_label == "DIRECT_MESSAGE":
        return "DIRECT_MESSAGE"
    if "(" in draft_action_label and draft_action_label.endswith(")"):
        fn, rest = draft_action_label.split("(", 1)
        return _alf_cmd_renderer(fn, json.loads(rest[:-1]))
    return draft_action_label


def draft_mass(probs, key):
    if key == "DIRECT_MESSAGE":
        return probs.get("COMPLETE", 0.) + probs.get("ASK", 0.)
    return probs.get(key, 0.)


def logit(q):
    q = min(.995, max(.005, q))
    return math.log(q / (1 - q))


def correlation(x, y):
    if not x:
        return None
    mx, my = mean(x), mean(y)
    dx = [a - mx for a in x]
    dy = [a - my for a in y]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / denom if denom else None


def ranks(x):
    return [1 + sum(v < a for v in x) + (x.count(a) - 1) / 2 for a in x]


def ci(vals):
    vals.sort()
    return [vals[125], vals[4875]]


def arena_inputs(files):
    def rows(name):
        with files[name].open() as source:
            return {r["item_id"]: r for r in map(json.loads, source) if r["exam"] == "exam1"}
    items = rows("arena_dataset.jsonl")
    with_preds = [rows(n) for n in ("jev-1.14.0.jsonl", "cloudflare-clef-27b.jsonl")]
    blind_preds = [rows(n) for n in ("jev_1_14_base_state_preds.jsonl", "clef27b_base_state_preds.jsonl")]
    profiles = {}
    for t, name in (("040", "jev"), ("041", "jev"), ("043", "jev"), ("045", "clef27b")):
        profiles[t] = next(iter(read(files[f"t{t}_{name}_calibrated_profile.json"])["models"].values()))
    return items, with_preds, blind_preds, profiles


def anchoring_row(it, w, b, t_w, t_b):
    key = map_draft_to_menu_key(it["draft_action_label"])
    acc = set(it["acceptable_answers"])
    labels = [sorted_distribution(p)[0][0] for p in (w, b)]
    scaled = [sorted_distribution(scale_probs_temp(p, t))[0][0] for p, t in ((w, t_w), (b, t_b))]
    _require(labels == scaled, f"Calibrated top1 mismatch on {it['item_id']}")
    qw, qb = draft_mass(w, key), draft_mass(b, key)
    return dict(item_id=it["item_id"], a0_key=key, q_with=qw, q_blind=qb,
                off_menu=key != "DIRECT_MESSAGE" and key not in it["question"]["criteria"],
                shift=logit(qw) - logit(qb), exec_error=bool(it["draft_is_error"]),
                with_error=labels[0] not in acc, blind_error=labels[1] not in acc,
                raw_top1=labels, calibrated_top1=scaled,
                calibrated_top1_correct=[label in acc for label in scaled])


def anchoring_subset(rows):
    vals = [r["shift"] for r in rows]
    m = len(vals)
    rng = random.Random(SEED)
    ci95 = ci([sum(vals[rng.randrange(m)] for _ in range(m)) / m for _ in range(5000)])
    e = [r["exec_error"] for r in rows]
    result = dict(n=m, off_menu_draft_count=sum(r["off_menu"] for r in rows),
                  mean_logit_shift=mean(vals), median_logit_shift=median(vals),
                  bootstrap_95ci=ci95, positive_shift_fraction=mean(x > 0 for x in vals),
                  exec_err_rate=mean(e))
    for i, (label, field) in enumerate((("with_draft", "with_error"), ("blind", "blind_error"))):
        j = [r[field] for r in rows]
        result["judge_err_rate_" + label] = mean(j)
        result["calibrated_top1_accuracy_" + label] = mean(r["calibrated_top1_correct"][i] for r in rows)
        result["joint_err_rate_" + label] = mean(a and b for a, b in zip(e, j))
        result["phi_err_corr_" + label] = correlation(e, j)
    a, b = result["phi_err_corr_with_draft"], result["phi_err_corr_blind"]
    result["phi_err_corr_delta"] = b - a if a is not None and b is not None else None
    return result


def thresholds(profile):
    conf = profile["action_routing"]
    return {k: conf[k] for k in ("tau_abs_top1", "tau_abs_gap", "tau_mass", "tau_cliff")}


def fit_curve(job):
    items, probs, eta = job
    temp, oof, stats = fit_cv5_temperature_quantized(probs, [it["acceptable_answers"] for it in items], eta_nll=eta)
    passed = []
    for it, p in zip(items, oof):
        rt = route_action_state(p, tau_abs_top1=.80, tau_abs_gap=.40, tau_mass=.70, tau_cliff=.08, m_max=3)
        if not is_offline_same_as_draft(it["draft_action_label"], rt["top1"]):
            passed.append(rt["regime"] == "2-1_pass")
    return dict(eta=eta, mean_temp=temp, oof_ece=stats["oof_ece"], oof_nll_q0005=stats["oof_nll_q0005"],
                disagreement_21_pass_rate=mean(passed))


def active(rt):
    if rt["regime"] == "2-1_pass":
        return []
    if rt["regime"] == "2-2_mt_multi_elite":
        return rt["elites"]
    return [rt["top1"]]


def simplex_points(k):
    if k == 3:
        for a in range(101):
            for b in range(101 - a):
                yield {"a0": a / 100., "a1": b / 100., "a2": (100 - a - b) / 100.}
    else:
        rng = random.Random(SEED + k)
        for degree in (1, 3):
            for _ in range(1250):
                w = [rng.expovariate(1.) ** degree for _ in range(k)]
                total = sum(w)
                yield {f"a{i}": v / total for i, v in enumerate(w)}
        yield {f"a{i}": v for i, v in enumerate([.75, .25] + [0.] * (k - 2))}


def router_grid(k):
    for tm, tc, t1, tg in itertools.product((.45, .55, .70), (.08, .15, .25, .30),
                                            (.70, .75, .80, .85, .90), (.40, .50, .60)):
        if t1 >= tm and tg >= tc:
            ft1, ftg, ftc = (Fraction(str(t)) for t in (t1, tg, tc))
            bound = min(1 - ft1, (1 - ftg) / 2)
            empty = bound < ftc or bound <= Fraction(1, k)
            yield tm, tc, t1, tg, bound, empty


def nonempty_witness_checks(k):
    rational_witness_failures = 0
    runtime_interior_witness_failures = 0
    runtime_equality_float_misses = 0
    for tm, tc, t1, tg, bound, empty in router_grid(k):
        if empty:
            continue
        ft1, ftg, ftc = (Fraction(str(t)) for t in (t1, tg, tc))
        low = max(ftc, Fraction(1, k))
        p2 = (low + bound) / 2 if bound > low else bound
        p1 = 1 - p2
        valid = p1 >= ft1 and p1 - p2 >= ftg and p2 >= ftc and p2 > Fraction(1, k)
        rational_witness_failures += not valid
        p = {"a0": float(p1), "a1": float(p2), **{f"a{i}": 0. for i in range(2, k)}}
        full = route_action_state(p, tau_abs_top1=t1, tau_abs_gap=tg, tau_mass=tm, tau_cliff=tc)
        reduced = route_action_state(p, tau_abs_top1=2., tau_abs_gap=2., tau_mass=tm, tau_cliff=tc)
        runtime_valid = full["regime"] == "2-3_force" and full["m_star"] >= 2 and active(full) != active(reduced)
        if not runtime_valid:
            if bound > low:
                runtime_interior_witness_failures += 1
            else:
                runtime_equality_float_misses += 1
    return dict(rational_witness_failures=rational_witness_failures,
                runtime_interior_witness_failures=runtime_interior_witness_failures,
                runtime_equality_float_misses=runtime_equality_float_misses)


def audit_grid(job):
    k, points = job
    counts = Counter()
    grid = defaultdict(list)
    for tm, tc, t1, tg, _, empty in router_grid(k):
        grid[tm, tc].append((t1, tg, empty))
    for p in points:
        ranked = sorted_distribution(p)
        p1, p2 = ranked[0][1], ranked[1][1]
        for (tm, tc), thresholds_to_check in grid.items():
            reduced = route_action_state(p, tau_abs_top1=2., tau_abs_gap=2., tau_mass=tm, tau_cliff=tc)
            for t1, tg, empty in thresholds_to_check:
                full = route_action_state(p, tau_abs_top1=t1, tau_abs_gap=tg, tau_mass=tm, tau_cliff=tc)
                wedge = p1 >= t1 and p1 - p2 >= tg and full["m_star"] >= 2
                counts["tested"] += 1
                counts["wedge_hits"] += wedge
                counts["equivalence_counterexamples"] += (active(full) != active(reduced)) != wedge
                counts["emptiness_counterexamples"] += wedge and empty
                if k == 5 and p["a0"] == .75 and p["a1"] == .25 and (t1, tg, tc) == (.75, .50, .25):
                    counts["equality_boundary_hits"] += wedge
    return counts


def conformal_scores(ranked, acceptable):
    acc = set(acceptable)
    probs = dict(ranked)
    lac = 1 - max((probs.get(a, 0.) for a in acc), default=0.)
    mass = 0.
    for a, v in ranked:
        mass += v
        if a in acc:
            return lac, mass
    return lac, 1.


def quantile(scores, alpha):
    n = len(scores)
    k = min(n, max(1, math.ceil((n + 1) * (1. - alpha))))
    return sorted(scores)[k - 1]


def prediction_set(ranked, method, q):
    if method == "LAC":
        chosen = [a for a, v in ranked if 1. - v <= q] or [ranked[0][0]]
    else:
        chosen = []
        mass = 0.
        for a, v in ranked:
            chosen.append(a)
            mass += v
            if mass >= q:
                break
    return chosen[:3], len(chosen)


def coverage(rows):
    return dict(n=len(rows), coverage=mean(r[0] for r in rows), union_coverage=mean(r[1] for r in rows),
                valid_draft_union_coverage=mean(r[2] for r in rows),
                mean_width=mean(r[3] for r in rows), uncapped_width_ge4_rate=mean(r[4] >= 4 for r in rows))


def conformal(items, oof, online):
    ranked = [sorted_distribution(p) for p in oof]
    scores = [conformal_scores(r, it["acceptable_answers"]) for r, it in zip(ranked, items)]
    online_ranked = [(sorted_distribution(p), set(elites)) for p, elites in online]
    result = {}
    probe = {}
    for col, method in enumerate(("LAC", "APS")):
        result[method] = {}
        probe[method] = {}
        vals = [s[col] for s in scores]
        for alpha in ALPHAS:
            fold_q = [quantile([v for i, v in enumerate(vals) if i % 5 != f], alpha) for f in range(5)]
            full_q = quantile(vals, alpha)
            rows = []
            disagreement = []
            for i, (it, r) in enumerate(zip(items, ranked)):
                pred, width = prediction_set(r, method, fold_q[i % 5])
                acc = set(it["acceptable_answers"])
                key = map_draft_to_menu_key(it["draft_action_label"])
                covered = bool(set(pred) & acc)
                draft_covered = bool({"ASK", "COMPLETE"} & acc) if key == "DIRECT_MESSAGE" else key in acc
                row = (covered, covered or draft_covered, covered or not bool(it["draft_is_error"]), len(pred), width)
                rows.append(row)
                if not is_offline_same_as_draft(key, r[0][0]):
                    disagreement.append(row)
                if i == 0:
                    probe[method][alpha] = dict(score=vals[i], q_hat=fold_q[0], prediction_set=pred, uncapped_width=width)
            counts = Counter()
            for r, elites in online_ranked:
                pred, width = prediction_set(r, method, full_q)
                selected = set(pred)
                counts.update(dict(mean_width=len(pred), uncapped_width_ge4_rate=int(width >= 4),
                                   contains_router_rate=int(selected >= elites), subset_of_router_rate=int(selected <= elites),
                                   exact_agreement_rate=int(selected == elites)))
            result[method][alpha] = dict(oof=coverage(rows), disagreement=coverage(disagreement),
                                         fold_quantiles=fold_q, full_quantile=full_q,
                                         online={k: v / len(online) for k, v in counts.items()})
    return result, probe


def svd_stats(g):
    a, b, c, d = g
    s = a * a + b * b + c * c + d * d
    determinant = a * d - b * c
    root = math.sqrt(max(0., s * s - 4 * determinant * determinant))
    major, minor = (s + root) / 2, (s - root) / 2
    return dict(sigma1_squared=major, sigma2_squared=minor, rank1_var_frac=major / s if s > 0 else 1.,
                additive_residual_ss=(a - b - c + d) ** 2 / 4)


def cluster_sign_flip(clusters):
    nz = [v for _, v in sorted(clusters.items()) if v]
    observed = abs(sum(nz))
    if not nz:
        return 1.
    if len(nz) <= 16:
        hits = sum(abs(sum(v * s for v, s in zip(nz, signs))) >= observed
                   for signs in itertools.product((-1, 1), repeat=len(nz)))
        return hits / 2 ** len(nz)
    rng = random.Random(20261130)
    hits = sum(abs(sum(v if rng.randrange(2) == 1 else -v for v in nz)) >= observed for _ in range(20000))
    return (hits + 1) / 20001.


def itt(d):
    return int(bool(d.get("scored")) and d.get("status") == "ok" and bool(d.get("official_valid")))


def parameter_signatures(d):
    signatures = Counter()
    if d.get("scored"):
        for st in d["step_traces"]:
            if st.get("chosen_kind") == "tool_call":
                obj = json.loads(st["chosen_sig"])
                calls = obj["tool_calls"] if "tool_calls" in obj else [obj]
                for call in calls:
                    if isinstance(call.get("args"), dict):
                        signature = json.dumps(call["args"], sort_keys=True)
                        signatures[call["tool"], signature] += 1
    return signatures


def conditional_entropy(signatures):
    def summarize(counts, total_key):
        by_tool = Counter()
        for (tool, _), n in counts.items():
            by_tool[tool] += n
        total = sum(by_tool.values())
        h = sum(-n / total * math.log2(n / by_tool[tool]) for (tool, _), n in counts.items())
        return {total_key: total, "unique_signature_count": len(counts), "conditional_entropy_bits": h}

    parameterized = {key: n for key, n in signatures.items() if key[1] != "{}"}
    result = summarize(parameterized, "n_parameterized_calls")
    result["all_tool_calls"] = summarize(signatures, "n_tool_calls")
    return result


def probe_counts(steps):
    counts = Counter()
    for st in steps:
        probes = st.get("sandbox_probes", [])
        if len(probes) < 2:
            continue
        errors = [v for v in probes if v["had_error"]]
        counts["error_probes"] += len(errors)
        counts["unselected_error_probes"] += sum(v["action_sig"] != st["chosen_sig"] for v in errors)
        if 0 < len(errors) < len(probes):
            counts["mixed_steps"] += 1
            counts["mixed_selected_error_free"] += any(not v["had_error"] and v["action_sig"] == st["chosen_sig"] for v in probes)
    return counts


def exam3_counts(steps):
    counts = Counter()
    for st in steps:
        diags = st.get("exam3_diagnostics", [])
        counts["non_ok_parameter_slots"] += sum(len(d.get("reasons", [])) for d in diags)
        calls = st.get("regen_calls", [])
        sources = {rc["tag"]: rc["sig"] for rc in calls}
        sources["orig_a0"] = st.get("draft_a0_sig")
        probes = {v["action_sig"]: v["had_error"] for v in st.get("sandbox_probes", [])}
        for rc in calls:
            tag = str(rc.get("tag", ""))
            if tag != "single_exam3_param_fix" and not tag.startswith("mt_exam3_fix_") and rc.get("mode") != "exam3_param_fix":
                continue
            counts["regen_calls"] += 1
            if rc.get("changed"):
                counts["changed_signature"] += 1
                if tag == "single_exam3_param_fix":
                    orig = sources["orig_a0"]
                else:
                    idx = int(tag.rsplit("_", 1)[1])
                    orig = sources[next(d["internal_tag"] for d in diags if d["cand_idx"] == idx)]
                counts["rescued_sandbox_error"] += probes[orig] and not probes[rc["sig"]]
                counts["changed_error_free_call"] += not probes[orig]
                counts["modified_candidate_chosen"] += rc["sig"] == st["chosen_sig"]
                counts["changed_error_free_chosen"] += (not probes[orig]) and rc["sig"] == st["chosen_sig"]
    return counts


def value_tokens(value):
    if isinstance(value, dict):
        return [t for v in value.values() for t in value_tokens(v)]
    if isinstance(value, list):
        return [t for v in value for t in value_tokens(v)]
    if value is None or isinstance(value, bool):
        return []
    return re.findall(r"[a-z0-9]{2,}", str(value).lower())


def public_features(st, entry, prior, env):
    p = st["judge_calls"][0]["calibrated_probabilities"]
    tool = st["chosen_tool"]
    schema = next(d for cls in entry["involved_classes"] for d in env["func_docs_by_class"][cls] if d["name"] == tool)
    required = schema["parameters"].get("required", [])
    args = json.loads(st["chosen_sig"])["args"]
    tokens = [t for k in required if k in args for t in value_tokens(args[k])]
    turns = entry["question"][:st["user_turn_count"]]
    messages = ["\n".join(m["content"] for m in turn) if turn else env["holdout_user_prompt"] for turn in turns]
    context = "\n".join(messages + prior).lower()
    return dict(r_term=(p.get("ASK", 0.) + p.get("COMPLETE", 0.)) / max(1e-12, p.get(tool, 0.)),
                H_norm=-sum(v * math.log(max(1e-12, v)) for v in p.values()) / math.log(max(2, len(p))),
                g_req=mean(t in context for t in tokens) if tokens else None)


def extract_features(steps, rec, baseline, env, uid):
    tid, cat = rec["task_id"], rec["category"]
    entry = env["data_by_id"][tid]
    gt = env["gt_by_id"][tid]
    pos = cat == "multi_turn_miss_func" and baseline["leaf"] == N2A and rec["leaf"] == "PASS"
    subtag = str(rec.get("subtag", ""))
    trigger = (int(subtag.rsplit("_", 1)[1])
               if rec["leaf"] == N3A and subtag.startswith("dirty_empty_turn_") else None)
    selected = {}
    stop_count = dict(forced_tool_call=0, all_intervened=0)
    for st in steps:
        if st.get("draft_a0_kind") != "direct_message" or not st.get("intervened"):
            continue
        prior_success = bool(st.get("turn_has_prior_tool_success"))
        stop_count["all_intervened"] += prior_success
        if st.get("chosen_kind") != "tool_call":
            continue
        stop_count["forced_tool_call"] += prior_success
        idx = st["user_turn_count"] - 1
        groups = []
        if pos and idx == min(map(int, entry["missed_function"])):
            groups.append("pos_n2a_rescue")
        if idx == trigger and not gt[idx]:
            groups.append("neg_n3a_dirty")
        if cat == "multi_turn_miss_param" and not gt[idx]:
            groups.append("neg_missparam_empty_gt")
        if groups:
            selected[st["step_idx"]] = groups
    features = defaultdict(list)
    if selected:
        prior = []
        last_turn = max(st["user_turn_count"] for st in steps if st["step_idx"] in selected)
        execute = env["mt_utils"].execute_multi_turn_func_call
        args = (entry["initial_config"], entry["involved_classes"], uid, tid, "long_context" in cat, True)
        try:
            _, instances = execute([], *args)
            tool_steps = (st for st in steps if st.get("chosen_kind") == "tool_call")
            for turn, turn_steps in itertools.groupby(tool_steps, key=lambda st: st["user_turn_count"]):
                if turn > last_turn:
                    break
                at_trigger = turn - 1 == trigger and not gt[turn - 1]
                if at_trigger:
                    turn_start = t54._public_state_snapshot(instances)
                    clean_prefix = []
                for st in turn_steps:
                    groups = selected.get(st["step_idx"], [])
                    if groups:
                        row = public_features(st, entry, prior, env)
                        for group in groups:
                            if group != "neg_n3a_dirty":
                                features[group].append(row)
                    dirty_candidate = "neg_n3a_dirty" in groups
                    if dirty_candidate:
                        before = t54._public_state_snapshot(instances)
                    returns, instances = execute(t54._sig_to_bfcl_calls(st["chosen_sig"]), *args)
                    prior.extend(returns)
                    if dirty_candidate:
                        if t54._public_state_snapshot(instances) != before:
                            features["neg_n3a_dirty"].append(row)
                            features["neg_n3a_trigger_turn_forced"].append(row)
                        elif before == turn_start:
                            clean_prefix.append(row)
                if at_trigger and t54._public_state_snapshot(instances) != turn_start:
                    features["neg_n3a_trigger_turn_forced"].extend(clean_prefix)
        finally:
            t54._cleanup_mt_globals(env["mt_utils"], uid + "_")
    return dict(features), stop_count


def classify(d, key, cohort):
    return t54.classify_slot_record(d, key, t55._WORKER_ENV, uid_prefix="t058_" + cohort + "_" + key, capture_detailed_trace=False)


def survival(d, r):
    env = t55._WORKER_ENV
    unlock = min(map(int, env["data_by_id"][r["task_id"]]["missed_function"]))
    turns = t55._extract_turns_decoded(d, t54._sig_to_bfcl_calls)
    leaf = r["leaf"]
    reached = (leaf != "E0_UNSCORED"
               and not (leaf.startswith("N1_") and r["t_fail"] is not None and r["t_fail"] < unlock)
               and len(turns) >= unlock + 1)
    return dict(t_unlock=unlock, t_fail=r["t_fail"], leaf=leaf, reached=reached,
                raw_turn_entry=leaf != "E0_UNSCORED" and len(turns) >= unlock + 1,
                empty_at_unlock=reached and len(turns) > unlock and len(turns[unlock]) == 0)


def replay_chunk(keys):
    env = t55._WORKER_ENV
    results = []
    for key in keys:
        if key == ANCHOR:
            anchor_start = time.perf_counter()
        slot = {}
        for cohort in (N0, JEV, CLEF):
            d = read(SLOTS[cohort] / (key + ".json"))
            rec = classify(d, key, cohort)
            record = dict(replay=rec)
            if cohort == N0 and rec["category"] == "multi_turn_miss_func":
                record["survival"] = survival(d, rec)
            if cohort != N0:
                full = read(FULL[cohort] / (key + ".json"))
                steps = d.get("step_traces", [])
                features, stop = extract_features(steps, rec, slot[N0]["replay"], env, "t058_features_" + cohort + "_" + key)
                record.update(full_pass=itt(full), noe3_pass=itt(d), probes=probe_counts(steps),
                              exam3=exam3_counts(full.get("step_traces", [])), features=features, stop_count=stop,
                              signatures=parameter_signatures(d), online=[
                                  (s["judge_calls"][0]["calibrated_probabilities"], active(s["action_routing"]))
                                  for s in steps if s.get("action_routing") or s.get("judge_calls")
                              ])
                if key == ANCHOR:
                    record["probe"] = dict(slot_id=key, noe3_pass=itt(d), full_pass=itt(full),
                                           steps=[{k: s.get(k) for k in ("step_idx", "draft_a0_kind", "chosen_kind", "chosen_sig",
                                                                        "user_turn_count", "intervened", "sandbox_probes")} for s in steps],
                                           exam3_diagnostics=[s["exam3_diagnostics"] for s in full.get("step_traces", []) if s.get("exam3_diagnostics")],
                                           exam3_counts=record["exam3"], survival=slot[N0]["survival"], features=features)
            slot[cohort] = record
        if key == ANCHOR:
            slot["micro_profile_seconds"] = time.perf_counter() - anchor_start
        results.append((key, slot))
    return results


def n0_chunk(job):
    cohort, paths = job
    return [survival(d, classify(d, p.stem, cohort)) for p in paths for d in [read(p)]]


def summarize_survival(rows):
    reach = sum(r["reached"] for r in rows)
    count = sum(r["leaf"] == N2A for r in rows)
    _require(len(rows) == 150 and all(r["reached"] and r["t_fail"] == r["t_unlock"] for r in rows if r["leaf"] == N2A), "N2a unlock parity")
    return dict(n=150, n2a=count, N_reach=reach, S_reach=reach / 150, q_lock=count / reach,
                raw_turn_entry_survival=mean(r["raw_turn_entry"] for r in rows),
                first_unlock_turn_empty_rate_given_reached=sum(r["empty_at_unlock"] for r in rows) / reach)


def auroc(pos, neg, higher_on_positive):
    if not pos or not neg:
        return None
    return sum(.5 if p == n else float((p > n) == higher_on_positive) for p in pos for n in neg) / (len(pos) * len(neg))


def separability(records, cohort):
    groups = defaultdict(list)
    stop = {name: dict(steps=0, unique_slots=0, steps_helped=0, steps_hurt=0, steps_hurt_n3c=0,
                       slots_helped=0, slots_hurt=0, slots_hurt_n3c=0)
            for name in ("forced_tool_call", "all_intervened")}
    for slot in records.values():
        obs = slot[cohort]
        for name, rows in obs["features"].items():
            groups[name].extend(rows)
        n0 = slot[N0]["replay"]["leaf"]
        arm = obs["replay"]["leaf"]
        outcomes = dict(helped=n0 != "PASS" and arm == "PASS", hurt=n0 == "PASS" and arm != "PASS",
                        hurt_n3c=n0 == "PASS" and arm == N3C)
        for name, n in obs["stop_count"].items():
            totals = stop[name]
            totals["steps"] += n
            totals["unique_slots"] += int(n > 0)
            for outcome, matched in outcomes.items():
                if matched:
                    totals["steps_" + outcome] += n
                    totals["slots_" + outcome] += int(n > 0)
    for totals in stop.values():
        for unit in ("step", "slot"):
            hurt = totals[unit + "s_hurt_n3c"]
            totals[unit + "_helped_per_hurt_n3c"] = totals[unit + "s_helped"] / hurt if hurt else None
    out = {}
    for field in ("r_term", "H_norm", "g_req"):
        data = {k: [row[field] for row in groups[k] if row[field] is not None]
                for k in ("pos_n2a_rescue", "neg_n3a_dirty", "neg_n3a_trigger_turn_forced", "neg_missparam_empty_gt")}
        out[field] = {}
        for k, x in data.items():
            desc = dict(n=len(x), unavailable=len(groups[k]) - len(x), mean=mean(x) if x else None, median=median(x) if x else None)
            if k != "pos_n2a_rescue":
                desc["auroc"] = auroc(data["pos_n2a_rescue"], x, field == "g_req")
            out[field][k] = desc
    return dict(features=out, post_goal=stop)


def exam3_summary(records, cohort):
    case = Counter()
    clusters = Counter()
    probes, regen = Counter(), Counter()
    for slot in records.values():
        obs = slot[cohort]
        a, b = obs["full_pass"], obs["noe3_pass"]
        case[a, b] += 1
        clusters[obs["replay"]["task_id"]] += a - b
        probes.update(obs["probes"])
        regen.update(obs["exam3"])
    return dict(n_task_clusters=len(clusters), full_pass=case[1, 0] + case[1, 1], noe3_pass=case[0, 1] + case[1, 1], full_pass_noe3_fail=case[1, 0],
                noe3_pass_full_fail=case[0, 1], both_pass=case[1, 1], both_fail=case[0, 0], cluster_sign_flip_p=cluster_sign_flip(clusters),
                noe3=dict(probes, error_filter_fraction=probes["unselected_error_probes"] / probes["error_probes"],
                          mixed_error_free_fraction=probes["mixed_selected_error_free"] / probes["mixed_steps"]),
                full=regen)


def observed(counts, n):
    base, ss, sj, js, jj = counts
    g = [(v - base) / n for v in (ss, sj, js, jj)]
    return dict(delta_inter=(jj - js - sj + ss) / n, diag_diff=(js - sj) / n, net_gain_matrix=[g[:2], g[2:]], **svd_stats(g))


def scale_bootstrap(scale):
    dirs = t55.TRACK3_2X2_ARMS_BY_SCALE[scale]
    counts = []
    clusters = defaultdict(lambda: [0] * 6)
    for col, cohort in enumerate(dirs.values()):
        n = 0
        paths = sorted(SLOTS[cohort].glob("*.json"))
        _require(len(paths) == 600, f"{cohort} slot count")
        for p in paths:
            val = itt(read(p))
            task = p.stem.split("__")[-1]
            row = clusters[task]
            row[col] += val
            if col == 0:
                row[5] += 1
            n += val
        counts.append(n)
    cids = sorted(clusters)
    _require(len(cids) == 325, "A4 task clusters")
    rng = random.Random(SEED)
    dist = defaultdict(list)
    for _ in range(5000):
        picked = [cids[rng.randrange(325)] for _ in range(325)]
        ss = [sum(col) for col in zip(*(clusters[c] for c in picked))]
        x = observed(ss[:5], ss[5])
        for key in ("delta_inter", "diag_diff", "rank1_var_frac"):
            dist[key].append(x[key])
    return dict(pass_counts=dict(zip(ARMS, counts)), **observed(counts, 600),
                bootstrap_95ci={k: ci(v) for k, v in dist.items()})


def indices(gamma, a_s, a_j, b_s, b_j):
    return dict(alpha_self=a_s, alpha_jev=a_j, beta_self=b_s, beta_jev=b_j,
                pi_mech=gamma * (a_j - a_s) * (b_j - b_s), D_mech=gamma * (a_j * b_s - a_s * b_j))


def cascade(scales, t52, t55summary):
    cohorts = t55summary["cohorts"]
    for scale, row in scales.items():
        slug = t55.SCALE_TO_EXECUTOR_SLUG[scale]
        arms = t52["arms_by_tier_bfcl_600"][slug]
        miss = t52["miss_func_150_dissection"][slug]
        names = t55.TRACK3_2X2_ARMS_BY_SCALE[scale]
        n0 = cohorts[names["N0"]]["itt_pass"]
        jj = cohorts[names["Jev_Jev"]]["leaf_counts"]
        js = cohorts[names["Jev_Self"]]["leaf_counts"]
        gamma = (1 - n0 / 600) * (1 - jj[N3D] / (600 - n0))
        def brake(c):
            return 1 - sum(c.get(k, 0) for k in ("N1_FORCE_TERMINATED", N3A, N3C)) / 600
        activation = [arms[k]["mt_entered_steps"] / arms[k]["steps_total"] for k in (ARMS[1], ARMS[3])]
        new = [miss[k]["when_a0_refused_exam1_hit_new_pct"] / 100 for k in (ARMS[1], ARMS[3])]
        win = [arms[k]["mt_guided_win_rate_pct"] / 100 for k in ARMS[3:]]
        row.update(gamma_obs=gamma, primary_all600=indices(gamma, *activation, brake(js), brake(jj)),
                   secondary_step_trace=indices(gamma, *new, *win))
        row["sensitivity"] = {}
        for label in ("bfcl_506_zero_task_overlap", "bfcl_372_zero_scenario_overlap"):
            cs = t52["contrasts_by_slice"][label][slug]
            c_ss = cs["C_proto__ExecJudge_vs_N0"]
            counts = [c_ss["b_pass"], c_ss["a_pass"], cs["C_mt_jev_given_self_exam1__JevMT_vs_ExecJudge"]["a_pass"],
                      cs["C_exam1_jev_given_self_mt__JevExam1SelfMT_vs_ExecJudge"]["a_pass"],
                      cs["C_exam1_jev_given_jev_mt__JevAll_vs_JevMT"]["a_pass"]]
            s = observed(counts, c_ss["n_planned"])
            _require(round(s["delta_inter"] * 100, 2) == t52["interactions_2x2_by_slice"][label][slug]["net_interaction_pp"], label)
            row["sensitivity"][label] = s
        cut = [cohorts[c]["uncontaminated_excl_t042_25_scenarios"] for c in names.values()]
        _require(all(v["total_slots"] == 488 for v in cut), "T055 uncontaminated slice")
        row["sensitivity"]["bfcl_488"] = observed([v["itt_pass"] for v in cut], 488)
    correlations = {}
    for model in ("primary_all600", "secondary_step_trace"):
        correlations[model] = {}
        for index, target in (("pi_mech", "delta_inter"), ("D_mech", "diag_diff")):
            x = [r[model][index] for r in scales.values()]
            y = [r[target] for r in scales.values()]
            correlations[model][index] = dict(pearson_r=correlation(x, y), spearman_rho=correlation(ranks(x), ranks(y)),
                                              sign_agreement=mean((a > 0) - (a < 0) == (b > 0) - (b < 0) for a, b in zip(x, y)))
    return dict(scales=scales, correlations=correlations)


def stratum(n0, j):
    a, b = n0["replay_valid"], j["replay_valid"]
    if a == b:
        return "both_pass" if a else "both_fail"
    if j["interventions"] >= 1:
        return "helped_int_ge1" if b else "hurt_int_ge1"


def controls(rec, target):
    a = rec["leaf"] == N3A
    b = a or (rec["category"] == "multi_turn_miss_param" and rec["leaf"] in
              (N3D, "N4a_MISSING_QUERY_TOOL", "N4b_QUERY_ARG_MISMATCH"))
    return [float(a), float(b)]


def pair_values(pair, raters, slot):
    out = {}
    for side in ("Trace_X", "Trace_Y"):
        arm = N0 if pair[side + "_arm"] == "N0_4B_T037" else JEV
        rec = slot[arm]["replay"]
        _require(rec["leaf"] == pair[side + "_programmatic_Q1"], pair["pair_id"] + " " + side + " Q1")
        labels = [r[pair["pair_id"]][side]["Q2"] for r in raters]
        for target in ("S_EXEC", "U_AMBIG"):
            key = ("N0" if arm == N0 else "Jev") + "_" + target
            out[key] = dict(target=target, arm=arm, leaf=rec["leaf"], Q2=labels,
                            Y=mean(label == target for label in labels), g=controls(rec, target))
    return out


def blind_inputs(files):
    pairs = read(files["blind_key_manifest.json"])["pairs"]
    raters = [{r["pair_id"]: r for r in read(files[f"rater{i}_pass1_q2_locked.json"])["ratings"]} for i in (1, 2)]
    return pairs, raters


def difference_estimates(records, files):
    pairs, raters = blind_inputs(files)
    frame = defaultdict(list)
    for slot in records.values():
        a, b = (slot[c]["replay"] for c in (N0, JEV))
        if a["scored"] and b["scored"] and a["base_num"] not in t54.T042_EXCLUDED_BASE_NUMS:
            h = stratum(a, b)
            if h in dict(t54.SAMPLED_STRATA_QUOTAS):
                frame[h].append(slot)
    counts = {h: len(rows) for h, rows in frame.items()}
    sample = [(p, pair_values(p, raters, records[p["slot_key"]])) for p in pairs]
    estimates = {}
    for key, first in sample[0][1].items():
        arm, target = first["arm"], first["target"]
        means = {h: list(map(mean, zip(*(controls(slot[arm]["replay"], target) for slot in rows)))) for h, rows in frame.items()}
        vectors = [defaultdict(list) for _ in range(3)]
        for pair, data in sample:
            h = pair["stratum"]
            y = data[key]["Y"]
            vectors[0][h].append(y)
            for i in range(2):
                vectors[1 + i][h].append(means[h][i] + (y - data[key]["g"][i]))
        result = dict(population_control_means=means)
        for name, v in zip(("baseline", "g1", "g2"), vectors):
            est = t54._ipw_binary_estimate(v, counts, n_boot=5000, seed=2026120255)
            population_size = sum(counts.values())
            est["finite_population_variance"] = sum(
                (counts[h] / population_size) ** 2 * (1 - len(vals) / counts[h])
                * sum((val - mean(vals)) ** 2 for val in vals) / (len(vals) - 1) / len(vals)
                for h, vals in v.items()
            )
            est["finite_population_se"] = math.sqrt(est["finite_population_variance"])
            lower, upper = est["stratified_bootstrap_95ci_proportion"]
            est["bootstrap_95ci_width"] = upper - lower
            if name != "baseline":
                base_var = result["baseline"]["finite_population_variance"]
                ppi_var = est["finite_population_variance"]
                est["baseline_to_ppi_variance_ratio"] = base_var / ppi_var if ppi_var else None
                for se, field in (("finite_population_se", "ipw_estimated_se_proportion_ratio"),
                                  ("stratified_bootstrap_se_proportion", "stratified_bootstrap_se_proportion_ratio")):
                    denom = result["baseline"][se]
                    est[field] = est[se] / denom if denom else None
            result[name] = est
        estimates[key] = result
    return dict(population_counts=counts, sampled_counts=dict(Counter(p["stratum"] for p in pairs)), estimates=estimates)


def nondegeneracy(files):
    matrix = read(files["t048_degeneracy_and_benchmark_matrix.json"])
    alf = matrix["alfworld_cohorts"]
    return dict(alfworld_entropy_bits={k: v["bijection_zero_entropy_proof"]["residual_executor_entropy_bits_given_command"] for k, v in alf.items()},
                left_pole_exact_pct=[alf["t043_s1_tdev24_tail_user_" + s]["overall_exact_compliance_pct"] for s in ("noe3", "full")],
                right_pole_collapse_pct=[alf[k]["mt_collapse_to_a0_pct"] for k in ("t043_s2_tgate268_jev_clean_noe3", "t045_w2_tgate268_clef_clean_noe3")],
                bfcl={k: {f: v["scored_ok_slots_only"][f] for f in ("named_tool_choice_exact_pct", "mt_collapse_to_a0_pct")} for k, v in matrix["bfcl_cohorts"].items()})


def arena_model(data, idx):
    items, wp, bp, profiles = data
    names = ("043", "045")
    profile = profiles[names[idx]]
    paired = [it for key, it in sorted(items.items()) if wp[idx][key]["status"] == "ok" and bp[idx].get(key, {}).get("status") == "ok"]
    ts = profile["calibration_stats"]["blind_exam1_action"]["fold_temps"]
    blind = [bp[idx][it["item_id"]]["probabilities"] for it in paired]
    oof = [scale_probs_temp(p, ts[i % 5]) for i, p in enumerate(blind)]
    return paired, blind, oof, profile


def wedge_stats(probs, profile):
    total = force = hits = 0
    for p in probs:
        rt = route_action_state(p, **thresholds(profile))
        total += 1
        force += rt["regime"] == "2-3_force"
        hits += rt["regime"] == "2-3_force" and rt["m_star"] >= 2
    return dict(total_steps=total, force_steps=force, wedge_steps=hits, wedge_pct=100 * hits / total)


def anchor_rows(data, idx, paired, blind, profile):
    items, wp, bp, profiles = data
    tw = profiles["040"]["temperatures"]["action"] if idx == 0 else profile["temperatures"]["action"]
    tb = profile["temperatures"]["action"]
    return [anchoring_row(it, wp[idx][it["item_id"]]["probabilities"], p, tw, tb) for it, p in zip(paired, blind)]


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def full_analysis(files):
    started = time.perf_counter()
    data = arena_inputs(files)
    items, wp, bp, profiles = data
    prepared = [arena_model(data, i) for i in range(2)]
    t52 = read(files["t052_full6_2x2_ablation_summary.json"])
    t55summary = read(files["t055_multiscale_clean_track_b_summary.json"])
    t54summary = read(files["t054_layer12_deterministic_summary.json"])
    result = {"A1": {"nondegeneracy": nondegeneracy(files)}, "A2": {"zero_bin": [0., .005], "upper_exclusive": True,
              "eta_star": .005, "zero_bin_loss_eps": -math.log(1e-12), "zero_bin_loss_eta_star": -math.log(.005)},
              "A3": {}, "B1": {}, "B2": {}, "C1": {}, "C3": C3}
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=t55._init_replay_worker) as pool:
        keys = sorted(p.stem for p in SLOTS[N0].glob("*.json"))
        anchor_jobs = [pool.submit(replay_chunk, part) for part in chunks(keys, 12)]
        n0_jobs = {}
        for cohort in SLOTS:
            if "__N0_" in cohort and cohort != N0:
                n0_jobs[cohort] = [pool.submit(n0_chunk, (cohort, b)) for b in chunks(sorted(SLOTS[cohort].glob("multi_turn_miss_func*.json")), 20)]
        scale_jobs = {k: pool.submit(scale_bootstrap, k) for k in t55.SCALES_ORDERED}
        curve_jobs = {}
        ordered = [items[key] for key in sorted(items)]
        for tag, its, probs in (("040", ordered, [wp[0][it["item_id"]]["probabilities"] for it in ordered]),
                              ("043", prepared[0][0], prepared[0][1])):
            curve_jobs[tag] = [pool.submit(fit_curve, (its, probs, eta)) for eta in ETAS]
        grid_jobs = {k: [pool.submit(audit_grid, (k, b)) for b in chunks(list(simplex_points(k)), 250)] for k in (3, 5, 10, 20)}
        records = dict(entry for job in anchor_jobs for entry in job.result())
        for idx, (model, cohort) in enumerate(zip(MODELS, (JEV, CLEF))):
            paired, blind, oof, profile = prepared[idx]
            rows = anchor_rows(data, idx, paired, blind, profile)
            online = [entry for slot in records.values() for entry in slot[cohort]["online"]]
            signatures = Counter()
            for slot in records.values():
                signatures.update(slot[cohort]["signatures"])
            result["A1"][model] = dict(parameter_entropy=conditional_entropy(signatures))
            subsets = {"all_items": rows, "in_menu_items": [r for r in rows if not r["off_menu"]],
                       "non_terminal_draft": [r for r in rows if r["a0_key"] != "DIRECT_MESSAGE"],
                       "error_draft": [r for r in rows if r["exec_error"]]}
            result["A1"][model].update({k: anchoring_subset(v) for k, v in subsets.items()})
            result["A3"][model] = exam3_summary(records, cohort)
            uncontaminated = {k: slot for k, slot in records.items()
                              if slot[N0]["replay"]["base_num"] not in t54.T042_EXCLUDED_BASE_NUMS}
            result["A3"][model]["bfcl_488"] = exam3_summary(uncontaminated, cohort)
            result["B1"][model] = dict(t_dev=wedge_stats(oof, profile), online=wedge_stats((p for p, _ in online), profile))
            result["B2"][model], _ = conformal(paired, oof, online)
            result["C1"][model] = separability(records, cohort)
        result["C2"] = difference_estimates(records, files)
        result["C1"]["cohorts"] = {}
        for c, name in t55.T054_ANCHOR_NAME_MAP.items():
            rows = {k: s[c]["replay"] for k, s in records.items()}
            roll = t54._summarize_cohort(rows)
            _require(roll["leaf_counts"] == t55summary["cohorts"][c]["leaf_counts"], c)
            if c in (N0, JEV):
                for f in ("by_split_leaf_counts", "leaf_counts"):
                    _require(roll[f] == t54summary["cohorts"][name][f], c + " " + f)
            result["C1"]["cohorts"][c] = {k: roll[k] for k in ("leaf_counts", "by_split_leaf_counts")}
        result["A4"] = cascade({k: v.result() for k, v in scale_jobs.items()}, t52, t55summary)
        survival_by_cohort = {k: summarize_survival([r for job in jobs for r in job.result()]) for k, jobs in n0_jobs.items()}
        survival_by_cohort[N0] = summarize_survival([s[N0]["survival"] for s in records.values() if "survival" in s[N0]])
        for t, cs in (("T047", t55.TRACK1_JEV_SCALING_PAIRS), ("T046", t55.TRACK2_CLEF27B_SCALING_PAIRS)):
            result["A4"][t] = {scale: survival_by_cohort[cs[scale][0]] for scale in t55.SCALES_ORDERED}
        for t, jobs in curve_jobs.items():
            result["A2"][t] = [j.result() for j in jobs]
        result["B1"]["grid"] = {}
        for k, jobs in grid_jobs.items():
            counts = Counter()
            for job in jobs:
                counts.update(job.result())
            result["B1"]["grid"][k] = dict(counts, **nonempty_witness_checks(k))
    return result, dict(wall_seconds=time.perf_counter() - started, cpu_workers=WORKERS, paired_anchor_slots=len(records), scale_arm_slots=18000,
                       micro_profile_slot=ANCHOR, micro_profile_seconds=records[ANCHOR]["micro_profile_seconds"])


def verify(s, files):
    t52 = read(files["t052_full6_2x2_ablation_summary.json"])
    t55s = read(files["t055_multiscale_clean_track_b_summary.json"])
    t54s = read(files["t054_layer12_deterministic_summary.json"])
    a1 = s["A1"]["nondegeneracy"]
    _require(all(v == 0. for v in a1["alfworld_entropy_bits"].values()), "ALFWorld conditional entropy")
    _require(a1["left_pole_exact_pct"] == [100., 100.] and a1["right_pole_collapse_pct"] == [57.64, 51.44], "ALFWorld poles")
    _require(all(v["named_tool_choice_exact_pct"] == 100. and v["mt_collapse_to_a0_pct"] == 0. for v in a1["bfcl"].values()), "BFCL nondegeneracy")
    for model, n, counts in zip(MODELS, (214, 220), ((334, 333), (313, 314))):
        _require(s["A1"][model]["all_items"]["n"] == n and s["B1"][model]["t_dev"]["total_steps"] == n, model + " Exam I pairs")
        e = s["A1"][model]["error_draft"]
        _require(all(e[k] is None for k in ("phi_err_corr_with_draft", "phi_err_corr_blind", "phi_err_corr_delta")), model + " constant indicator")
        _require(s["A1"][model]["parameter_entropy"]["conditional_entropy_bits"] > 0, model + " conditional entropy")
        a = s["A3"][model]
        _require(a["n_task_clusters"] == 325 and (a["noe3_pass"], a["full_pass"]) == counts and a["both_pass"] + a["both_fail"] + a["full_pass_noe3_fail"] + a["noe3_pass_full_fail"] == 600, model + " paired ITT")
    _require((s["A3"]["Jev"]["full_pass_noe3_fail"], s["A3"]["Jev"]["noe3_pass_full_fail"]) == (29, 30), "T043 paired wins")
    for c, name in t55.T054_ANCHOR_NAME_MAP.items():
        row = s["C1"]["cohorts"][c]
        _require(row["leaf_counts"] == t55s["cohorts"][c]["leaf_counts"] and sum(row["leaf_counts"].values()) == 600, c)
        if c in (N0, JEV):
            _require(all(row[k] == t54s["cohorts"][name][k] for k in row), c + " T054 parity")
    for tag, curve, eta, field in (("040", "040", 1e-12, "exam1_action"), ("041", "040", .005, "exam1_action"), ("043", "043", .005, "blind_exam1_action")):
        p = next(iter(read(files[f"t{tag}_jev_calibrated_profile.json"])["models"].values()))["calibration_stats"][field]
        v = next(r for r in s["A2"][curve] if r["eta"] == eta)
        _require(v["mean_temp"] == p["mean_temp"] and v["oof_ece"] == p["oof_ece"], tag + " calibration")
        _require(v["oof_nll_q0005"] == p["oof_nll" if tag == "040" else "oof_nll_q0005"], tag + " NLL")
    a2 = s["A2"]
    _require(a2["zero_bin"] == [0., .005] and a2["upper_exclusive"] and a2["eta_star"] == .005 and
             round(a2["zero_bin_loss_eps"], 6) == 27.631021 and round(a2["zero_bin_loss_eta_star"], 6) == 5.298317, "A2 analytic constants")
    for i, k in enumerate(t55.SCALES_ORDERED):
        arm_ref = t52["arms_by_tier_bfcl_600"][t55.SCALE_TO_EXECUTOR_SLUG[k]]
        scale = s["A4"]["scales"][k]
        _require(scale["pass_counts"] == {arm: arm_ref[arm]["n_pass"] for arm in ARMS}, "T052 " + k)
        v = t52["interactions_2x2_by_slice"]["bfcl_600"][t55.SCALE_TO_EXECUTOR_SLUG[k]]
        _require(abs(scale["delta_inter"] - v["net_interaction_slots"] / 600) < 1e-12, "factorial interaction " + k)
        for tag, expected in (("T047", (44, 55, 74, 111, 60, 45)), ("T046", (40, 57, 74, 112, 61, 42))):
            r = s["A4"][tag][k]
            _require(r["n2a"] == expected[i] and r["n2a"] <= r["N_reach"] and
                     abs(r["S_reach"] * r["q_lock"] - r["n2a"] / 150) < 1e-12, tag + " N2a " + k)
    for k, v in s["B1"]["grid"].items():
        _require(v["tested"] == (5151 if int(k) == 3 else 2501) * 180 and v["equivalence_counterexamples"] == 0 and
                 v["emptiness_counterexamples"] == 0 and v["rational_witness_failures"] == 0 and
                 v["runtime_interior_witness_failures"] == 0 and
                 v["runtime_equality_float_misses"] == (0 if int(k) == 3 else 3), "B1 grid K=" + str(k))
        if int(k) == 5:
            _require(v["equality_boundary_hits"] == 3, "K=5 equality boundary")
    c2 = s["C2"]
    _require(c2["population_counts"] == dict(hurt_int_ge1=18, helped_int_ge1=91, both_fail=192, both_pass=172)
             and c2["sampled_counts"] == dict(t54.SAMPLED_STRATA_QUOTAS), "T054 sampling frame")
    for k, v in dict(N0_U_AMBIG=.157839, Jev_U_AMBIG=.041019, N0_S_EXEC=.842161, Jev_S_EXEC=.928402).items():
        _require(c2["estimates"][k]["baseline"]["ipw_estimated_proportion"] == v, "T054 " + k)
    _require(s["C3"] == C3, "C3 preregistration")


def probe(files):
    data = arena_inputs(files)
    pairs, raters = blind_inputs(files)
    pair = next(r for r in pairs if r["pair_id"] == "PAIR_01")
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=t55._init_replay_worker) as pool:
        records = dict(pool.submit(replay_chunk, [ANCHOR, pair["slot_key"]]).result())
    out = {"A1": {}, "A2": {}, "B1": {}, "B2": {}, "A3": {}, "A4": {}, "C1": {},
         "C2": dict(pair=pair, observations=pair_values(pair, raters, records[pair["slot_key"]]))}
    full = read(FULL[JEV] / (REWRITE_ANCHOR + ".json"))
    rewrite_steps = [st for st in full["step_traces"] if exam3_counts([st])["regen_calls"]]
    out["A3"]["Jev_exam3_rewrite_probe"] = dict(
        slot_id=REWRITE_ANCHOR, exam3_counts=exam3_counts(rewrite_steps),
        steps=[{k: st[k] for k in ("step_idx", "draft_a0_sig", "chosen_sig", "regen_calls",
                                    "exam3_diagnostics", "sandbox_probes")} for st in rewrite_steps],
    )
    for idx, (model, cohort) in enumerate(zip(MODELS, (JEV, CLEF))):
        its, blind, oof, profile = arena_model(data, idx)
        it = its[0]
        out["A1"][model] = anchor_rows(data, idx, [it], blind[:1], profile)[0]
        rt = route_action_state(oof[0], **thresholds(profile))
        reduced = route_action_state(oof[0], tau_abs_top1=2., tau_abs_gap=2.,
                                   tau_mass=profile["action_routing"]["tau_mass"], tau_cliff=profile["action_routing"]["tau_cliff"])
        out["B1"][model] = dict(item_id=it["item_id"], probabilities=oof[0], route=rt, active_elites=active(rt),
                              wedge_hit=rt["regime"] == "2-3_force" and rt["m_star"] >= 2,
                              removed_thresholds_elites=active(reduced))
        obs = records[ANCHOR][cohort]
        _, sets = conformal(its, oof, obs["online"])
        out["B2"][model] = dict(item_id=it["item_id"], sets=sets)
        out["A3"][model] = obs["probe"]
        out["C1"][model] = dict(slot_id=ANCHOR, baseline=records[ANCHOR][N0]["replay"], arm=obs["replay"],
                              features=obs["features"], post_goal_steps=obs["stop_count"])
    paired, blind, _, _ = arena_model(data, 0)
    ordered = [it for _, it in sorted(data[0].items())]
    with_probs = [data[1][0][it["item_id"]]["probabilities"] for it in ordered]
    anchor_id = paired[0]["item_id"]
    for tag, its, probs, eta in (
        ("T040_eps1e12", ordered, with_probs, 1e-12),
        ("T040_half_quantum", ordered, with_probs, .005),
        ("T043_half_quantum", paired, blind, .005),
    ):
        idx = next(i for i, it in enumerate(its) if it["item_id"] == anchor_id)
        acceptable = [it["acceptable_answers"] for it in its]
        mean_temp, calibrated, stats = fit_cv5_temperature_quantized(probs, acceptable, eta_nll=eta)
        mass = sum(calibrated[idx].get(a, 0.) for a in acceptable[idx])
        out["A2"][tag] = dict(item_id=anchor_id, fold=idx % 5, eta=eta, mean_temp=mean_temp,
                              fold_temperature=stats["fold_temps"][idx % 5], probabilities=probs[idx],
                              oof_probabilities=calibrated[idx], acceptable_answers=acceptable[idx],
                              oof_loss=-math.log(max(eta, mass)))
    for scale, names in t55.TRACK3_2X2_ARMS_BY_SCALE.items():
        out["A4"][scale] = dict(slot_id=ANCHOR, pass_by_arm={k: itt(read(SLOTS[c] / (ANCHOR + ".json"))) for k, c in names.items()})
    out["A4"]["anchor_survival"] = records[ANCHOR][N0]["survival"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("run-all", "probe-1-item", "verify-only"):
        group.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    files = frozen_inputs()
    if args.run_all:
        s, profile = full_analysis(files)
        verify(s, files)
        write(SUMMARY, s)
        _require(SUMMARY.stat().st_size < 500000, "T058 summary size")
        write(HERE / "t058_micro_profile.json", profile)
    elif args.probe_1_item:
        write(HERE / "whitebox_runtime_dump.json", probe(files))
    else:
        verify(read(SUMMARY), files)


if __name__ == "__main__":
    main()
