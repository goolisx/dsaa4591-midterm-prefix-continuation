"""Deterministic decisions over public source relations; no semantic retries."""
from __future__ import annotations

from copy import deepcopy

from .context_protocol import require, tool_parameters
from .context_bridge import build_choice_batches, relation_ids
from .source_store import digest


def score_to_labels(choice, *, exclude_at_or_below=1, include_at_or_above=3):
    require(type(exclude_at_or_below) is int and type(include_at_or_above) is int and
            0 <= exclude_at_or_below < include_at_or_above <= 4, "JUDGE_INVALID")
    require(choice in {"S0", "S1", "S2", "S3", "S4", "UNKNOWN"}, "JUDGE_INVALID")
    if choice == "UNKNOWN":
        return "UNKNOWN"
    value = int(choice[1:])
    return "EXCLUDE" if value <= exclude_at_or_below else "INCLUDE" if value >= include_at_or_above else "UNKNOWN"


def _answers(pool, judgments, mode):
    require(isinstance(judgments, list) and judgments, "JUDGE_INVALID")
    count = max(1, (len(relation_ids(pool)) + 15) // 16)
    require(len(judgments) == count, "JUDGE_INVALID")
    merged, seen_batches, snapshot_hash = {}, set(), None
    for judgment in judgments:
        require(isinstance(judgment, dict) and judgment.get("protocol") == "context-judgment-v1", "JUDGE_INVALID")
        binding = judgment.get("binding", {})
        require(binding.get("pool_sha256") == digest(pool) and binding.get("snapshot_id") == pool["snapshot_id"]
                and binding.get("tool_name") == pool["tool_name"] and binding.get("batch_count") == count,
                "JUDGE_INVALID")
        index = binding.get("batch_index")
        require(type(index) is int and 0 <= index < count and index not in seen_batches, "JUDGE_INVALID")
        seen_batches.add(index)
        require(snapshot_hash is None or snapshot_hash == binding.get("snapshot_sha256"), "JUDGE_INVALID")
        snapshot_hash = binding.get("snapshot_sha256")
        chunk = relation_ids(pool)[index * 16:(index + 1) * 16]
        expected = {qid for qid, _, _ in chunk}
        if index == 0:
            expected.add("POOL_STATUS")
            expected.update(f"OMIT_{i:03d}" for i in range(len(pool["slots"])))
        answers = judgment.get("answers")
        require(isinstance(answers, dict) and set(answers) == expected, "JUDGE_INVALID")
        for qid, answer in answers.items():
            require(isinstance(answer, dict) and set(answer) == {"type", "choice"}
                    and answer["type"] == "choice", "JUDGE_INVALID")
            choice = answer["choice"]
            if qid == "POOL_STATUS":
                require(choice in {"SUFFICIENT", "INCOMPLETE", "AMBIGUOUS"}, "JUDGE_INVALID")
            elif qid.startswith("OMIT_"):
                require(choice in {"KEEP_VALUE", "OMIT", "UNKNOWN"}, "JUDGE_INVALID")
            else:
                require(choice in ({"S0", "S1", "S2", "S3", "S4", "UNKNOWN"} if mode == "score" else
                        {"INCLUDE", "EXCLUDE", "UNKNOWN"}), "JUDGE_INVALID")
            require(qid not in merged, "JUDGE_INVALID")
            merged[qid] = choice
    return merged, snapshot_hash


def choose_atoms(pool, judgments, mode="select", *, soft=False, snapshot=None,
                 exclude_at_or_below=1, include_at_or_above=3):
    """Build mappings. Hard uncertainty stops; soft retains labeled uncertainty."""
    require(mode in {"score", "select"}, "JUDGE_INVALID")
    # The processor has already validated each result against its exact request.
    # Supplying snapshot also binds this aggregation independently of that caller.
    if snapshot is not None:
        from .context_protocol import validate_judgment
        requests = build_choice_batches(snapshot, pool, mode)
        by_index = {j.get("binding", {}).get("batch_index"): j for j in judgments}
        for i, request in enumerate(requests):
            validate_judgment(by_index.get(i), request)
    answers, snapshot_hash = _answers(pool, judgments, mode)
    labels = {qid: score_to_labels(answers[qid], exclude_at_or_below=exclude_at_or_below,
              include_at_or_above=include_at_or_above) if mode == "score" else answers[qid]
              for qid, _, _ in relation_ids(pool)}
    fields = {}
    reasons = []
    if answers["POOL_STATUS"] == "INCOMPLETE":
        reasons.append("POOL_INCOMPLETE")
    elif answers["POOL_STATUS"] == "AMBIGUOUS":
        reasons.append("NEEDS_INFORMATION")
    required = set(tool_parameters(snapshot).get("required", [])) if snapshot is not None else set()
    # Pool schema properties do not encode requiredness; hard commit checks again
    # against the frozen snapshot if supplied by the processor.
    for slot_index, slot in enumerate(sorted(pool["slots"], key=lambda s: s["parameter"])):
        name = slot["parameter"]
        relation_labels = {aid: labels[qid] for qid, field, aid in relation_ids(pool) if field == name}
        included = [aid for aid in slot["candidate_atom_ids"] if relation_labels[aid] == "INCLUDE"]
        unknown = [aid for aid in slot["candidate_atom_ids"] if relation_labels[aid] == "UNKNOWN"]
        omitted = answers[f"OMIT_{slot_index:03d}"]
        fields[name] = {"op": slot["assembler"], "atom_ids": included,
                        "labels": relation_labels, "omit": omitted == "OMIT"}
        if omitted == "UNKNOWN" or unknown:
            reasons.append("NEEDS_INFORMATION")
        if omitted == "OMIT" and (name in required or included):
            reasons.append("CONFLICT")
        elif omitted == "KEEP_VALUE" and not included:
            # No selected source is not evidence that an empty string was requested.
            reasons.append("NEEDS_INFORMATION")
    reasons = list(dict.fromkeys(reasons))
    return {"protocol": "parameter-plan-v1", "snapshot_id": pool["snapshot_id"],
        "snapshot_sha256": snapshot_hash, "pool_sha256": digest(pool), "tool_name": pool["tool_name"],
        "status": "SOFT_UNRESOLVED" if reasons and soft else reasons[0] if reasons else "READY",
        "failure_reasons": reasons, "soft_unresolved": bool(reasons and soft),
        "fields": fields, "decision_mode": mode,
        "thresholds": {"exclude_at_or_below": exclude_at_or_below, "include_at_or_above": include_at_or_above}
            if mode == "score" else None}


def choose_plan(pool, interpretations, judgment, *, snapshot=None):
    from .context_bridge import build_interpretation_batch
    from .context_protocol import validate_judgment
    if snapshot is not None:
        validate_judgment(judgment, build_interpretation_batch(snapshot, pool, interpretations))
    require(isinstance(judgment, dict) and judgment.get("protocol") == "context-judgment-v1"
            and judgment.get("binding", {}).get("pool_sha256") == digest(pool) and
            judgment["binding"].get("interpretation_sha256") == digest(interpretations), "JUDGE_INVALID")
    answers = judgment.get("answers")
    require(isinstance(answers, dict) and set(answers) == {"INTERPRETATION"}, "JUDGE_INVALID")
    answer = answers["INTERPRETATION"]
    require(isinstance(answer, dict) and set(answer) == {"type", "choice"} and answer["type"] == "choice",
            "JUDGE_INVALID")
    choice = answer["choice"]
    candidates = {c["candidate_id"]: c for c in interpretations["candidates"]}
    require(choice in set(candidates) | {"NONE_SUITABLE", "NEEDS_INFORMATION"}, "JUDGE_INVALID")
    status = "CANDIDATE_INVALID" if choice == "NONE_SUITABLE" else (
        "NEEDS_INFORMATION" if choice == "NEEDS_INFORMATION" else "READY")
    fields = {}
    if choice in candidates:
        for name, mapping in candidates[choice]["bindings"].items():
            fields[name] = {"op": mapping["op"], "atom_ids": deepcopy(mapping.get("atom_ids", [])),
                            "omit": mapping["op"] == "omit", "labels": {}}
    return {"protocol": "parameter-plan-v1", "snapshot_id": pool["snapshot_id"],
        "snapshot_sha256": judgment["binding"].get("snapshot_sha256"), "pool_sha256": digest(pool),
        "tool_name": pool["tool_name"], "status": status,
        "failure_reasons": [] if status == "READY" else [status], "soft_unresolved": False,
        "fields": fields, "decision_mode": "interpretation", "selected_candidate_id": choice,
        "interpretation_sha256": digest(interpretations), "thresholds": None}
