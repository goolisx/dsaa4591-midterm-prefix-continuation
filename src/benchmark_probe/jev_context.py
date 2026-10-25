"""Jev-only projections and fail-closed admission for a 32,000-token contract.

No public exact Jev counter has been verified. The current OpenRouter runtime
therefore CANNOT admit strict32k-v1. An injected exact_count is an integration
seam for a future verified full-request counter, not an implementation of one.
Character/byte estimates and returned usage are never admission evidence.
"""
from copy import deepcopy
import json
import math
import re

from benchmark_probe.on_demand import digest, require
from benchmark_probe.stepwise_bridge import stepwise_jev_payload
from fyp_pilot.protocol import ProtocolError, canonical_json

CONTEXT_POLICY = "jev-only-strict32k-v1"
INPUT_LIMIT = 32000
FIT_TARGET = 30000
ESTIMATED_POLICY = "jev-only-estimated30k-v2"
ESTIMATE_MARGIN = 1.15
ESTIMATE_OVERHEAD = 512


class JevContextError(ProtocolError):
    def __init__(self, code, receipt):
        super().__init__(code, code)
        self.receipt = deepcopy(receipt)


def estimate_tokens(text):
    """fast-jev-compaction's heuristic. NOT a token count or an upper bound."""
    total = 0.0
    for piece in re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text, flags=re.ASCII):
        if piece[0].isascii() and piece[0].isdigit():
            total += len(piece) / 2
        elif piece[0].isascii() and piece[0].isalpha():
            total += 1 + (len(piece) - 1) // 6
        else:
            total += .9
    return math.ceil(total)


def _history(messages):
    return [{"id": f"m{i:04d}", "content": None, **deepcopy(m)}
            for i, m in enumerate(messages) if m["role"] != "system"]


def lossless_view(request):
    """Validate the original envelope, then remove only proven parallel copies.

    Repeated source events are NOT deduplicated. Every original source message,
    tool schema and candidate remains present once. restore_lossless_view can
    reconstruct the complete original provider body for an audit.
    """
    body = stepwise_jev_payload(request)
    require(body["state"]["variant"] == "rf", "jev_view_requires_rf")
    view = deepcopy(body)
    state = view["state"]["state"]
    content = state["observation"]["content"]
    require(isinstance(content, dict) and isinstance(content.get("source_messages"), list),
            "jev_view_source_messages_required")
    messages = content["source_messages"]
    require(state["history"] == _history(messages), "jev_view_history_not_redundant")
    ids = [c["id"] for c in view["state"]["candidates"]]
    del state["history"]
    del view["state"]["candidates"]
    view["state"]["view_manifest"] = {
        "policy": CONTEXT_POLICY, "source_body_sha256": digest(body),
        "source_messages_sha256": digest(messages), "candidate_order": ids,
        "history_location": "state.observation.content.source_messages (ordered, read once)",
        "candidates_location": "questions.decision.criteria (complete original menu)",
        "source_message_indices": list(range(len(messages))), "omitted_transactions": [],
        "view_is_lossy": False}
    return view


def restore_lossless_view(view):
    body = deepcopy(view)
    manifest = body["state"].pop("view_manifest")
    require(manifest["view_is_lossy"] is False and not manifest["omitted_transactions"],
            "jev_view_not_losslessly_restorable")
    messages = body["state"]["state"]["observation"]["content"]["source_messages"]
    require(digest(messages) == manifest["source_messages_sha256"], "jev_view_source_changed")
    body["state"]["state"]["history"] = _history(messages)
    body["state"]["candidates"] = [json.loads(body["questions"]["decision"]["criteria"][cid])
                                        for cid in manifest["candidate_order"]]
    require(digest(body) == manifest["source_body_sha256"], "jev_view_roundtrip_changed")
    return body


def _complete_transactions(messages):
    """Only contiguous, fully paired call/result groups; unknown layouts stay.

    A malformed group is never partially removed. Reused call IDs are protected.
    User/system/plain assistant messages are never elision candidates.
    """
    counts = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            cid = call.get("id")
            counts[cid] = counts.get(cid, 0) + 1
    groups = []
    for i, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if message.get("role") != "assistant" or not calls:
            continue
        ids = [call.get("id") for call in calls]
        if any(not isinstance(cid, str) or not cid or counts[cid] != 1 for cid in ids):
            continue
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        result_ids = [m.get("tool_call_id") for m in messages[i+1:j]]
        if len(result_ids) == len(ids) and set(result_ids) == set(ids):
            # Protect IDs referenced elsewhere, even if the local group looks valid.
            all_results = [m.get("tool_call_id") for m in messages if m.get("role") == "tool"]
            if all(all_results.count(cid) == 1 for cid in ids):
                groups.append(list(range(i, j)))
    return groups


def prepare_strict_view(request, *, exact_count=None, counter_id=None,
                        allow_old_transaction_elision=True):
    """Build and fit using a TRUSTED exact full-payload counter, or refuse.

    The counter must include state, instructions, all criteria and model-side
    formatting overhead for this model revision. No production implementation
    is supplied. An estimated count, Qwen tokenizer or post-response usage
    cannot implement this contract. Test counters exercise control flow only.
    """
    view = lossless_view(request)
    manifest = view["state"]["view_manifest"]
    receipt = {"policy": CONTEXT_POLICY, "input_limit": INPUT_LIMIT,
        "fit_target": FIT_TARGET, "source_body_sha256": manifest["source_body_sha256"],
        "deduplicated_body_sha256": digest(view),
        "estimated_tokens_not_a_bound": estimate_tokens(canonical_json(view)),
        "exact_input_tokens": None, "counter_id": counter_id, "admitted": False,
        "view_is_lossy": False, "source_overwritten": False}
    if exact_count is None or not isinstance(counter_id, str) or not counter_id.strip():
        raise JevContextError("jev_strict_context_unverifiable", receipt)

    def count():
        value = exact_count(deepcopy(view))
        require(type(value) is int and value >= 0, "jev_invalid_exact_token_count")
        return value

    measured = count()
    messages = view["state"]["state"]["observation"]["content"]["source_messages"]
    groups = _complete_transactions(messages)
    # All user/system/plain text messages stay; the latest complete transaction
    # stays too. Older groups may be omitted even within one long user turn.
    # This is Jev's budget view, not the paused 4B hide-and-request-readback arm.
    removable = groups[:-1]
    original_messages = deepcopy(messages)
    removed = set()
    for group in removable if allow_old_transaction_elision else []:
        if measured <= FIT_TARGET:
            break
        removed.update(group)
        manifest["omitted_transactions"].append({"source_indices": group,
            "source_sha256": digest([original_messages[i] for i in group]),
            "reason": "old-complete-transaction-for-jev-budget"})
        manifest["source_message_indices"] = [i for i in range(len(original_messages)) if i not in removed]
        manifest["view_is_lossy"] = True
        messages[:] = [deepcopy(original_messages[i]) for i in manifest["source_message_indices"]]
        measured = count()
    receipt.update(exact_input_tokens=measured, view_body_sha256=digest(view),
                   view_is_lossy=manifest["view_is_lossy"],
                   omitted_transactions=deepcopy(manifest["omitted_transactions"]))
    if measured > INPUT_LIMIT:
        raise JevContextError("jev_protected_material_exceeds_32k", receipt)
    receipt["admitted"] = True
    return view, receipt


def require_runtime_counter():
    """No unverified estimator can be selected as a strict production counter."""
    raise JevContextError("jev_strict_context_unverifiable", {
        "policy": CONTEXT_POLICY, "admitted": False,
        "reason": "No verified exact Jev counter or configured 32K enforcing transport",
        "provider_calls": 0, "new_cost_reservations": 0})


def estimated_input_tokens(payload):
    """User-authorized estimate including complete JSON, margin and overhead.

    This remains a heuristic; provider usage is audited separately. It is not
    related to the transport's existing dollar-reservation input_bound.
    """
    return math.ceil(estimate_tokens(canonical_json(payload)) * ESTIMATE_MARGIN) + ESTIMATE_OVERHEAD


def prepare_estimated_view(request):
    """Fit the Jev-only view to <=30,000 ESTIMATED input tokens.

    Source messages, the 4B view and original tool menu stay intact. Complete
    old call/result groups may be omitted only in the Jev view. Protected
    material that cannot fit is a visible input-cap outcome, not silent clipping.
    """
    view = lossless_view(request)
    manifest = view["state"]["view_manifest"]
    manifest["policy"] = ESTIMATED_POLICY
    messages = view["state"]["state"]["observation"]["content"]["source_messages"]
    original = deepcopy(messages)
    groups = _complete_transactions(original)
    omitted = set()
    initial = estimated_input_tokens(view)
    measured = initial
    for group in groups[:-1]:
        if measured <= FIT_TARGET:
            break
        omitted.update(group)
        manifest["omitted_transactions"].append({"source_indices": group,
            "source_sha256": digest([original[i] for i in group]),
            "reason": "old-complete-transaction-for-jev-estimated-budget"})
        manifest["source_message_indices"] = [i for i in range(len(original)) if i not in omitted]
        manifest["view_is_lossy"] = True
        messages[:] = [deepcopy(original[i]) for i in manifest["source_message_indices"]]
        measured = estimated_input_tokens(view)
    # A single latest result may itself exceed the whole budget (a09 observed
    # this with a broad product search). Keep its call/id and a visible excerpt,
    # rather than declaring the full result an untouchable planning input.
    # This is Jev-only; the executor still receives the complete original result.
    abridged = {}
    if measured > FIT_TARGET:
        manifest["abridged_results"] = []
        candidates = [(i,m) for i,m in enumerate(messages)
                      if m.get("role") == "tool" and isinstance(m.get("content"),str)]
        for cap in (4096,2048,1024,512,128):
            for i,message in sorted(candidates,key=lambda item:len(item[1]["content"]),reverse=True):
                source_index=manifest["source_message_indices"][i]
                raw=original[source_index]["content"]
                if len(raw)<=cap or (source_index in abridged and abridged[source_index]["excerpt_cap"]<=cap):
                    continue
                head=cap*2//3;tail=cap-head
                message["content"]=(raw[:head]+f"\n[... {len(raw)-cap} characters omitted in Jev view; full result retained for executor ...]\n"+raw[-tail:])
                abridged[source_index]={"source_index":source_index,"source_sha256":digest(original[source_index]),
                    "original_characters":len(raw),"excerpt_cap":cap,"tool_call_id":message.get("tool_call_id")}
                manifest["view_is_lossy"]=True
                manifest["abridged_results"]=list(abridged.values())
                measured=estimated_input_tokens(view)
                if measured<=FIT_TARGET:break
            if measured<=FIT_TARGET:break
    receipt = {"policy": ESTIMATED_POLICY, "estimated_limit": FIT_TARGET,
        "estimate_margin": ESTIMATE_MARGIN, "estimate_overhead": ESTIMATE_OVERHEAD,
        "initial_estimated_tokens": initial, "estimated_input_tokens": measured,
        "exact_input_tokens": None, "strict_tokenizer_guarantee": False,
        "source_body_sha256": manifest["source_body_sha256"],
        "view_body_sha256": digest(view), "view_is_lossy": manifest["view_is_lossy"],
        "omitted_transactions": deepcopy(manifest["omitted_transactions"]),
        "abridged_results": deepcopy(manifest.get("abridged_results",[])),
        "source_overwritten": False,"admitted": measured <= FIT_TARGET}
    if not receipt["admitted"]:
        raise JevContextError("jev_protected_material_exceeds_estimated30k",receipt)
    return view,receipt
