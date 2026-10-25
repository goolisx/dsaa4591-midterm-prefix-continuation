"""Jev transport adapter for the versioned every-step decision protocols.

This module adapts only an already constructed, public decision envelope. It
never opens a task, snapshot, reference answer, credentials file, or ledger.
The existing bridge/client owns authentication, reservations, unknown charges,
response accounting, and the zero-retry network policy. The old on-demand
bridge remains unchanged because its partial-intention contract is different.
"""
from __future__ import annotations

import hashlib
import json
from typing import Callable

from fyp_pilot.openrouter_bridge import BridgeError, JEV_MODEL, OpenRouterBridge
from fyp_pilot.protocol import canonical_json

from .stepwise import JUDGE_INSTRUCTION, validate_judge_payload


NONE_SUITABLE_CRITERION = (
    "None of the supplied complete next-action candidates is suitable."
)


def stepwise_jev_payload(request: dict) -> dict:
    """Validate the exact SELF/Jev shared input before any paid request.

    Hashes bind the original envelope rather than a repaired or normalized
    interpretation. Validation is deliberately repeated here at the trust
    boundary so a corrupt request cannot acquire a reservation or an HTTP call.
    """
    try:
        source = request["decision_payload"]
        validated = validate_judge_payload(source)
        serialized = canonical_json(source)
        if serialized != canonical_json(validated):
            raise ValueError("validator_changed_payload")
        if request["payload_hash"] != hashlib.sha256(serialized.encode("utf-8")).hexdigest():
            raise ValueError("payload_hash_mismatch")
        if request["messages"] != [
                {"role": "system", "content": JUDGE_INSTRUCTION},
                {"role": "user", "content": serialized}]:
            raise ValueError("judge_messages_changed")
        if request.get("tools") != []:
            raise ValueError("judge_tools_present")
        seed = request.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("invalid_runner_seed")
        criteria = {candidate["id"]: canonical_json(candidate)
                    for candidate in validated["candidates"]}
        if len(criteria) != len(validated["candidates"]):
            raise ValueError("duplicate_candidate_ids")
        if validated["reserved_choices"] == ["none_suitable"]:
            if "none_suitable" in criteria:
                raise ValueError("reserved_candidate_id")
            criteria["none_suitable"] = NONE_SUITABLE_CRITERION
        elif validated["reserved_choices"] != []:
            raise ValueError("unexpected_reserved_choices")
        # The frozen Decisions transport supports 2..255 choice labels. A
        # singleton public menu must be handled explicitly by the processor.
        if not 2 <= len(criteria) <= 255:
            raise ValueError("unsupported_decisions_choice_count")
        return {"model": JEV_MODEL, "state": json.loads(serialized),
                "questions": {"decision": {"type": "choice",
                    "instructions": JUDGE_INSTRUCTION, "criteria": criteria}}}
    except Exception:
        raise BridgeError("invalid_stepwise_public_judge_request") from None


def stepwise_jev_decide(bridge: OpenRouterBridge, request: dict, *, view_adapter=None) -> dict:
    """Use the caller's durable client/ledger once, without a fresh budget.

    ``pricing=None`` in the existing bridge routes to ``client.decide`` and
    its frozen Jev pricing. Decisions has no advertised sampling seed or output
    cap; neither local-generation field is silently sent to the provider.
    """
    payload = stepwise_jev_payload(request)
    context_receipt = None
    if view_adapter is not None:
        # The adapter revalidates and derives a provider-only view. It must
        # either return admission evidence or raise BEFORE _invoke/reservation.
        payload, context_receipt = view_adapter(request)
        if not context_receipt.get("admitted"):
            raise BridgeError("jev_context_not_admitted")
    response = bridge._invoke("jev_judge", payload, metadata={
        "protocol": payload["state"]["protocol"],
        "variant": payload["state"]["variant"],
        "decision_payload_hash": request["payload_hash"],
        "runner_seed": request.get("seed"), "seed_sent_to_provider": False,
        "call_index": request.get("call_index"),
        **({"jev_context_receipt": context_receipt} if context_receipt is not None else {}),
    })
    if context_receipt is not None:
        # Recovery usage is an aggregate across HTTP attempts. Audit the last
        # actual request here; each failed attempt is also retained in journals.
        transport = response["_transport"]
        last = transport.get("last_attempt_transport",transport)
        observed = last["usage"]["input_tokens"]
        bridge._record("jev_context_observed", {
            "receipt": context_receipt,"last_attempt_input_tokens": observed,
            "aggregate_input_tokens_not_context_length":transport["usage"]["input_tokens"],
            "within_observed_30k": observed <= 30000})
        if context_receipt.get("policy", "").startswith("jev-only-estimated30k-") and observed > 30000:
            from fyp_pilot.transport import TransportError
            raise TransportError("jev_observed_input_exceeds_30k",response=response,
                cost_usd=transport["cost_usd"],usage=transport["usage"],
                recovery_attempt_ids=transport.get("recovery_attempt_ids",[]),
                unresolved_prior_reservation_ids=transport.get("unresolved_prior_reservation_ids",[]))
    return bridge._decision_result(response, payload)


def make_stepwise_jev_callback(bridge: OpenRouterBridge) -> Callable[[dict], dict]:
    """Bind an existing bridge; caller retains any deadline/timeout wrapper."""
    return lambda request: stepwise_jev_decide(bridge, request)
