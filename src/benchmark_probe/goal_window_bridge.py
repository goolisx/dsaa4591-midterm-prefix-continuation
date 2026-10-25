"""Separate opt-in response metadata adapter; old runs keep their original bridge."""
from copy import deepcopy
from fyp_pilot.openrouter_bridge import OpenRouterBridge


def decision_bridge_class(policy, request):
    """The switch enables an opt-in; it must not alter legacy route requests."""
    requested = request.get("decision_metadata_policy")
    if requested is None:
        return OpenRouterBridge
    if requested != "goal-confidence-v1" or policy != "goal-confidence-v1":
        raise ValueError("goal_decision_metadata_transport_not_enabled")
    return GoalWindowBridge


class GoalWindowBridge(OpenRouterBridge):
    @staticmethod
    def _decision_result(response, payload):
        result = OpenRouterBridge._decision_result(response, payload)
        # Preserve even inconsistent metadata. The opted-in controller owns the
        # declared schedule/fallback policy, while base choice validation stays.
        result["decision_distribution"] = deepcopy(response["answers"]["decision"])
        result["decision_distribution"]["provider_model"] = response.get("model")
        result["decision_distribution"]["source"] = "provider-response-not-verbalized"
        return result
