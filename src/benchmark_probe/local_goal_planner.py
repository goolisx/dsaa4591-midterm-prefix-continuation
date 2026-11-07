"""A local planner returns one public function name, never an executable call.

The public source is unchanged. The temporary planning request carries complete
tool definitions as data, while an empty native tools field prevents this role
from being mistaken for a business executor. No output repair or retry occurs.
"""
from copy import deepcopy

from benchmark_probe.on_demand import require
from fyp_pilot.protocol import canonical_json

PLANNER_MODE = "local-function-name-v1"
RESPOND = "RESPOND"
PLANNER_INSTRUCTION = (
    "Planning checkpoint: choose the next function goal for an independent executor. "
    "Use the original conversation above and the complete available function definitions below. "
    "Return exactly one available function name, preserving its spelling, or RESPOND when "
    "the next goal should be an ordinary user-facing response. "
    "Output only that name. Do not output a candidate number, JSON, arguments, a tool call, "
    "an explanation, or the user-facing response itself. "
    "The executor will choose arguments separately and may obtain prerequisites or recover "
    "from errors before invoking the selected function. A selected goal is not evidence "
    "that the overall task is complete.\n"
    "Available function definitions (public source data):\n"
)


def function_names(request):
    names = [tool["function"]["name"] for tool in request["tools"]]
    require(len(names) == len(set(names)), "local_planner_duplicate_function_name")
    require(RESPOND not in names, "local_planner_reserved_function_name")
    return names


def build_local_planner_request(request):
    function_names(request)
    prepared = deepcopy(request)
    prepared["messages"].append({"role": "user", "content":
        PLANNER_INSTRUCTION + canonical_json(request["tools"])})
    prepared["tools"] = []
    return prepared


def parse_local_goal(response, request):
    """Whitespace framing is allowed; the complete remaining content must match."""
    message = response.get("message")
    require(isinstance(message, dict) and message.get("role") == "assistant",
            "local_planner_invalid_message")
    require(not message.get("tool_calls"), "local_planner_returned_tool_call")
    content = message.get("content")
    require(isinstance(content, str), "local_planner_missing_function_name")
    selected = content.strip()
    require(selected in function_names(request) + [RESPOND],
            "local_planner_invalid_function_name")
    return selected
