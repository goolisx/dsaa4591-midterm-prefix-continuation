"""Per-episode official tool registries without changing tool or checker code.

The pinned executor caches worlds in its function globals, keyed by model and
task. A reused Python process must not reuse those worlds across conditions.
Clone only function namespaces: original bytecode, arguments, model/task names,
tool classes, initial configuration and scoring rules remain unchanged. Each
episode owns its namespace, including separate inference/evaluation key sets.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import FunctionType, MethodType
import uuid

from benchmark_probe import bfcl_probe as old
from benchmark_probe.on_demand import digest, require

POLICY = "fresh-official-instance-namespace-v1"
STATE_ENCODING = "official-json-insertion-order-nonfinite-v1"


def state_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=False,
        separators=(",", ":"), allow_nan=True).encode("utf-8")).hexdigest()


def clone_function(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__
    result.__dict__.update(function.__dict__)
    return result


def instance_keys(namespace):
    return sorted(key for key in namespace if key.endswith("_instance"))


class OfficialInstanceScope:
    def __init__(self, executor, *, output, record, serializable):
        self.output, self.record, self.serializable = Path(output), record, serializable
        source = executor.__globals__
        excluded = instance_keys(source)
        self.namespace = {key: value for key, value in source.items() if key not in excluded}
        self.execute = clone_function(executor, self.namespace)
        self.receipt = {"policy": POLICY, "scope_id": uuid.uuid4().hex,
            "source_registry_before_count": len(excluded), "excluded_source_instance_keys": excluded,
            "namespace_registry_initial_count": len(instance_keys(self.namespace)),
            "global_registry_untouched": True, "official_executor_code_unchanged":
                self.execute.__code__ is executor.__code__,
            "initial_state_captured_before_model": False, "initial_state_observed_verified": False,
            "initial_state_hash_encoding": STATE_ENCODING}
        self.initial_state = None

    def initialize(self, entry, model_name):
        from bfcl_eval.constants.executable_backend_config import STATELESS_CLASSES, OMIT_STATE_INFO_CLASSES
        self.receipt.update(task_id=entry["id"], model_name=model_name,
            dataset_initial_config_sha256=digest(entry.get("initial_config", {})),
            involved_classes=deepcopy(entry["involved_classes"]))
        category = entry["id"].rsplit("_", 1)[0]
        _, instances = self.execute([], deepcopy(entry.get("initial_config", {})),
            entry["involved_classes"], model_name, entry["id"],
            long_context=("long_context" in category or "composite" in category), is_evaL_run=False)
        states = []
        for name, instance in instances.items():
            if name in STATELESS_CLASSES or name in OMIT_STATE_INFO_CLASSES:
                continue
            copied = deepcopy(instance)
            states.append({"role": "state_info", "class_name": name,
                "content": {key: value for key, value in vars(copied).items() if not key.startswith("_")}})
        self.initial_state = self.serializable(states)
        path = self.output / "bfcl-initial-state.private.json"
        old.save(path, self.initial_state, sort_keys=False)
        self.receipt.update(initial_state_sha256=state_digest(self.initial_state),
            initial_state_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            initial_state_captured_before_model=True)
        self._save()
        self.record("bfcl_instance_scope_initialized", deepcopy(self.receipt))

    def observe_initial(self, inference_log):
        if self.receipt["initial_state_observed_verified"]:
            return
        first = inference_log[0] if inference_log else []
        states = [row for row in first if isinstance(row, dict) and row.get("role") == "state_info"] if isinstance(first, list) else []
        observed = state_digest(self.serializable(states))
        require(observed == self.receipt["initial_state_sha256"], "bfcl_initial_state_mismatch")
        self.receipt.update(initial_state_observed_verified=True, observed_initial_state_sha256=observed)
        self._save()
        self.record("bfcl_initial_state_verified", {"policy": POLICY, "scope_id": self.receipt["scope_id"],
            "task_id": self.receipt["task_id"], "initial_state_sha256": observed})

    def _save(self):
        old.save(self.output / "bfcl-isolation.json", self.receipt)

    def finish(self):
        keys = instance_keys(self.namespace)
        self.receipt["namespace_registry_final_keys"] = keys
        for key in keys:
            del self.namespace[key]
        self.receipt["private_registry_cleared"] = not instance_keys(self.namespace)
        self._save()


def install(handler, scorer, entry, output, record, serializable):
    """Bind a fresh executor to this handler and this official scorer only."""
    original = handler.inference_multi_turn_FC.__func__
    executor = original.__globals__["execute_multi_turn_func_call"]
    checker = scorer.__globals__["multi_turn_checker"]
    require(checker.__globals__["execute_multi_turn_func_call"] is executor,
            "bfcl_isolation_unexpected_executor_binding")
    scope = OfficialInstanceScope(executor, output=output, record=record, serializable=serializable)
    inference_globals = dict(original.__globals__, execute_multi_turn_func_call=scope.execute)
    handler.inference_multi_turn_FC = MethodType(clone_function(original, inference_globals), handler)
    isolated_checker = clone_function(checker, dict(checker.__globals__, execute_multi_turn_func_call=scope.execute))
    isolated_scorer = clone_function(scorer, dict(scorer.__globals__, multi_turn_checker=isolated_checker))
    scope.initialize(entry, handler.model_name_underline_replaced)
    return scope, isolated_scorer
