"""Linear official ALFWorld world with a lossless typed action interface.

All conditions share the same schemas and public observations. Parameter values
are inserted verbatim into official command templates, never repaired. Native
logical facts are recorded only as a digest and are never exposed to the model.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json

from benchmark_probe.on_demand import digest, require
from benchmark_probe.typesafe_direct import atomic

INTERFACE = 'alfworld-typed-actions-v1'
# Templates from pinned ALFWorld alfred.twl2, including distinct put forms.
ACTIONS = {
    'go_to': ('go to {receptacle}', ['receptacle']),
    'open': ('open {receptacle}', ['receptacle']),
    'close': ('close {receptacle}', ['receptacle']),
    'take': ('take {object} from {receptacle}', ['object', 'receptacle']),
    'move': ('move {object} to {receptacle}', ['object', 'receptacle']),
    'put_into': ('put {object} into {receptacle}', ['object', 'receptacle']),
    'put_in': ('put {object} in {receptacle}', ['object', 'receptacle']),
    'examine': ('examine {target}', ['target']),
    'use': ('use {object}', ['object']),
    'heat': ('heat {object} with {receptacle}', ['object', 'receptacle']),
    'clean': ('clean {object} with {receptacle}', ['object', 'receptacle']),
    'cool': ('cool {object} with {receptacle}', ['object', 'receptacle']),
    'slice': ('slice {object} with {knife}', ['object', 'knife']),
    'look': ('look', []), 'inventory': ('inventory', []), 'help': ('help', []),
}
TOOLS = [{'type': 'function', 'function': {
    'name': name, 'description': 'Execute the native ALFWorld command: '+template+
        '. Copy entity names exactly from the observation or admissible commands.',
    'parameters': {'type': 'object', 'properties': {
        key: {'type': 'string', 'minLength': 1} for key in keys},
        'required': keys, 'additionalProperties': False}}}
    for name, (template, keys) in ACTIONS.items()]
PROMPT = ('Complete the household task described by the environment. Use the available '
    'action functions to interact. The environment returns its original feedback and '
    'admissible commands. Use exact entity names. Success is determined only by the '
    'environment. Each function call consumes one of the 50 action attempts. '
    'A response without a tool call ends the episode.')


def command_for(name, arguments):
    if name not in ACTIONS:
        raise ValueError('unknown_action_function')
    template, keys = ACTIONS[name]
    if not isinstance(arguments, dict) or set(arguments) != set(keys):
        raise ValueError('action_argument_keys')
    if any(not isinstance(arguments[k], str) or not arguments[k] for k in keys):
        raise ValueError('action_argument_type')
    return template.format(**arguments)


def public(state):
    return {'feedback': state.feedback, 'admissible_commands': list(state.admissible_commands),
            'won': bool(state.won)}


def engine_for(gamefile):
    import textworld
    from textworld.envs.pddl import PddlEnv
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    engine = AlfredDemangler(PddlEnv(textworld.EnvInfos(won=True,
        admissible_commands=True, moves=True)), shuffle=False)
    engine.load(str(gamefile))
    return engine


def close_engine(engine):
    import fast_downward
    fast_downward.close_lib(engine.unwrapped.downward_lib)


def run_alfworld(args, output, client, record, timing):
    game = (Path(args.data)/args.task).resolve()
    require(game.is_relative_to(Path(args.data).resolve()) and game.name == 'game.tw-pddl',
            'alfworld_invalid_game_path')
    engine = engine_for(game)
    state = None
    messages = []
    attempts = native_steps = 0
    normal = False
    try:
        state = engine.reset()
        initial = {'game_sha256': hashlib.sha256(game.read_bytes()).hexdigest(),
            'public': public(state), 'public_sha256': digest(public(state)),
            'facts_sha256': digest(sorted(str(f) for f in state['_facts'])),
            'interface': INTERFACE, 'tools_sha256': digest(TOOLS), 'seed': args.seed}
        atomic(output/'initial-state.json', initial)
        record('alfworld_initial_state', initial)
        messages = [{'role': 'system', 'content': PROMPT},
                    {'role': 'user', 'content': json.dumps(public(state), ensure_ascii=False)}]
        done = bool(state.won)
        while not done and attempts < 50:
            response = client.message(messages, deepcopy(TOOLS))
            messages.append(deepcopy(response))
            calls = response.get('tool_calls') or []
            if not calls:
                break
            for call in calls:
                client.check_time()
                name = call['function']['name']
                raw = call['function']['arguments']
                record('tool_request', {'name': name, 'arguments': raw, 'tool_call_id': call['id']})
                command = None
                if done or attempts >= 50:
                    feedback = {'status': 'not_executed_episode_ended'}
                else:
                    attempts += 1
                    try:
                        command = command_for(name, json.loads(raw))
                    except (ValueError, TypeError) as exc:
                        feedback = {'status': 'tool_error', 'error': str(exc)}
                    else:
                        legal = command in state.admissible_commands
                        with timing.measure('tools'):
                            state, reward, done = engine.step(command)
                        native_steps += 1
                        done = bool(done) or bool(state.won)
                        feedback = dict(public(state), status='applied' if legal else 'tool_error')
                record('alfworld_feedback', {'tool_call_id': call['id'], 'command': command,
                    'feedback': feedback, 'attempts': attempts, 'native_steps': native_steps})
                record('tool_result', {'name': name, 'result': feedback})
                messages.append({'role': 'tool', 'tool_call_id': call['id'],
                    'content': json.dumps(feedback, ensure_ascii=False)})
                atomic(output/'trajectory.private.json', messages)
                atomic(output/'terminal-state.json', {'public': public(state),
                    'attempts': attempts, 'native_steps': native_steps})
        normal = True
        return {'status': 'scored', 'official_scored': True, 'official_valid': bool(state.won),
            'official_score': int(bool(state.won)), 'turns': attempts, 'native_steps': native_steps,
            'environment_profile': INTERFACE, 'environment_health_passed': True}
    finally:
        if state is not None:
            atomic(output/'official-result.private.json', {'won': bool(state.won),
                'official_score': int(bool(state.won)), 'normal_completion': normal,
                'supplemental_only': not normal, 'attempts': attempts, 'native_steps': native_steps,
                'protocol': 'official ALFWorld TextWorld observed won', 'interface': INTERFACE})
            atomic(output/'trajectory.private.json', messages)
        close_engine(engine)
