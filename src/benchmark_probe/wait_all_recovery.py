"""Opt-in wait-all policy. Waiting never authorizes replay of a paid request.

Transient failures cool down before *untouched* work probes recovery. Conditions
such as invalid credentials, broken artifacts or exhausted budgets require a
positive recheck. Every path retains the original lifetime and ledger.
"""
from dataclasses import dataclass
from decimal import Decimal
import re

from benchmark_probe.recovery_control import CircuitPolicy, RecoveryCircuit


VERSION = 'wait-all-v1'
TRANSIENT = {'timeout', 'connection_not_sent', 'response_or_transport_error',
    'broker_transport_unknown', 'broker_request_unresolved_no_resend',
    'broker_request_not_found', 'broker_recovery_wait', 'local_network_error'}
TASK_TERMINAL = {'output_limit_reached', 'outer_query_limit', 'wall_budget_exhausted',
    'case_timeout',  # BFCL's per-case wall deadline; independent tasks remain valid.
    'executor_task_budget_exhausted', 'sustained_no_progress',
    'clocked_request_abandoned_before_send', 'clocked_pending_capacity',
    'shopping_phase_call_limit', 'shopping_total_call_limit',
    'episode_deadline',  # Processor-level spelling of the same per-task bound.
    'unparsed_reasoning_in_content',  # One local generation violates the reply contract.
    # _one_tool_call rejects the generated fill before execution; these are
    # single-response model outcomes, not evidence of a broken benchmark arm.
    'stepwise_mixed_tool_output', 'stepwise_one_tool_call_required',
    'stepwise_invalid_tool_call', 'stepwise_invalid_tool_call_id', 'stepwise_tool_changed',
    'common_input_tokens',
    'broker_client_deadline', 'broker_deadline_before_send', 'executor_deadline',
    'historical_unknown_payload_quarantined', 'unknown_payload_quarantined',
    'jev_protected_material_exceeds_estimated30k'}


def fault_metadata(exc):
    """Only machine fields; never copy provider text, credentials or prompts."""
    status = getattr(exc, 'status_code', None)
    return {'status_code': status if type(status) is int and 100 <= status <= 599 else None,
            'charge_unknown': bool(getattr(exc, 'charge_unknown', False)),
            'timed_out': bool(getattr(exc, 'timed_out', False))}


def decision(code, *, status_code=None, requires_review=True, environment_ok=True, queue_policy='conservative-v1'):
    base = {'policy': VERSION, 'code': code, 'status_code': status_code,
            'resend_failed_request': False}
    if not environment_ok:
        return base | {'action': 'condition_wait', 'scope': 'worker', 'condition': 'environment_health'}
    if queue_policy == 'work-conserving-v1':
        if code in {'artifact_mismatch', 'result_identity_mismatch', 'result_recent_policy_mismatch',
                    'summary_not_indexed', 'frozen_source_changed', 'missing_artifacts'}:
            return base | {'action': 'condition_wait', 'scope': 'worker', 'condition': 'execution_integrity'}
        if code == 'local_network_error':
            return base | {'action': 'condition_wait', 'scope': 'worker', 'condition': 'environment_health'}
        if code in TASK_TERMINAL or not requires_review:
            return base | {'action': 'continue', 'scope': 'task', 'condition': 'terminal_task'}
    if code in TASK_TERMINAL or not requires_review:
        return base | {'action': 'cooldown', 'scope': 'worker', 'condition': 'timer'}
    if code in TRANSIENT or (code == 'provider_error' and
                            (status_code == 429 or type(status_code) is int and 500 <= status_code <= 599)):
        return base | {'action': 'cooldown', 'scope': 'provider', 'condition': 'timer'}
    if status_code in {401, 403}:
        return base | {'action': 'condition_wait', 'scope': 'provider', 'condition': 'credentials'}
    if code == 'unresolved_exposure_cap_before_call':
        return base | {'action': 'condition_wait', 'scope': 'global', 'condition': 'broker_condition'}
    if queue_policy == 'work-conserving-v1':
        if any(word in str(code).lower() for word in ('budget', 'exposure', 'ledger', 'journal')):
            return base | {'action': 'condition_wait', 'scope': 'provider', 'condition': 'broker_condition'}
        if any(word in str(code).lower() for word in ('artifact', 'hash', 'identity')):
            return base | {'action': 'condition_wait', 'scope': 'worker', 'condition': 'execution_integrity'}
    if any(word in str(code).lower() for word in ('budget', 'exposure', 'ledger', 'journal', 'artifact', 'hash', 'identity')):
        return base | {'action': 'condition_wait', 'scope': 'global', 'condition': 'integrity_or_budget'}
    if queue_policy == 'work-conserving-v1':
        # One unknown/model/input failure is not evidence that untouched tasks
        # share its contract fault. Their frozen preflight remains mandatory.
        return base | {'action': 'continue', 'scope': 'task', 'condition': 'unclassified_task_failure'}
    return base | {'action': 'condition_wait', 'scope': 'benchmark_arm', 'condition': 'contract_or_input'}


def verified_resolution(value):
    return (isinstance(value, dict) and value.get('resolved') is True
            and isinstance(value.get('evidence_sha256'), str)
            and re.fullmatch('[0-9a-f]{64}', value['evidence_sha256']) is not None)


@dataclass(frozen=True)
class WaitAllPolicy(CircuitPolicy):
    version: str = 'shared-network-circuit-v3'
    wait_on_new_unknown: bool = True
    wait_policy: str = VERSION
    long_wait_seconds: float = 1800.
    recheck_seconds: float = 30.
    healthy_seconds: float = 300.
    healthy_successes: int = 10
    deadline_epoch: float | None = None
    until_complete: bool = False
    queue_policy: str = 'conservative-v1'
    recovery_trigger_policy: str = 'legacy-v1'

    def __post_init__(self):
        super().__post_init__()
        if self.recovery_trigger_policy not in {'legacy-v1','service-health-v1'}:
            raise ValueError('invalid_recovery_trigger_policy')
        if self.recovery_trigger_policy=='service-health-v1' and self.wait_on_new_unknown:
            raise ValueError('service_health_cannot_cool_on_unknown_fees')
        if self.queue_policy not in {'conservative-v1', 'work-conserving-v1'}:
            raise ValueError('invalid_queue_policy')
        import math
        if type(self.until_complete) is not bool or (self.until_complete and self.deadline_epoch is not None):
            raise ValueError('completion_policy_cannot_have_global_deadline')
        if (self.wait_policy != VERSION or self.stop_on_new_unknown or
            (not self.wait_on_new_unknown and self.recovery_trigger_policy!='service-health-v1')
            or any(not math.isfinite(x) or x <= 0 for x in
                   (self.long_wait_seconds, self.recheck_seconds, self.healthy_seconds))
            or type(self.healthy_successes) is not int or self.healthy_successes < 1):
            raise ValueError('invalid_wait_all_policy')
        if self.deadline_epoch is not None and (type(self.deadline_epoch) not in (int,float)
            or not math.isfinite(self.deadline_epoch) or self.deadline_epoch<=0):
            raise ValueError('invalid_original_deadline')


class WaitAllCircuit(RecoveryCircuit):
    def __init__(self, *args, condition_probe=None, policy=None, **kwargs):
        self.condition_probe = condition_probe
        super().__init__(*args, policy=policy or WaitAllPolicy(), **kwargs)

    def _review(self, s, reason):
        if reason == 'run_lifetime_limit':
            if s['mode'] != 'expired':
                s.update(mode='expired', reason=reason)
                self._event(s, 'deadline_expired', reason=reason)
            return
        conditions = s.setdefault('conditions', {})
        if reason not in conditions:
            global_words = ('budget','exposure','ledger','journal','artifact','hash','identity')
            scope = ('provider' if reason.startswith('non_transient:')
                     and not any(w in reason for w in global_words) else 'global')
            conditions[reason] = {'since': self.clock(), 'next_check': self.clock() + self.policy.recheck_seconds,
                                  'scope':scope}
            if reason.startswith('non_transient:unresolved_exposure_cap_before_call:'):
                conditions[reason]['blocked_exposure'] = s['current_unresolved_exposure']
            s['generation'] += 1
            s.update(healthy_since=None, healthy_count=0)
            self._event(s, 'condition_wait', reason=reason)
        if s['mode'] != 'expired':
            s.update(mode='condition_wait', limit=1, reason=reason,
                     retry_at=min(x['next_check'] for x in conditions.values()))

    def _cool(self, s, reason):
        if s['mode'] in {'condition_wait', 'expired'}:
            return
        # Concurrent completions share one timer instead of prolonging it.
        if s['mode'] == 'open':
            return
        s['cycles'] += 1
        s['generation'] += 1
        delay = (self.policy.long_wait_seconds if s['cycles'] > self.policy.max_recovery_cycles
                 else self.policy.cooldowns[min(s['cycles']-1, len(self.policy.cooldowns)-1)])
        delay *= 1 + .25 * max(0., min(1., self.jitter()))
        s.update(mode='open', limit=1, failures=0, successes=0,
                 healthy_since=None, healthy_count=0, retry_at=self.clock()+delay, reason=reason)
        self._event(s, 'long_wait' if s['cycles'] > self.policy.max_recovery_cycles else 'cooldown',
                    reason=reason, retry_at=s['retry_at'])

    def _guard(self, s):
        # Only read ledger facts. Never settle/release a reservation here.
        health_only = (self.policy.recovery_trigger_policy=='service-health-v1'
                       and getattr(self.ledger,'accounting_only',False))
        # No financial admission or unknown-fee trigger: do not scan/copy the
        # historical ledgers on every admission and lease renewal.
        facts = ({},{},[]) if health_only else self._facts(s)
        b, shared, new_rows = facts
        exposure = sum((Decimal(shared.get(r.get('reservation_id'), r)['reserved_usd'])
                        for r in new_rows if r['status'] != 'denied'
                        and shared.get(r.get('reservation_id'), {}).get('status') != 'settled'), Decimal(0))
        s['current_unresolved_exposure'] = None if health_only else str(exposure)
        if health_only:s['exposure_is_admission_condition']=False
        accounting_only = getattr(self.ledger, 'accounting_only', False)
        checks = {'budget_below_2USD_or_frozen': accounting_only or (not b.get('shared_frozen') and
                  min(Decimal(b['available_usd']), Decimal(b['shared_available_usd'])) >= 2),
                  'new_unresolved_exposure_limit': exposure < Decimal(self.policy.max_unknown_usd)}
        if accounting_only:
            checks = dict.fromkeys(checks, True)
        for reason, condition in list(s.get('conditions', {}).items()):
            if self.clock() < condition['next_check']:
                continue
            resolved = checks.get(reason, False)
            proof = None
            if 'blocked_exposure' in condition:
                resolved = accounting_only or exposure < Decimal(condition['blocked_exposure'])
            elif reason not in checks and self.condition_probe is not None:
                try: proof = self.condition_probe(reason)
                except Exception: proof = None
                resolved = verified_resolution(proof)
            condition['next_check'] = self.clock()+self.policy.recheck_seconds
            self._event(s, 'condition_recheck', reason=reason, resolved=resolved,
                        evidence_sha256=proof.get('evidence_sha256') if resolved and proof else None)
            if resolved:
                del s['conditions'][reason]
        if s['mode'] == 'condition_wait' and not s.get('conditions'):
            s.update(mode='half_open', limit=1, successes=0)
            self._event(s, 'conditions_cleared')
        super()._guard(s, facts=facts)
        if self.policy.deadline_epoch is not None and self.clock()>=self.policy.deadline_epoch:
            self._review(s,'run_lifetime_limit')
        if s.get('conditions') and s['mode'] != 'expired':
            s.update(mode='condition_wait', retry_at=min(x['next_check'] for x in s['conditions'].values()))

    def recheck(self):
        """Explicit local control operation. snapshot() remains a pure read."""
        with self._transaction() as s:
            self._guard(s)
        return self.snapshot()

    def snapshot(self):
        with self.lock:
            s=self._read_state()
            return (self._summary(s) | {'wait_policy':self.policy.wait_policy,
                    'queue_policy':self.policy.queue_policy,
                    'recovery_trigger_policy':self.policy.recovery_trigger_policy,
                    'unknown_fee_cooldown':self.policy.wait_on_new_unknown,
                    'deadline_epoch':None if self.policy.until_complete else min(s['started']+self.policy.lifetime_seconds,
                                        self.policy.deadline_epoch or float('inf')),
                    'until_complete':self.policy.until_complete,
                    'blocked_scopes':sorted({x['scope'] for x in s.get('conditions',{}).values()}),
                    'conditions':s.get('conditions',{})})

    def complete(self, ticket, *, ok, code=None, status_code=None):
        with self._transaction() as s:
            generation = s['active'].pop(ticket, None)
            if generation is None:
                raise ValueError('unknown_circuit_ticket')
            self._guard(s)
            if s['mode'] == 'expired':
                return
            if not ok:
                s.update(healthy_since=None, healthy_count=0)
                d = decision(code, status_code=status_code, queue_policy=self.policy.queue_policy)
                if (self.policy.recovery_trigger_policy=='service-health-v1' and
                    code in TRANSIENT and not (status_code==429 or type(status_code) is int and 500<=status_code<=599)):
                    # An ambiguous individual transport result does not establish
                    # that unrelated requests share a provider outage.
                    d = dict(action='continue',scope='task')
                if code in TASK_TERMINAL or d['action'] == 'continue' or (
                    self.policy.queue_policy == 'work-conserving-v1' and d['scope'] == 'worker'):
                    self._event(s, 'task_terminal_no_replay', code=code)
                elif d['action'] == 'condition_wait':
                    self._review(s, 'non_transient:'+str(code)+':'+str(status_code))
                else:
                    self._cool(s, code)
                return
            if generation != s['generation'] or s['mode'] in {'open', 'condition_wait'}:
                return
            s['failures'] = 0
            if s.get('healthy_since') is None: s['healthy_since'] = self.clock()
            s['healthy_count'] = s.get('healthy_count', 0)+1
            if s['mode'] == 'half_open':
                s['successes'] += 1
                if s['successes'] >= self.policy.successes_per_step:
                    s['limit'] = min(self.policy.max_inflight, s['limit']*2)
                    s['successes'] = 0
                    if s['limit'] == self.policy.max_inflight: s['mode'] = 'closed'
                    self._event(s, 'ramp', limit=s['limit'], mode=s['mode'])
            if (s['cycles'] and s['healthy_count'] >= self.policy.healthy_successes
                and self.clock()-s['healthy_since'] >= self.policy.healthy_seconds):
                s['cycles'] = 0
                self._event(s, 'healthy_incident_reset')
