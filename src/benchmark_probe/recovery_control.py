"""Opt-in durable shared circuit. No inference, process launch or ledger writes."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import random
import threading
import time
import uuid


@dataclass(frozen=True)
class CircuitPolicy:
    version: str = 'shared-network-circuit-v1'
    cooldowns: tuple = (30., 120., 300., 600.)
    failure_threshold: int = 2
    successes_per_step: int = 2
    max_recovery_cycles: int = 6
    max_unknown_usd: str = '0.25'
    lifetime_seconds: float = 23*3600
    max_inflight: int = 4
    window_seconds: float = 300.
    window_timeouts: int = 3
    stop_on_new_unknown: bool = False
    wait_on_new_unknown: bool = False

    def __post_init__(self):
        import math
        if (self.version not in {'shared-network-circuit-v1','shared-network-circuit-v2','shared-network-circuit-v3'} or not self.cooldowns
            or any(type(x) not in (int,float) or not math.isfinite(x) or x <= 0 for x in self.cooldowns)
            or type(self.failure_threshold) is not int or self.failure_threshold < 1
            or type(self.successes_per_step) is not int or self.successes_per_step < 1
            or type(self.max_recovery_cycles) is not int or self.max_recovery_cycles < 1
            or not math.isfinite(self.lifetime_seconds) or self.lifetime_seconds <= 0
            or type(self.max_inflight) is not int or not 1 <= self.max_inflight <= 8
            or not math.isfinite(self.window_seconds) or self.window_seconds <= 0
            or type(self.window_timeouts) is not int or self.window_timeouts < 1
            or type(self.stop_on_new_unknown) is not bool
            or type(self.wait_on_new_unknown) is not bool
            or (self.wait_on_new_unknown and (self.stop_on_new_unknown or self.version!='shared-network-circuit-v3'))
            or not Decimal(self.max_unknown_usd).is_finite() or Decimal(self.max_unknown_usd) <= 0):
            raise ValueError('invalid_circuit_policy')


class RecoveryCircuit:
    def __init__(self, path, ledger, *, policy=None, clock=time.time, jitter=random.random):
        self.path, self.ledger = Path(path), ledger
        self.policy, self.clock, self.jitter = policy or CircuitPolicy(), clock, jitter
        self.lock = threading.RLock()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # Broker singleton must be acquired before construction/recovery.
        with self._transaction() as state:
            binding = json.loads(json.dumps(asdict(self.policy)))
            if binding.get('recovery_trigger_policy') == 'legacy-v1': binding.pop('recovery_trigger_policy')
            if binding.get('queue_policy') == 'conservative-v1': binding.pop('queue_policy')
            if self.policy.version!='shared-network-circuit-v3':binding.pop('wait_on_new_unknown')
            if self.policy.version=='shared-network-circuit-v1':
                for name in ('window_seconds','window_timeouts','stop_on_new_unknown'):binding.pop(name)
            if not state:
                state.update(policy=binding, started=clock(), mode='closed', limit=self.policy.max_inflight,
                             failures=0, successes=0, cycles=0, generation=0, retry_at=0,
                             initial_held=str(ledger.snapshot()['held_usd']),
                             initial_row_count=len(ledger.snapshot()['rows']), active={}, dispatch={}, events=[])
                self._event(state,'created')
            elif state['policy'] != binding:
                raise ValueError('circuit_policy_changed_requires_new_version')
            elif state['active']:
                self._event(state,'restart_abandoned_requests', count=len(state['active']))
                state['active'] = {}
                self._cool(state,'broker_restart_unresolved')

    @contextmanager
    def _transaction(self):
        from benchmark_probe.context_api_broker import atomic
        with self.lock:
            fd=os.open(str(self.path)+'.lock',os.O_CREAT|os.O_RDWR,0o600)
            try:
                fcntl.flock(fd,fcntl.LOCK_EX)
                state=json.loads(self.path.read_text()) if self.path.exists() else {}
                yield state
                atomic(self.path,state)
            finally:
                os.close(fd)

    def _event(self,s,kind,**data):
        s['events'].append(dict(epoch=self.clock(),kind=kind,**data))

    def _review(self,s,reason):
        if s['mode']!='review':
            s.update(mode='review',reason=reason)
            self._event(s,'review',reason=reason)

    def _cool(self,s,reason):
        if s['mode']=='review':return
        s['cycles']+=1
        s['generation']+=1
        if s['cycles']>self.policy.max_recovery_cycles:
            self._review(s,'recovery_cycle_limit')
            return
        delay=self.policy.cooldowns[min(s['cycles']-1,len(self.policy.cooldowns)-1)]
        delay*=1+0.25*max(0.,min(1.,self.jitter()))
        s.update(mode='open',limit=1,failures=0,successes=0,retry_at=self.clock()+delay,reason=reason)
        self._event(s,'cooldown',reason=reason,retry_at=s['retry_at'])

    def _facts(self, s):
        if getattr(self.ledger, 'accounting_only', False) and getattr(self.ledger.shared, 'cache_reads', False):
            return self.ledger.recovery_facts(s['initial_row_count'])
        b = self.ledger.snapshot()
        return b, self.ledger.shared.snapshot()['reservations'], b['rows'][s['initial_row_count']:]

    def _guard(self,s, facts=None):
        b, shared, new_rows = facts if facts is not None else self._facts(s)
        accounting_only = getattr(self.ledger, 'accounting_only', False)
        if not accounting_only and (b.get('shared_frozen') or min(Decimal(b['available_usd']),Decimal(b['shared_available_usd']))<2):
            self._review(s,'budget_below_2USD_or_frozen')
        if not accounting_only and self.policy.stop_on_new_unknown and any(
            shared.get(row.get('reservation_id'),{}).get('status')=='unknown' for row in new_rows):
            self._review(s,'first_new_unknown_charge')
        exposure=sum((Decimal(shared.get(row.get('reservation_id'),row)['reserved_usd'])
                      for row in new_rows if row['status']!='denied'
                      and shared.get(row.get('reservation_id'),{}).get('status')!='settled'),Decimal(0))
        if not accounting_only and exposure >= Decimal(self.policy.max_unknown_usd):
            self._review(s,'new_unresolved_exposure_limit')
        if not getattr(self.policy, 'until_complete', False) and self.clock()-s['started']>=self.policy.lifetime_seconds:
            self._review(s,'run_lifetime_limit')
        if self.policy.wait_on_new_unknown and s['mode']!='review':
            unknown={row.get('reservation_id') for row in new_rows
                     if shared.get(row.get('reservation_id'),{}).get('status')=='unknown'}
            seen=set(s.get('unknown_cooldown_reservations',[]))
            fresh=unknown-seen
            if fresh:
                s['unknown_cooldown_reservations']=sorted(seen|fresh)
                self._event(s,'unknown_requests_quarantined',reservation_ids=sorted(fresh))
                # Coalesce failures already in flight; do not endlessly extend
                # an existing wait or restart it on status/admission polling.
                if s['mode']!='open':self._cool(s,'new_unknown_charge_wait')

    def snapshot(self):
        # Pure query: never releases a hold, changes a timer or admits requests.
        with self.lock:
            return self._summary(self._read_state())

    def _read_state(self):
        return json.loads(self.path.read_text())

    def _summary(self,s):
        return {k:deepcopy(s[k]) for k in ['mode','limit','retry_at','cycles','reason','started'] if k in s} | {'active':len(s['active'])}

    def _active_dispatch(self,s):
        return [(k,v) for k,v in s['dispatch'].items() if v['state']=='active']

    def dispatch_claim(self, slot_id, owner_id, lifetime=960):
        """Global episode lease; only one new episode probes a half-open circuit.

        Durable completed/expired leases are never admitted a second time. Queue
        owner locks prevent the same owner from executing a returned lease twice.
        """
        if (not isinstance(slot_id,str) or not slot_id or len(slot_id)>1024
            or not isinstance(owner_id,str) or not owner_id or len(owner_id)>200
            or type(lifetime) not in (int,float) or not 0<lifetime<=960):
            raise ValueError('invalid_dispatch_lease')
        with self._transaction() as s:
            self._guard(s)
            if s['mode'] in {'condition_wait','expired'}:
                return {'admitted':False,'reason':s['mode'],'retry_at':s['retry_at']}
            for key,lease in self._active_dispatch(s):
                if lease['state']=='active' and lease['expires']<=self.clock():
                    lease['state']='quarantined'
                    self._event(s,'expired_dispatch_quarantined',slot=key)
            if s['mode']=='review':return {'admitted':False,'reason':'review'}
            old=s['dispatch'].get(slot_id)
            if old:
                return {'admitted':old['state']=='active' and old['owner']==owner_id,
                        'reason':'existing_'+old['state']}
            if s['mode']=='review':return {'admitted':False,'reason':'review'}
            if s['mode']=='open':
                if self.clock()<s['retry_at'] or s['active'] or self._active_dispatch(s):
                    return {'admitted':False,'reason':'cooldown'}
                s.update(mode='half_open',limit=1,successes=0)
                self._event(s,'half_open')
            limit=8 if s['mode']=='closed' else s['limit']
            if len(self._active_dispatch(s))>=limit:
                return {'admitted':False,'reason':'dispatch_capacity'}
            s['dispatch'][slot_id]={'state':'active','owner':owner_id,'expires':self.clock()+lifetime}
            self._event(s,'dispatch_claim',slot=slot_id,owner=owner_id)
            return {'admitted':True,'reason':'new'}

    def dispatch_release(self,slot_id,owner_id):
        with self._transaction() as s:
            lease=s['dispatch'].get(slot_id)
            if not lease or lease['owner']!=owner_id:raise ValueError('dispatch_owner_mismatch')
            if lease['state']=='active':
                lease['state']='finished'
                self._event(s,'dispatch_release',slot=slot_id)
            return {'released':True}

    def dispatch_renew(self,slot_id,owner_id):
        """Renew an existing live owner's lease; never claim or revive a slot."""
        with self._transaction() as s:
            lease=s['dispatch'].get(slot_id)
            if (not lease or lease['owner']!=owner_id or lease['state']!='active'
                or lease['expires']<=self.clock()):
                raise ValueError('dispatch_renew_requires_live_owner')
            lease['expires']=self.clock()+960
            self._event(s,'dispatch_renew',slot=slot_id,owner=owner_id)
            return {'renewed':True,'expires':lease['expires']}

    def admit(self):
        with self._transaction() as s:
            self._guard(s)
            if s['mode'] in {'condition_wait','expired'}:
                return None,{'code':'broker_recovery_wait' if s['mode']=='condition_wait' else 'broker_recovery_expired',
                             'reason':s['reason'],'retry_at':s['retry_at']}
            if s['mode']=='review':
                return None,{'code':'broker_recovery_review','reason':s['reason']}
            if s['mode']=='open':
                if self.clock()<s['retry_at'] or s['active']:
                    return None,{'code':'broker_recovery_wait','retry_at':s['retry_at']}
                s.update(mode='half_open',limit=1,successes=0)
                self._event(s,'half_open')
            if len(s['active'])>=s['limit']:
                return None,{'code':'broker_recovery_wait','retry_at':self.clock()+1}
            ticket=uuid.uuid4().hex
            s['active'][ticket]=s['generation']
            return ticket,None

    def complete(self,ticket,*,ok,code=None,status_code=None):
        transient=code in {'timeout','connection_not_sent'} or (
            code=='response_or_transport_error' and status_code is None) or (
            code=='provider_error' and status_code in {429,503,529})
        with self._transaction() as s:
            generation=s['active'].pop(ticket,None)
            if generation is None:
                raise ValueError('unknown_circuit_ticket')
            if self.policy.version=='shared-network-circuit-v3':
                window=[t for t in s.get('timeout_window',[]) if self.clock()-t<=self.policy.window_seconds]
                if not ok and code=='timeout':window.append(self.clock())
                s['timeout_window']=window
            self._guard(s)
            if s['mode']=='review':return
            if code=='broker_deadline_before_send':return
            if self.policy.wait_on_new_unknown and code in {'historical_unknown_payload_quarantined','unknown_payload_quarantined'}:
                self._event(s,'quarantined_payload_not_sent',code=code)
                return
            if not ok and not transient:
                self._review(s,'non_transient:'+str(code));return
            if generation!=s['generation']:return  # Older in-flight success cannot undo a pause.
            window=s.get('timeout_window',[])
            if self.policy.version=='shared-network-circuit-v2':
                window=[t for t in window if self.clock()-t<=self.policy.window_seconds]
                if not ok and code=='timeout':window.append(self.clock())
                s['timeout_window']=window
            if ok:
                s['failures']=0
                if s['mode']=='half_open':
                    s['successes']+=1
                    if s['successes']>=self.policy.successes_per_step:
                        s['limit']=min(self.policy.max_inflight,s['limit']*2)
                        s['successes']=0
                        if s['limit']==self.policy.max_inflight:s['mode']='closed'
                        self._event(s,'ramp',limit=s['limit'],mode=s['mode'])
            else:
                s['failures']+=1
                if (s['mode']=='half_open' or s['failures']>=self.policy.failure_threshold
                    or (self.policy.version in {'shared-network-circuit-v2','shared-network-circuit-v3'} and len(window)>=self.policy.window_timeouts)):
                    reason='rolling_timeout_window' if len(window)>=self.policy.window_timeouts else code
                    self._cool(s,reason)
