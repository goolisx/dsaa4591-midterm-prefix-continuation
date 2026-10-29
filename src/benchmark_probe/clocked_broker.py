"""Opt-in immutable active-budget requests; durable asynchronous result lookup.

This protocol never replays a submitted request. Admission waits have explicit
server clock evidence. Uncertain transport/normal inference stays on the clock.
Legacy request files and the shared ledgers remain owned by the same engine.
"""
from copy import deepcopy
from contextlib import nullcontext
import hashlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
import urllib.parse

from benchmark_probe.on_demand import digest
from benchmark_probe.task_clock import TaskClock, POLICY
from benchmark_probe.broker_client import BrokerError, read_token, public_snapshot_hash, _NoRedirect

PROTOCOL = 'context-api-broker-active-clock-v1'


def enable(engine, *, set_task_clock=None, result_notifications=False, submit_wait_seconds=0.):
    if not 0<=submit_wait_seconds<=2 or (submit_wait_seconds and not result_notifications):
        raise ValueError('invalid_submit_wait')
    engine.clocked_live = {}
    engine.clocked_lock = threading.RLock()
    engine.set_task_clock = set_task_clock
    engine.result_notifications = result_notifications
    engine.submit_wait_seconds = submit_wait_seconds
    if result_notifications:
        from collections import OrderedDict
        engine.clocked_cache=OrderedDict()
        engine.clocked_events={}
        engine.clocked_created=threading.Condition(engine.clocked_lock)


def _path(engine, value):
    return engine.path/(digest(value['run_id']+'|'+value['request_id'])+'.json')


def lookup(engine, query, *, keepalive=False):
    # Atomic replace makes reads independent of admission, recovery and ledger
    # locks. A saved result must not wait for recovery.complete to return.
    if set(query) != {'run_id','request_id','request_sha256'}:
        raise ValueError('invalid_clocked_lookup')
    import re
    if any(not isinstance(query[k],str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,200}',query[k]) for k in ('run_id','request_id')):
        raise ValueError('invalid_clocked_identity')
    path = _path(engine,query)
    row=None
    if getattr(engine,'result_notifications',False):
        with engine.clocked_lock: row=engine.clocked_cache.get(str(path))
    if row is None:
        if not path.exists(): return dict(ok=False,error=dict(code='broker_request_not_found',charge_unknown=True))
        row = json.loads(path.read_text())
    if row['request_sha256'] != query['request_sha256']:
        return dict(ok=False,error=dict(code='broker_request_id_payload_conflict'))
    if row.get('result') is not None: return deepcopy(row['result'])
    live = engine.clocked_live.get(str(path))
    if live is None:
        return dict(ok=False,error=dict(code='broker_request_unresolved_no_resend',charge_unknown=True))
    if keepalive: live.last_poll=time.monotonic()
    return dict(ok=False,error=dict(code='broker_request_pending',charge_unknown=row['status']=='sent'),
                task_clock=live.snapshot(),request_id=query['request_id'])


def wait_result(engine,query,timeout=2.):
    """Read-only wait; never creates a request or resends inference."""
    if not getattr(engine,'result_notifications',False): return lookup(engine,query,keepalive=True)
    with engine.clocked_created:
        result=lookup(engine,query,keepalive=True)
        code=result.get('error',{}).get('code')
        if code not in {'broker_request_pending','broker_request_not_found'}: return result
        event=engine.clocked_events.get(str(_path(engine,query)))
        if event is None:
            engine.clocked_created.wait(timeout)
            return lookup(engine,query,keepalive=True)
    event.wait(timeout)
    return lookup(engine,query,keepalive=True)


def _cache_persisted(engine,path,row):
    if not getattr(engine,'result_notifications',False):return
    with engine.clocked_created:
        # No mutable envelope in the cache. Only publish AFTER atomic persistence.
        engine.clocked_cache[str(path)]={k:row[k] for k in ('request_sha256','status','result') if k in row}
        engine.clocked_cache.move_to_end(str(path))
        if row.get('result') is not None:
            event=engine.clocked_events.get(str(path))
            if event:event.set()
        while len(engine.clocked_cache)>128:
            candidate=next((k for k,v in engine.clocked_cache.items() if v.get('result') is not None),None)
            if candidate is None:break
            engine.clocked_cache.pop(candidate);engine.clocked_events.pop(candidate,None)
        engine.clocked_created.notify_all()


def submit(engine, envelope):
    from benchmark_probe.context_api_broker import atomic
    submit_start=time.monotonic()
    if not hasattr(engine,'clocked_live'): raise ValueError('clocked_broker_not_enabled')
    expected={'protocol','kind','run_id','request_id','stage','payload_hash','public_snapshot_sha256',
              'request','task_budget_seconds','global_deadline_epoch','clock_policy'}
    if set(envelope)!=expected or envelope['protocol']!=PROTOCOL or envelope['clock_policy']!=POLICY:
        raise ValueError('invalid_clocked_envelope')
    budget=envelope['task_budget_seconds'];global_end=envelope['global_deadline_epoch']
    if type(budget) not in (int,float) or not math.isfinite(budget) or not 0<budget<=600:
        raise ValueError('invalid_clocked_budget')
    if global_end is not None and (type(global_end) not in (int,float) or not math.isfinite(global_end)):
        raise ValueError('invalid_global_deadline')
    legacy={k:v for k,v in envelope.items() if k not in {'task_budget_seconds','global_deadline_epoch','clock_policy'}}
    legacy.update(protocol='context-api-broker-v1',deadline_epoch=engine.clock()+budget)
    engine._validate(legacy)  # Same payload/source/identity validation, zero API.
    validated=time.monotonic()
    path=_path(engine,envelope)
    query={k:envelope[k] for k in ('run_id','request_id')};query['request_sha256']=digest(envelope)
    with engine.clocked_lock:
        if path.exists(): return lookup(engine,query)
        if len(engine.clocked_live)>=64:
            return dict(ok=False,error=dict(code='clocked_pending_capacity',charge_unknown=False))
        row=dict(envelope=deepcopy(envelope),request_sha256=digest(envelope),status='admission',
                 created_unix_s=engine.clock(),clock_policy=POLICY)
        atomic(path,row)
        row['broker_timing']={'submit_validation_seconds':validated-submit_start,
                              'submit_persistence_seconds':time.monotonic()-validated}
        clock=TaskClock(budget)
        clock.last_poll=time.monotonic()
        engine.clocked_live[str(path)]=clock
        if engine.result_notifications:
            engine.clocked_events[str(path)]=threading.Event()
            _cache_persisted(engine,path,row)
        threading.Thread(target=_execute,args=(engine,path,row,clock),daemon=True).start()
    return (wait_result(engine,query,engine.submit_wait_seconds) if engine.submit_wait_seconds
            else lookup(engine,query))


def _execute(engine,path,row,clock):
    from benchmark_probe.context_api_broker import atomic
    from benchmark_probe.wait_all_recovery import fault_metadata
    from fyp_pilot.transport import TransportError
    env=row['envelope'];identity=env['run_id']+'|'+env['request_id']
    acquired=False;ticket=None;success=False;error_code=None;status_code=None
    admission_checks=0;admission_control_seconds=0.
    notifier=getattr(engine,'admission_notifier',None)
    directed=getattr(engine,'directed_admission',None)
    wake_timing=dict(notifications=0,resource_ready_scheduling_seconds=0.)
    try:
        if directed:
            ticket,details=directed.acquire(env,clock)
            acquired=True
            admission_checks=details['checks'];admission_control_seconds=details['control_seconds']
            wake_timing={k:v for k,v in details.items() if k not in {'checks','control_seconds'}}
        while not directed:
            with notifier.condition if notifier else nullcontext():
                if time.monotonic()-clock.last_poll>30:
                    raise TransportError('clocked_request_abandoned_before_send')
                if env['global_deadline_epoch'] is not None and engine.clock()>=env['global_deadline_epoch']:
                    raise TransportError('broker_recovery_expired')
                if clock.remaining()<=0: raise TransportError('broker_deadline_before_send')
                if engine.recovery_fault: raise TransportError('broker_recovery_review')
                acquired=engine.inflight.acquire(blocking=False)
                denied=None
                if acquired and engine.recovery is not None:
                    check_start=time.monotonic()
                    ticket,denied=engine.recovery.admit()
                    admission_control_seconds+=time.monotonic()-check_start;admission_checks+=1
                    if denied:
                        engine.inflight.release();acquired=False
                        if denied.get('code') in {'broker_recovery_expired','broker_recovery_review'}:
                            raise TransportError(denied['code'])
                if acquired: break
                reason='recovery_admission' if denied else 'capacity_queue'
                # Only an explicit refusal/capacity failure can enter an excluded
                # interval. Unknown sends and normal model work never enter here.
                with clock.wait(identity+':admission',reason) as finish_wait:
                    row.update(wait_reason=reason,wait_started_unix_s=engine.clock())
                    atomic(path,row)
                    if notifier:
                        wake=notifier.wait(finish_wait,reason)
                        wake_timing['notifications']+=int(wake['notified'])
                        wake_timing['resource_ready_scheduling_seconds']+=wake['resource_ready_scheduling_seconds']
                    else: time.sleep(1.)
                row.update(task_clock=clock.snapshot());row.pop('wait_started_unix_s',None)
        remaining=clock.remaining()
        if time.monotonic()-clock.last_poll>30:
            raise TransportError('clocked_request_abandoned_before_send')
        if remaining<=.5: raise TransportError('broker_deadline_before_send')
        row.update(status='sent',sent_unix_s=engine.clock(),task_clock=clock.snapshot(),
                   admission_timing=dict(control_seconds=admission_control_seconds,checks=admission_checks,**wake_timing))
        before_sent=time.monotonic();atomic(path,row)
        row.setdefault('broker_timing',{})['sent_persistence_seconds']=time.monotonic()-before_sent
        _cache_persisted(engine,path,row)
        if engine.set_timeout: engine.set_timeout(min(120.,remaining-.5))
        # The immutable envelope binds an active budget. This real-time request
        # cap remains 90s even when explicit refusal backoff is excluded.
        wall_end=min(engine.clock()+90.,env['global_deadline_epoch'] or float('inf'))
        if engine.set_deadline: engine.set_deadline(wall_end)
        if engine.set_task_clock: engine.set_task_clock(clock)
        callback_start=time.monotonic()
        with engine.ledger.request_scope(env['stage'],identity):
            response=engine.callbacks[env['kind']](deepcopy(env['request']))
        row['broker_timing']['callback_seconds']=time.monotonic()-callback_start
        success=True
        result=dict(ok=True,response=response,receipt=dict(run_id=env['run_id'],request_id=env['request_id'],
            payload_hash=env['payload_hash'],public_snapshot_sha256=env['public_snapshot_sha256'],
            queue_seconds=row['sent_unix_s']-row['created_unix_s'],
            admission_timing=row['admission_timing'],
            provider_and_bridge_elapsed_seconds=engine.clock()-row['sent_unix_s']),task_clock=clock.snapshot())
        row.update(status='done',completed_unix_s=engine.clock(),result=result,task_clock=clock.snapshot())
        atomic(path,row)
        _cache_persisted(engine,path,row)
    except Exception as exc:
        error_code=getattr(exc,'code','broker_callback_failed');status_code=getattr(exc,'status_code',None)
        error=dict(code=error_code,**fault_metadata(exc),usage=getattr(exc,'usage',{}) or {},
            cost_usd=getattr(exc,'cost_usd',None),reservation_id=getattr(exc,'reservation_id',None),
            recovery_attempt_ids=getattr(exc,'recovery_attempt_ids',[]),
            unresolved_prior_reservation_ids=getattr(exc,'unresolved_prior_reservation_ids',[]))
        row.update(status='unknown' if error['charge_unknown'] else 'done',completed_unix_s=engine.clock(),
            result=dict(ok=False,error=error,task_clock=clock.snapshot()),task_clock=clock.snapshot())
        atomic(path,row)
        _cache_persisted(engine,path,row)
    finally:
        if engine.set_task_clock: engine.set_task_clock(None)
        # Results above are now queryable without waiting on this bookkeeping.
        if directed and acquired:
            directed.release(ticket,ok=success,code=error_code,status_code=status_code)
        elif ticket: engine._complete_recovery(ticket,ok=success,code=error_code,status_code=status_code)
        if acquired and not directed:
            engine.inflight.release()
            if notifier: notifier.released()
        engine.clocked_live.pop(str(path),None)


def make_callback(url,token_path,run_id,kind,task_clock,*,stage='pilot',global_deadline_epoch=None,
                  record=None,opener=None,sleep=time.sleep,monotonic=time.monotonic):
    parsed=urllib.parse.urlparse(url)
    if (parsed.scheme!='http' or parsed.hostname not in {'127.0.0.1','localhost'} or
        parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('broker_requires_loopback_http_url')
    token=read_token(token_path)
    send=opener or urllib.request.build_opener(urllib.request.ProxyHandler({}),_NoRedirect()).open
    count=0
    def exchange(path,body):
        req=urllib.request.Request(url.rstrip('/')+path,data=json.dumps(body,ensure_ascii=False).encode(),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},method='POST')
        try:
            with send(req,timeout=5.) as res:return json.loads(res.read(16*1024*1024+1))
        except urllib.error.HTTPError as exc:return json.loads(exc.read(1024*1024))
    def call(request):
        nonlocal count
        count+=1;start=monotonic();budget=task_clock.remaining()
        if budget<=0:raise BrokerError('broker_client_deadline')
        ph=request['payload_hash'];index=request.get('call_index',count)
        index=index if type(index) is int else count
        rid=kind+':'+str(index)+':'+hashlib.sha256(ph.encode()).hexdigest()[:20]
        env=dict(protocol=PROTOCOL,kind=kind,run_id=run_id,request_id=rid,stage=stage,
            payload_hash=ph,public_snapshot_sha256=public_snapshot_hash(request,kind),request=deepcopy(request),
            task_budget_seconds=budget,global_deadline_epoch=global_deadline_epoch,clock_policy=POLICY)
        query=dict(run_id=run_id,request_id=rid,request_sha256=digest(env))
        identity=run_id+'|'+rid
        if record:record('clocked_request_submitted',dict(identity=identity,envelope_sha256=digest(env),task_budget_seconds=budget))
        notifications=False
        try:
            result=exchange('/clocked/submit',env)
            notifications=bool(result.pop('_result_notifications',False))
        except (OSError,ValueError):result=None
        while True:
            if result is not None:
                proof=result.get('task_clock')
                if proof:
                    if proof.get('policy')!=POLICY or proof.get('budget_seconds')!=budget:
                        raise BrokerError('broker_clock_receipt_mismatch',charge_unknown=True)
                    task_clock.credit(identity,proof['jev_infrastructure_wait_seconds'],observed_wall_seconds=monotonic()-start)
                    if record:record('clocked_request_observed',dict(identity=identity,task_clock=proof,error=result.get('error',{}).get('code')))
                if result.get('ok'):break
                code=result.get('error',{}).get('code')
                # A timed-out submit may still be queued or being validated on
                # the broker. An absent durable row is not proof that the
                # original submit was rejected. Keep querying that identity;
                # never submit again and never exclude this unproven delay
                # from the task clock. The ordinary task deadline bounds it.
                if code not in ('broker_request_pending','broker_request_not_found'):
                    error=result.get('error',{})
                    allowed={k:error[k] for k in ('usage','cost_usd','charge_unknown','reservation_id','timed_out',
                        'recovery_attempt_ids','unresolved_prior_reservation_ids','status_code') if k in error}
                    raise BrokerError(code or 'invalid_broker_response',**allowed)
            if global_deadline_epoch is not None and time.time()>=global_deadline_epoch:
                raise BrokerError('broker_recovery_expired',charge_unknown=True)
            if task_clock.remaining()<=0:raise BrokerError('broker_client_deadline',charge_unknown=True)
            if not notifications:sleep(.2)
            try:
                result=exchange('/clocked/wait' if notifications else '/clocked/poll',query)
                notifications=bool(result.pop('_result_notifications',notifications))
            except (OSError,ValueError):result=None  # Lookup only, never resend.
        receipt=result.get('receipt',{})
        if any(receipt.get(k)!=env[k] for k in ('run_id','request_id','payload_hash','public_snapshot_sha256')):
            raise BrokerError('broker_receipt_mismatch',charge_unknown=True)
        response=deepcopy(result['response']);response['_broker_receipt']=deepcopy(receipt)
        response['_task_clock']=deepcopy(result['task_clock'])
        return response
    return call
