"""Strict monotonic I/O deadline via a fresh, owned HTTP child process.

No background thread survives a timeout; killing/reaping closes its sockets.
It does not assert that the remote provider stopped processing or charging.
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time


class DeadlineHTTPError(Exception):
    def __init__(self,evidence,*,timed_out,status,headers,raw=b''):
        super().__init__('deadline_http_exchange_failed')
        self.evidence,self.timed_out,self.status,self.headers=evidence,timed_out,status,headers
        self.raw=raw  # Private in-memory bytes; persisted diagnostics remain redacted/bounded.


def exchange(request,*,deadline,operation_timeout,max_bytes,redact,connect_timeout=10,json_document_grace_s=0):
    start=time.monotonic()
    if start>=deadline:
        raise DeadlineHTTPError({'version':'deadline-http-v1','phase':'before_send',
            'send_state':'not_sent','exception_chain':[],'deadline_exceeded':True,
            'process_reaped':True,'elapsed_seconds':0},timed_out=True,status=None,headers={})
    spec=dict(url=request.full_url,body=base64.b64encode(request.data or b'').decode(),method=request.get_method(),
              headers=dict(request.header_items()),operation_timeout_s=min(operation_timeout,deadline-start),
              connect_timeout_s=connect_timeout,max_response_bytes=max_bytes,json_document_grace_s=json_document_grace_s)
    # Keys travel through a pipe, never argv. Remove inherited credential envs.
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY','TOKEN','PASSWORD','SECRET'))}
    env['FYP_HTTP_PARENT_PID']=str(os.getpid())
    child=subprocess.Popen([sys.executable,'-m','fyp_pilot.deadline_http_worker'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    killed=False
    try:
        stdout,stderr=child.communicate(json.dumps(spec).encode(),timeout=max(0,deadline-time.monotonic()))
    except subprocess.TimeoutExpired:
        killed=True;child.kill();stdout,stderr=child.communicate()
    except BaseException:
        child.kill();child.communicate();raise
    elapsed=time.monotonic()-start
    events=[];chunks=[];status=None;headers={};error=None;complete=False;initialized=False;sent=False
    for line in stdout.splitlines():
        try:event=json.loads(line)
        except (ValueError,UnicodeError):continue
        kind=event.get('kind')
        if kind=='body':
            chunk=base64.b64decode(event['data']);chunks.append(chunk)
            events.append({k:v for k,v in event.items() if k!='data'} | {'kind':'body_progress','bytes':len(chunk)})
        else:events.append(event)
        if kind=='initialized':initialized=True
        if kind=='application_send_started':sent=True
        if kind=='headers':status=event['status'];headers=event['headers']
        if kind=='error':error=event
        if kind=='complete':complete=True
    raw=b''.join(chunks)
    phase=next((x['phase'] for x in reversed(events) if x.get('kind')=='phase'),'initializing')
    evidence=dict(version='deadline-http-v1',phase=phase,
        send_state='not_sent' if initialized and not sent else 'possibly_sent',
        elapsed_seconds=elapsed,status_code=status,deadline_exceeded=killed,
        deadline_monotonic=deadline,operation_timeout_s=spec['operation_timeout_s'],
        connect_timeout_s=connect_timeout,process_reaped=child.poll() is not None,
        child_returncode=child.returncode,events=events,
        received_body_bytes=len(raw),received_body_sha256=hashlib.sha256(raw).hexdigest(),
        partial_body_text=raw[:65536].decode('utf-8',errors='replace'),
        partial_body_truncated=len(raw)>65536,body_chunks=len(chunks),
        last_body_data_monotonic=next((x['monotonic_s'] for x in reversed(events) if x['kind']=='body_progress'),None),
        exception_chain=error['diagnostics']['exception_chain'] if error else [])
    if error:
        evidence['permanent_connection_error']=error['diagnostics']['permanent_connection_error']
    if killed:
        evidence['exception_chain'].append({'type':'TimeoutError','message':'strict_total_deadline_cancelled_owned_http_process','frames':[]})
    # Worker failures are not dumped verbatim: stderr could contain user data.
    evidence['worker_stderr_sha256']=hashlib.sha256(stderr).hexdigest() if stderr else None
    evidence=redact(evidence);headers=redact(headers)
    if killed or error or not complete or child.returncode:
        raise DeadlineHTTPError(evidence,timed_out=killed or bool(error and error['timed_out']),status=status,headers=headers,raw=raw)
    # Successful raw responses already live in the private bridge record.
    evidence.pop('partial_body_text');evidence.pop('partial_body_truncated')
    return status,headers,raw,evidence
