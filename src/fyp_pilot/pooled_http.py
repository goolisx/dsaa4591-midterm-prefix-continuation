"""Bounded reusable, owned HTTP processes with a hard per-exchange deadline."""
import base64
import hashlib
import json
import os
import queue
import selectors
import subprocess
import sys
import threading
import time
import uuid
from fyp_pilot.deadline_http import DeadlineHTTPError


class HTTPProcessPool:
    def __init__(self, size=8, *, backend='stdlib'):
        if type(size) is not int or not 1<=size<=8: raise ValueError('invalid_pool_size')
        if backend not in {'stdlib','httpx-h2','aiohttp-h1'}:raise ValueError('invalid_http_backend')
        self.backend=backend
        self.idle = queue.LifoQueue(size)
        for _ in range(size): self.idle.put(None)
        self.children, self.lock, self.closed = set(), threading.Lock(), False
        # Linux PDEATHSIG is tied to the *creating thread*. Request threads
        # finish after an exchange; a persistent owner must create workers.
        self.spawn_jobs = queue.Queue()
        self.owner = threading.Thread(target=self._own_children,daemon=True,name='http-pool-owner')
        self.owner.start()

    def _create_worker(self):
        env = {k:v for k,v in os.environ.items() if not any(s in k.upper()
               for s in ('API_KEY', 'TOKEN', 'PASSWORD', 'SECRET'))}
        env['FYP_HTTP_PARENT_PID'] = str(os.getpid())
        module={'stdlib':'fyp_pilot.pooled_http_worker','httpx-h2':'fyp_pilot.pooled_httpx_worker',
                'aiohttp-h1':'fyp_pilot.pooled_aiohttp_worker'}[self.backend]
        child = subprocess.Popen([sys.executable, '-m', module],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, bufsize=0)
        os.set_blocking(child.stdin.fileno(), False)
        os.set_blocking(child.stdout.fileno(), False)
        with self.lock: self.children.add(child)
        return child

    def _own_children(self):
        while True:
            job=self.spawn_jobs.get()
            if job is None:return
            child=None
            try:
                child=self._create_worker()
                with self.lock:
                    cancelled=job['cancelled']
                    if not cancelled:job['child']=child
                if cancelled:self._reap(child)
            except BaseException as exc:job['error']=exc
            finally:job['done'].set()

    def _spawn(self,deadline):
        job=dict(done=threading.Event(),cancelled=False)
        with self.lock:
            if self.closed:raise RuntimeError('http_pool_closed')
            self.spawn_jobs.put(job)
        if not job['done'].wait(max(0,deadline-time.monotonic())):
            with self.lock:job['cancelled']=True;child=job.get('child')
            if child:self._reap(child)
            raise TimeoutError('http_pool_spawn_deadline')
        if 'error' in job:raise job['error']
        return job['child']

    def _reap(self, child):
        if child is None: return
        if child.poll() is None: child.kill()
        child.wait()
        child.stdin.close(); child.stdout.close()
        with self.lock: self.children.discard(child)

    def close(self):
        with self.lock:
            self.closed = True
            self.spawn_jobs.put(None)
        self.owner.join()
        with self.lock:
            children = list(self.children)
        for child in children: self._reap(child)

    def exchange(self, request, *, deadline, operation_timeout, max_bytes, redact,
                 connect_timeout=10, json_document_grace_s=0, https_proxy=None):
        start = time.monotonic()
        if self.closed: raise RuntimeError('http_pool_closed')
        child = None; checked_out = False; reusable = False
        events, chunks, headers = [], [], {}
        status = error = None
        complete = initialized = sent = killed = False
        input_bytes_sent=0
        document_deadline=None
        exchange_id = uuid.uuid4().hex
        spec = dict(exchange_id=exchange_id, url=request.full_url,
            body=base64.b64encode(request.data or b'').decode(), method=request.get_method(),
            headers=dict(request.header_items()), operation_timeout_s=min(operation_timeout, max(0, deadline-start)),
            connect_timeout_s=connect_timeout, max_response_bytes=max_bytes,
            json_document_grace_s=json_document_grace_s)
        if https_proxy is not None:
            if self.backend != 'stdlib':
                raise ValueError('CONNECT proxy requires the verified stdlib worker')
            spec['https_proxy'] = https_proxy
        def remaining():
            left = min(deadline,document_deadline or deadline)-time.monotonic()
            if left<=0: raise TimeoutError('http_pool_exchange_deadline')
            return left
        try:
            try: child = self.idle.get(timeout=remaining())
            except queue.Empty: raise TimeoutError('http_pool_checkout_deadline') from None
            checked_out = True
            if child is not None and child.poll() is not None:
                self._reap(child); child = None
            if child is None: child = self._spawn(deadline)
            write_buffer = memoryview((json.dumps(spec)+'\n').encode())
            read_buffer = b''
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                selector.register(child.stdin, selectors.EVENT_WRITE)
                while not complete and error is None:
                    for key, _ in selector.select(remaining()):
                        if key.fileobj is child.stdin:
                            count = os.write(child.stdin.fileno(), write_buffer)
                            input_bytes_sent+=count
                            write_buffer = write_buffer[count:]
                            if not write_buffer: selector.unregister(child.stdin)
                            continue
                        data = os.read(child.stdout.fileno(), 65536)
                        if not data: raise EOFError('http_pool_worker_eof')
                        read_buffer += data
                        while b'\n' in read_buffer:
                            line, read_buffer = read_buffer.split(b'\n', 1)
                            event = json.loads(line)
                            if event.get('exchange_id')!=exchange_id:
                                raise ValueError('http_pool_response_identity_mismatch')
                            kind = event.get('kind')
                            if kind=='body':
                                chunk = base64.b64decode(event['data']); chunks.append(chunk)
                                events.append({k:v for k,v in event.items() if k!='data'} |
                                              dict(kind='body_progress', bytes=len(chunk)))
                            else: events.append(event)
                            if kind=='initialized': initialized=True
                            if kind=='application_send_started': sent=True
                            if kind=='headers': status, headers=event['status'], event['headers']
                            if kind=='json_document_candidate' and self.backend=='httpx-h2' and json_document_grace_s>0:
                                document_deadline=time.monotonic()+json_document_grace_s
                            if kind=='error': error=event
                            if kind=='complete': complete=True
                        if read_buffer and (complete or error):
                            raise ValueError('http_pool_trailing_ipc_data')
            reusable = complete and error is None
        except TimeoutError:
            killed = True
        except Exception as exc:
            error = dict(timed_out=False, diagnostics=dict(permanent_connection_error=False,
                exception_chain=[dict(type=type(exc).__name__, message='owned_http_pool_ipc_failure', frames=[])]))
        except BaseException:
            self._reap(child); child=None
            raise
        finally:
            pid = child.pid if child else None
            if not reusable:
                self._reap(child)
            if checked_out: self.idle.put(child if reusable else None)
        raw = b''.join(chunks)
        evidence = dict(version='pooled-deadline-http-v1',
            http_backend=self.backend,http_version=next((x.get('http_version') for x in events if x.get('kind')=='connection' and x.get('http_version')),None),
            document_completion_deadline_monotonic=document_deadline,
            phase=next((x['phase'] for x in reversed(events) if x.get('kind')=='phase'), 'initializing'),
            send_state='not_sent' if (initialized and not sent) or input_bytes_sent==0 else 'possibly_sent',
            elapsed_seconds=time.monotonic()-start, status_code=status, deadline_exceeded=killed,
            deadline_monotonic=deadline, operation_timeout_s=spec['operation_timeout_s'],
            connect_timeout_s=connect_timeout, process_reaped=not reusable, worker_pid=pid,
            child_returncode=child.returncode if child else None, events=events,
            connection_reused=any(x.get('kind')=='connection' and x.get('reused') for x in events),
            received_body_bytes=len(raw), received_body_sha256=hashlib.sha256(raw).hexdigest(),
            partial_body_text=raw[:65536].decode('utf-8', errors='replace'),
            partial_body_truncated=len(raw)>65536, body_chunks=len(chunks),
            last_body_data_monotonic=next((x['monotonic_s'] for x in reversed(events)
                                          if x['kind']=='body_progress'), None),
            exception_chain=error['diagnostics']['exception_chain'] if error else [])
        if error: evidence['permanent_connection_error']=error['diagnostics']['permanent_connection_error']
        if killed: evidence['exception_chain'].append(dict(type='TimeoutError',
            message='strict_total_deadline_cancelled_owned_http_process', frames=[]))
        evidence, headers = redact(evidence), redact(headers)
        if not reusable:
            raise DeadlineHTTPError(evidence, timed_out=killed or bool(error and error['timed_out']),
                                    status=status, headers=headers, raw=raw)
        evidence.pop('partial_body_text'); evidence.pop('partial_body_truncated')
        return status, headers, raw, evidence
