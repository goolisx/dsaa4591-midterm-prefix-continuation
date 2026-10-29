"""A task budget excludes only identified, measured infrastructure waits.

Wall time and inference timings always remain real monotonic time. Credits are
cumulative per request, so repeated lookup receipts cannot grant time twice.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import threading
import time

POLICY = 'exclude-verified-jev-infra-v1'


class TaskClock:
    def __init__(self, seconds=600, *, monotonic=time.monotonic, record=None):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('invalid_task_budget')
        self.limit, self.now, self.record = float(seconds), monotonic, record
        self.started = monotonic()
        self.lock = threading.RLock()
        self.credits, self.intervals, self.open_waits = {}, [], {}

    def _excluded(self, now):
        intervals = self.intervals + [(v, now) for v in self.open_waits.values()]
        end, total = self.started, 0.
        for a, b in sorted(intervals):
            total += max(0., b-max(a, end)); end = max(end, b)
        return total + sum(self.credits.values())

    def snapshot(self):
        with self.lock:
            wall = self.now()-self.started
            excluded = self._excluded(self.now())
            return dict(policy=POLICY, budget_seconds=self.limit,
                wall_elapsed_seconds=wall, jev_infrastructure_wait_seconds=excluded,
                task_budget_elapsed_seconds=max(0., wall-excluded),
                remaining_seconds=max(0., self.limit-wall+excluded),
                open_waits=sorted(self.open_waits))

    def remaining(self): return self.snapshot()['remaining_seconds']

    def credit(self, identity, cumulative_seconds, *, observed_wall_seconds):
        if (not isinstance(identity, str) or not identity or
            type(cumulative_seconds) not in (int, float) or not math.isfinite(cumulative_seconds)
            or cumulative_seconds < 0 or cumulative_seconds > observed_wall_seconds+.05):
            raise ValueError('unverified_infrastructure_credit')
        with self.lock:
            prior = self.credits.get(identity, 0.)
            if cumulative_seconds+.001 < prior:
                raise ValueError('infrastructure_credit_regressed')
            self.credits[identity] = max(prior, cumulative_seconds)
        if self.record and cumulative_seconds > prior:
            self.record('task_clock_credit', dict(identity=identity, cumulative_seconds=cumulative_seconds,
                credited_seconds=cumulative_seconds-prior, **self.snapshot()))

    @contextmanager
    def wait(self, identity, reason):
        if reason not in {'recovery_admission', 'capacity_queue', 'explicit_refusal_backoff'}:
            raise ValueError('unverified_wait_reason')
        with self.lock:
            if identity in self.open_waits: raise ValueError('duplicate_wait_identity')
            self.open_waits[identity] = self.now()
        if self.record: self.record('infrastructure_wait_started',dict(identity=identity,reason=reason))
        def finish(at=None):
            with self.lock:
                if identity not in self.open_waits: return
                start = self.open_waits[identity]
                end = self.now() if at is None else at
                if not start <= end <= self.now(): raise ValueError('invalid_wait_end')
                self.open_waits.pop(identity)
                self.intervals.append((start,end))
            if self.record: self.record('infrastructure_wait_ended',dict(identity=identity,reason=reason,seconds=end-start))
        try: yield finish
        finally:
            finish()


class ClockHeartbeat:
    """Separate liveness from useful-task time; never extends the task budget."""
    def __init__(self, output, clock, interval=1.):
        self.path, self.clock, self.interval = Path(output)/'task-clock.json', clock, interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def write(self):
        from benchmark_probe.context_api_broker import atomic
        import os
        atomic(self.path,dict(self.clock.snapshot(),pid=os.getpid(),heartbeat_epoch=time.time()))

    def _run(self):
        while not self.stop.wait(self.interval): self.write()

    def __enter__(self): self.write(); self.thread.start(); return self
    def __exit__(self, *_): self.stop.set(); self.thread.join(); self.write()
