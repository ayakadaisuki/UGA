"""Bounded latest-only async perception/decision worker for follow runs.

The worker is provider-agnostic: it receives the current captured sample and
runs UGA's Qwen decision callback only. It never imports or starts Lumine2.
"""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from threading import Condition, Thread, current_thread
from time import monotonic
from typing import Callable, Any


@dataclass(frozen=True)
class PerceptionKey:
    window: str
    segment: str
    frame_id: str
    epoch: int


@dataclass(frozen=True)
class PerceptionTicket:
    key: PerceptionKey
    future: Future
    submitted_at: float


class FollowAsyncError(RuntimeError):
    pass


class FollowAsync:
    """One active job and at most one replaceable pending job."""

    def __init__(self, *, clock: Callable[[], float] = monotonic):
        self.clock = clock
        self._condition = Condition()
        self._pending: tuple[PerceptionTicket, Callable[[], Any]] | None = None
        self._active: PerceptionTicket | None = None
        self._closed = False
        self._epoch = 0
        self._worker = Thread(target=self._run, name="uga-follow-perception", daemon=True)
        self.metrics = {"submitted": 0, "completed": 0, "queue_replaced": 0,
                        "invalidated": 0, "stale_results": 0,
                        "worker_ms": [], "queue_wait_ms": [], "jobs": []}
        self._worker.start()

    @property
    def epoch(self) -> int:
        with self._condition:
            return self._epoch

    def submit(self, *, window: str, segment: str, frame_id: str,
               work: Callable[[], Any]) -> PerceptionTicket:
        if not all(isinstance(v, str) and v for v in (window, segment, frame_id)):
            raise ValueError("window, segment, and frame_id must be nonempty")
        with self._condition:
            if self._closed:
                raise FollowAsyncError("pipeline_closed")
            key = PerceptionKey(window, segment, frame_id, self._epoch)
            ticket = PerceptionTicket(key, Future(), self.clock())
            self.metrics["submitted"] += 1
            if self._pending is not None:
                old, _ = self._pending
                old.future.set_exception(FollowAsyncError("superseded_by_latest_frame"))
                self.metrics["queue_replaced"] += 1
            self._pending = (ticket, work)
            self._condition.notify()
            return ticket

    def invalidate(self, reason: str = "invalidated") -> int:
        """Advance epoch after an action, segment switch, or focus loss."""
        with self._condition:
            if self._closed:
                return self._epoch
            self._epoch += 1
            self.metrics["invalidated"] += 1
            if self._pending is not None:
                ticket, _ = self._pending
                ticket.future.set_exception(FollowAsyncError(reason))
                self._pending = None
            if self._active is not None and not self._active.future.done():
                # An HTTP call may not be cancellable. Its eventual result is rejected.
                self._active.future.set_exception(FollowAsyncError(reason))
            self._condition.notify_all()
            return self._epoch

    def result(self, ticket: PerceptionTicket, *, timeout: float | None = None,
               current_window: str | None = None, current_segment: str | None = None,
               current_frame_id: str | None = None,
               focus_lost: Callable[[], bool] | None = None) -> Any:
        try:
            value = ticket.future.result(timeout=timeout)
        except TimeoutError as exc:
            self.invalidate("perception_timeout")
            raise FollowAsyncError("perception_timeout") from exc
        with self._condition:
            valid = (ticket.key.epoch == self._epoch and
                     (current_window is None or ticket.key.window == current_window) and
                     (current_segment is None or ticket.key.segment == current_segment) and
                     (current_frame_id is None or ticket.key.frame_id == current_frame_id))
        if not valid or (focus_lost is not None and focus_lost()):
            self.metrics["stale_results"] += 1
            raise FollowAsyncError("stale_perception_result")
        return value

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {**self.metrics, "epoch": self._epoch,
                    "active": self._active is not None,
                    "pending": self._pending is not None}

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            if self._pending is not None:
                ticket, _ = self._pending
                ticket.future.set_exception(FollowAsyncError("pipeline_closed"))
                self._pending = None
            if self._active is not None and not self._active.future.done():
                self._active.future.set_exception(FollowAsyncError("pipeline_closed"))
            self._condition.notify_all()
        if self._worker is not current_thread():
            self._worker.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._closed and self._pending is None:
                    self._condition.wait()
                if self._closed:
                    return
                ticket, work = self._pending
                self._pending = None
                self._active = ticket
                queued_at = self.clock()
            started = self.clock()
            try:
                value = work()
                error = None
            except BaseException as exc:
                value = None
                error = exc
            ended = self.clock()
            with self._condition:
                # Completion, statistics and wakeup share the same lock as
                # invalidate/close, so Future completion cannot race a cancel.
                self.metrics["queue_wait_ms"].append(round(max(0, started - ticket.submitted_at) * 1000, 3))
                worker_ms = round(max(0, ended - started) * 1000, 3)
                self.metrics["worker_ms"].append(worker_ms)
                self.metrics["jobs"].append({"window": ticket.key.window,
                    "segment": ticket.key.segment, "frame_id": ticket.key.frame_id,
                    "epoch": ticket.key.epoch, "started_at": started,
                    "finished_at": ended, "worker_ms": worker_ms,
                    "ok": error is None})
                if error is None:
                    self.metrics["completed"] += 1
                    if not ticket.future.done():
                        ticket.future.set_result(value)
                elif not ticket.future.done():
                    ticket.future.set_exception(error)
                if self._active is ticket:
                    self._active = None
                self._condition.notify_all()
