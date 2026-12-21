"""A non-blocking sender for the acquisition process's event pipe (Phase 2B.2).

``Connection.send`` blocks when the pipe is full, i.e. when the GUI does not read. If the engine's worker thread (a
sink callback) or the command loop sent directly, a stalled GUI would stall *acquisition*. So nothing in the
acquisition process sends on the pipe except one thread, the outbox's, and everything else only :meth:`put` into a
bounded queue and returns at once:

* an event with a ``key`` is **coalesced**: a newer one replaces the one still waiting (heartbeat, "newest frame is
  ready", sharpness): a stalled GUI sees only the latest of each, never a backlog;
* an event without a key is kept in order, up to ``limit`` waiting; beyond that it is dropped and counted
  (``force=True``, for ``ready``/``reply``/``bye``, is never refused).

When the pipe breaks the outbox calls ``on_failure`` once (the host then stops the engine and ends) and discards
everything. :meth:`close` flushes what is queued, for at most ``flush_timeout`` seconds, then stops.

Threading:
    ``put`` from any thread; one sender thread.
"""
from __future__ import annotations

import collections
import logging
import threading
import time

from .ipc import ChannelClosed

logger = logging.getLogger(__name__)


class EventOutbox:
    """See the module docstring."""

    def __init__(self, channel, limit: int = 1024, on_failure=None):
        self.channel = channel
        self.limit = int(limit)
        self.on_failure = on_failure
        self._cond = threading.Condition()
        self._queue = collections.deque()          # entries [key, message]
        self._keyed: dict = {}                     # key -> the entry still waiting
        self._stop = False
        self._failed = False
        self.sent = 0
        self.coalesced = 0
        self.dropped = 0
        self.longest_send_ns = 0                   # the longest a send took (a full pipe shows here)
        self._thread = threading.Thread(target=self._run, name="acquisition-outbox", daemon=True)
        self._thread.start()

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def queued(self) -> int:
        return len(self._queue)

    def put(self, message, key: str | None = None, force: bool = False) -> bool:
        """Queue ``message``; ``False`` when it was dropped (the pipe is broken, or the queue is full)."""
        with self._cond:
            if self._failed or self._stop and not force:
                return False
            if key is not None:
                entry = self._keyed.get(key)
                if entry is not None:
                    entry[1] = message
                    self.coalesced += 1
                    return True
            elif len(self._queue) >= self.limit and not force:
                self.dropped += 1
                return False
            entry = [key, message]
            self._queue.append(entry)
            if key is not None:
                self._keyed[key] = entry
            self._cond.notify()
            return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if not self._queue:
                    return
                key, message = self._queue.popleft()
                if key is not None:
                    self._keyed.pop(key, None)
            t0 = time.perf_counter_ns()
            try:
                self.channel.send(message)
            except ChannelClosed:
                self._fail()
                return
            except Exception:                         # a message that cannot be sent is a bug: drop it, go on
                logger.exception("event %s could not be sent", getattr(message, "type", "?"))
                self.dropped += 1
                continue
            self.sent += 1
            self.longest_send_ns = max(self.longest_send_ns, time.perf_counter_ns() - t0)

    def _fail(self) -> None:
        with self._cond:
            self._failed = True
            self._queue.clear()
            self._keyed.clear()
        if self.on_failure is not None:
            try:
                self.on_failure()
            except Exception:
                logger.exception("on_failure failed")

    def close(self, flush_timeout: float = 1.0) -> None:
        """Send what is queued (at most ``flush_timeout`` s: a full pipe may never drain), then stop the thread."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(max(0.0, flush_timeout))

    def counters(self) -> dict:
        """Plain counters for the heartbeat."""
        return {"sent": self.sent, "queued": self.queued, "coalesced": self.coalesced, "dropped": self.dropped,
                "longest_send_ms": round(self.longest_send_ns / 1e6, 1)}


__all__ = ["EventOutbox"]
