"""Live progress for one chat turn: steps the user sees while the answer is being prepared.

stream_acot opens a channel; any code in the turn (including worker threads) calls report(). Outside a
streamed turn report() does nothing.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar

_channel = ContextVar("acot_progress", default=None)


@contextmanager
def progress_channel():
    """Yields a queue of {"type": "progress", "step", "detail", "elapsed_ms"} events for this turn."""
    loop, queue, started, last = asyncio.get_running_loop(), asyncio.Queue(), time.perf_counter(), {}

    def put(step: str, detail: str):
        if last.get("event") == (step, detail):  # repeated lookups say the same thing once
            return
        last["event"] = (step, detail)
        event = {"type": "progress", "step": step, "detail": detail,
                 "elapsed_ms": round((time.perf_counter() - started) * 1000)}
        loop.call_soon_threadsafe(queue.put_nowait, event)

    token = _channel.set(put)
    try:
        yield queue
    finally:
        _channel.reset(token)


def report(step: str, detail: str = "") -> None:
    """step: understanding | fetching | analysing | checking | writing."""
    if (put := _channel.get()) is not None:
        put(step, (detail or "")[:200])


async def drain(task: asyncio.Task, queue: asyncio.Queue):
    """Yield progress events until the task finishes, then any left."""
    while not task.done():
        getter = asyncio.ensure_future(queue.get())
        done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
        if getter in done:
            yield getter.result()
        else:
            getter.cancel()
    while not queue.empty():
        yield queue.get_nowait()
