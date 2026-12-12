"""Order detached media registration before observation or paid submission."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Literal

from local_operator.harness.jobs import JobRunFn, ProgressFn
from local_operator.harness.types import AbortSignal


def live_observer(jobs: Any, kind: str, original: str) -> str | None:
    """Cover the gap before a newly registered watcher can stamp the journal."""
    for job in jobs.list():
        details = getattr(job, "latest_details", None) or {}
        progress = details.get(kind) if isinstance(details, dict) else None
        if (
            job.status == "running"
            and isinstance(progress, dict)
            and progress.get("job") == original
        ):
            return job.id
    return None


async def register_media_job(
    jobs: Any,
    kind: Literal["music", "video"],
    label: str,
    run: JobRunFn,
    prepare: Callable[[str], Awaitable[None]],
    *,
    original: str | None = None,
    cancelled: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Reserve a normal slot, but do not race the first durable write.

    The manager may schedule the task at the first await, even while writing
    the registered/watcher stamp. Its queue cannot be used as a barrier: any
    other job finishing promotes queued work. Cancellation before the barrier
    opens belongs to registration, not to an as-yet-unsent provider request.
    """
    ready = asyncio.Event()
    stopped = False
    explicit = False

    async def stop() -> None:
        nonlocal stopped, explicit
        stopped = True
        reason = getattr(jobs, "cancellation_reason", None)
        explicit = reason is not None and reason(job_id) == "cancelled"
        # An observer already has a provider owner. Only an explicit stop can
        # cancel it; disposal or a failed local registration must leave it alone.
        if ready.is_set() and cancelled and (not original or explicit):
            await cancelled(job_id)

    async def gated(job: str, signal: AbortSignal, report: ProgressFn) -> str | None:
        try:
            await ready.wait()
        except asyncio.CancelledError:
            await stop()
            raise
        return await run(job, signal, report)

    job_id = jobs.register(type=kind, label=label, run=gated, on_cancel=stop)
    row = jobs.get(job_id)
    row.latest_details = {kind: {"job": original or job_id, "stage": "queued"}}
    try:
        await prepare(job_id)
    except BaseException:
        await jobs.cancel(job_id)
        if cancelled and not original:
            await cancelled(job_id)
        raise
    if stopped:
        if cancelled and (not original or explicit):
            await cancelled(job_id)
        raise RuntimeError("media_cancelled_before_submit")
    ready.set()
    return job_id
