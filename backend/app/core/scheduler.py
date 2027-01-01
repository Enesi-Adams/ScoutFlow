from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

JobFunc = Callable[[], Any]


class SchedulerError(ValueError):
    """Raised when a scheduled job configuration is invalid."""


def interval_to_seconds(*, seconds: float | None = None, minutes: float | None = None) -> float:
    """Convert seconds and/or minutes into a positive interval in seconds."""
    total = 0.0
    if seconds is not None:
        total += float(seconds)
    if minutes is not None:
        total += float(minutes) * 60.0
    if total <= 0:
        raise SchedulerError("Interval must be greater than 0 seconds.")
    return total


@dataclass
class ScheduledJob:
    name: str
    func: JobFunc
    interval_seconds: float
    run_immediately: bool = False
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    run_count: int = 0
    error_count: int = 0
    last_run_at: str | None = None
    last_error: str | None = None


class TaskScheduler:
    """Lightweight asyncio interval scheduler for ScoutFlow background jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, ScheduledJob] = {}
        self._running = False

    def add_job(
        self,
        name: str,
        func: JobFunc,
        *,
        seconds: float | None = None,
        minutes: float | None = None,
        run_immediately: bool = False,
        replace: bool = False,
    ) -> ScheduledJob:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise SchedulerError("Job name must be a non-empty string.")
        if not callable(func):
            raise SchedulerError("Job func must be callable.")
        if cleaned_name in self._jobs and not replace:
            raise SchedulerError(f"Job '{cleaned_name}' is already registered.")

        interval = interval_to_seconds(seconds=seconds, minutes=minutes)
        job = ScheduledJob(
            name=cleaned_name,
            func=func,
            interval_seconds=interval,
            run_immediately=run_immediately,
        )
        self._jobs[cleaned_name] = job

        if self._running:
            job.task = asyncio.create_task(self._runner(job), name=f"scoutflow:{job.name}")
        return job

    async def _execute_once(self, job: ScheduledJob) -> None:
        if job.lock.locked():
            return
        async with job.lock:
            job.last_run_at = datetime.now(UTC).isoformat()
            try:
                result = job.func()
                if inspect.isawaitable(result):
                    await result
                job.run_count += 1
                job.last_error = None
            except Exception as exc:  # noqa: BLE001
                job.error_count += 1
                job.last_error = str(exc)

    async def _runner(self, job: ScheduledJob) -> None:
        if job.run_immediately:
            await self._execute_once(job)

        while self._running:
            try:
                await asyncio.sleep(job.interval_seconds)
            except asyncio.CancelledError:
                break
            if not self._running:
                break
            await self._execute_once(job)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        for job in self._jobs.values():
            if job.task is None or job.task.done():
                job.task = asyncio.create_task(self._runner(job), name=f"scoutflow:{job.name}")

    async def stop(self) -> None:
        self._running = False
        tasks = [job.task for job in self._jobs.values() if job.task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for job in self._jobs.values():
            job.task = None

    def status(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "interval_seconds": job.interval_seconds,
                "run_immediately": job.run_immediately,
                "run_count": job.run_count,
                "error_count": job.error_count,
                "last_run_at": job.last_run_at,
                "last_error": job.last_error,
                "running": bool(job.task and not job.task.done()),
            }
            for name, job in self._jobs.items()
        }