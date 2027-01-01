import asyncio

import pytest

from app.core.scheduler import SchedulerError, TaskScheduler, interval_to_seconds


def test_interval_to_seconds_supports_seconds_and_minutes() -> None:
    assert interval_to_seconds(seconds=20) == 20.0
    assert interval_to_seconds(minutes=2) == 120.0
    assert interval_to_seconds(minutes=1, seconds=30) == 90.0

    with pytest.raises(SchedulerError):
        interval_to_seconds(seconds=0)


@pytest.mark.asyncio
async def test_scheduler_runs_async_and_sync_jobs_and_isolates_errors() -> None:
    scheduler = TaskScheduler()
    calls: list[str] = []

    async def async_job() -> None:
        calls.append("async")

    def failing_job() -> None:
        raise RuntimeError("boom")

    scheduler.add_job("fast_async", async_job, seconds=0.05, run_immediately=True)
    scheduler.add_job("broken", failing_job, seconds=0.05, run_immediately=True)

    await scheduler.start()
    await asyncio.sleep(0.14)
    await scheduler.stop()

    snap = scheduler.status()
    assert "async" in calls
    assert snap["fast_async"]["run_count"] >= 1
    assert snap["broken"]["error_count"] >= 1
    assert snap["broken"]["last_error"] == "boom"


@pytest.mark.asyncio
async def test_scheduler_prevents_overlapping_runs() -> None:
    scheduler = TaskScheduler()
    active = 0
    max_active = 0

    async def slow_job() -> None:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.12)
        active -= 1

    scheduler.add_job("slow", slow_job, seconds=0.02, run_immediately=True)
    await scheduler.start()
    await asyncio.sleep(0.16)
    await scheduler.stop()

    assert max_active == 1