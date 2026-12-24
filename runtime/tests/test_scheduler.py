"""Python tests for Continuous Batching Radix-Prefix Scheduler."""

from __future__ import annotations

from exact_smc.scheduler import ContinuousScheduler


def test_scheduler_prefix_reuse_and_completion() -> None:
    sys_prompt = [100 + i for i in range(96)]
    with ContinuousScheduler(max_kv_pages=24, page_size=16, max_batch_size=8) as sched:
        for i in range(16):
            sched.submit(i + 1, sys_prompt + [5000 + i], max_new_tokens=16, priority=i % 3)
        for _ in range(500):
            sched.step()
            m = sched.metrics()
            assert m["active_pages"] <= 24
            if m["completed_requests"] == 16:
                break
        m = sched.metrics()
        assert m["completed_requests"] == 16
        assert m["active_pages"] == 0
        assert m["prefix_reuse_pct"] >= 80.0
