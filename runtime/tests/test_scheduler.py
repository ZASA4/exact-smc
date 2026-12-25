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


def test_scheduler_mixed_priority_no_starvation() -> None:
    sys_prompt = [200 + i for i in range(64)]
    with ContinuousScheduler(max_kv_pages=16, page_size=16, max_batch_size=4) as sched:
        for i in range(12):
            max_new = 4 if (i % 3 == 0) else 20
            prio = 3 if max_new == 4 else 0
            sched.submit(i + 1, sys_prompt + [9000 + i], max_new_tokens=max_new, priority=prio)
        for _ in range(600):
            sched.step()
            m = sched.metrics()
            assert m["active_pages"] <= 16
            if m["completed_requests"] == 12:
                break
        m = sched.metrics()
        assert m["completed_requests"] == 12
        assert m["active_pages"] == 0
