"""Launch the normal server with diagnostic scheduling traces, without policy changes."""

import atexit
import functools
import json
import os
from pathlib import Path
import sys
import time

for parent in Path(__file__).resolve().parents:
    if (parent / "chitu" / "__init__.py").is_file():
        sys.path.insert(0, str(parent))
        break
else:
    raise RuntimeError("Place this launcher inside the Chitu repository")


def main():
    from chitu.profiler import MemoryRecorder

    MemoryRecorder.init()
    import chitu.chitu_main as engine
    from chitu.backend import Backend
    from chitu.scheduler import Scheduler
    from chitu.task import TaskPool, TaskType
    from chitu.serve.main import main as serve

    trace = open(f"scheduler_probe.{os.getpid()}.jsonl", "w", encoding="utf-8")
    atexit.register(trace.close)
    state = {"step": 0, "calls": [], "last_flush": time.monotonic()}
    original_schedule = Scheduler.schedule
    original_run = engine.chitu_run_main_rank

    @functools.wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        # Readiness is not a guarantee that all resource checks will succeed.
        snapshot_ns = time.monotonic_ns()
        ready_decode = []
        ready_prefill = 0
        queued_prompt_tokens = 0
        for tid in TaskPool.id_list:
            task = TaskPool.pool.get(tid)
            if task is None or not task.can_schedule():
                continue
            if task.task_type == TaskType.Decode and task.dp_rank == self.dp_rank:
                ready_decode.append(tid)
            elif task.task_type == TaskType.Prefill and task.dp_rank in (
                None,
                self.dp_rank,
            ):
                ready_prefill += 1
                queued_prompt_tokens += task.prefix_tokens_len
        streak_before = self.consecutive_prefills
        begin = time.perf_counter()
        selected = original_schedule(self, *args, **kwargs)
        schedule_ms = (time.perf_counter() - begin) * 1000
        selected_at = time.monotonic_ns()
        selected_at_unix = time.time_ns()
        state["calls"].append(
            {
                "snapshot_monotonic_ns": snapshot_ns,
                "ready_prefill_count": ready_prefill,
                "ready_prefill_prompt_tokens": queued_prompt_tokens,
                "selected_at_unix_ns": selected_at_unix,
                "selected_at_monotonic_ns": selected_at,
                "rank": self.dp_rank,
                "policy": Backend.args.scheduler.type,
                "max_consecutive_prefills": self.max_consecutive_prefills,
                "streak_before": streak_before,
                "streak_after": self.consecutive_prefills,
                "ready_decode": ready_decode,
                "allowed": [
                    t.name
                    for t in kwargs.get(
                        "strict_allowed_task_type", {TaskType.Prefill, TaskType.Decode}
                    )
                ],
                "selected": list(selected),
                "types": [TaskPool.pool[t].task_type.name for t in selected],
                "schedule_ms": schedule_ms,
            }
        )
        return selected

    @functools.wraps(original_run)
    def run():
        state["calls"] = []
        start = time.time_ns()
        start_monotonic = time.monotonic_ns()
        result = original_run()
        end_monotonic = time.monotonic_ns()
        elapsed = (end_monotonic - start_monotonic) / 1e6
        end = time.time_ns()
        calls = state["calls"]
        if any(c["selected"] for c in calls):
            trace.write(
                json.dumps(
                    {
                        "step": state["step"],
                        "clock": "monotonic_ns",
                        "start_monotonic_ns": start_monotonic,
                        "end_monotonic_ns": end_monotonic,
                        "start_unix_ns": start,
                        "end_unix_ns": end,
                        "host_step_ms": elapsed,
                        "warmup": any(s.is_warmup_stage for s in Backend.schedulers),
                        "calls": calls,
                    }
                )
                + "\n"
            )
            state["step"] += 1
        if time.monotonic() - state["last_flush"] > 1:
            trace.flush()
            state["last_flush"] = time.monotonic()
        return result

    Scheduler.schedule = schedule
    engine.chitu_run_main_rank = run
    try:
        serve()
    finally:
        trace.flush()


if __name__ == "__main__":
    main()
