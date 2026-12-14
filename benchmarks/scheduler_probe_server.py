"""Launch a traced server with optional closed-loop CPU GRU scheduling."""

import atexit
import functools
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for parent in Path(__file__).resolve().parents:
    if (parent / "chitu" / "__init__.py").is_file():
        sys.path.insert(0, str(parent))
        break
else:
    raise RuntimeError("Place this launcher inside the Chitu repository")


def main():
    compact = "--stall-only" in sys.argv
    gru = None
    if "--gru" in sys.argv:
        if compact:
            raise ValueError("GRU requires the full scheduler probe")
        from online_gru import OnlineGRU

        index = sys.argv.index("--gru")
        gru = OnlineGRU(sys.argv[index + 1])
        del sys.argv[index : index + 2]
    if compact:
        sys.argv.remove("--stall-only")
        from stall_features import StallMonitor

        monitor = StallMonitor()
        writer = ThreadPoolExecutor(max_workers=1)
        # Start the writer before any measured scheduling step.
        writer.submit(lambda: None).result()
        reports = []
    from chitu.profiler import MemoryRecorder

    MemoryRecorder.init()
    import chitu.chitu_main as engine
    from chitu.backend import Backend
    from chitu.scheduler import Scheduler
    from chitu.task import TaskPool, TaskType
    import chitu.serve.main as server

    # Chitu clears is_warmup_stage before its synthetic Decode passes.
    # Keep both phases out of the live GRU episode.
    warming = False
    original_warmup = server.warmup_engine

    @functools.wraps(original_warmup)
    def warmup(*args, **kwargs):
        nonlocal warming
        warming = True
        try:
            return original_warmup(*args, **kwargs)
        finally:
            warming = False

    # An idle server may never enter run() again before the client exports.
    # Publish every complete JSON line, including the last batch of a trial.
    prefix = "stall_features" if compact else "scheduler_probe"
    trace = open(f"{prefix}.{os.getpid()}.jsonl", "w", buffering=1, encoding="utf-8")
    atexit.register(trace.close)
    state = {"step": 0, "calls": [], "checked": False}
    original_schedule = Scheduler.schedule
    original_run = engine.chitu_run_main_rank

    def report(ts, features):
        trace.write(json.dumps(dict(snapshot_monotonic_ns=ts, **features)) + "\n")

    @functools.wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        if not TaskPool.id_list:
            if gru is not None and gru.context:
                gru.reset()
            return original_schedule(self, *args, **kwargs)
        if compact and self.is_warmup_stage:
            return original_schedule(self, *args, **kwargs)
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
        if compact:
            counts = (len(ready_decode), ready_prefill, queued_prompt_tokens)
            features = monitor.before(snapshot_ns, *counts)
            if features is not None:
                while reports and reports[-1].done():
                    reports.pop().result()
                reports.append(writer.submit(report, snapshot_ns, features))
            selected = original_schedule(self, *args, **kwargs)
            if selected:
                monitor.after(
                    snapshot_ns,
                    *counts,
                    TaskPool.pool[selected[0]].task_type.name,
                    len(selected),
                )
            return selected
        live = gru is not None and not warming and not self.is_warmup_stage
        if live:
            if not state["checked"] and (
                self.max_consecutive_prefills is not None
                or Backend.args.scheduler.type != "request_preset,prefill_first,fcfs"
                or Backend.args.infer.dp_size != 1
                or Backend.args.infer.pp_size != 1
                or Backend.args.infer.tp_size != 1
                or Backend.args.infer.prefill_chunk_size != 2048
                or Backend.args.infer.enable_prefix_caching
                or Backend.args.infer.cache_type != "paged"
                or Backend.args.models.name != "Qwen2.5-0.5B-Instruct"
            ):
                raise ValueError("Use the single-GPU configuration in run_k_bounded.sh")
            state["checked"] = True
            gru.before(
                TaskPool.pool,
                snapshot_ns,
                ready_decode,
                ready_prefill,
                queued_prompt_tokens,
            )
            self.prefer_decode = (
                gru.prefer_decode if ready_decode and ready_prefill else None
            )
        streak_before = gru.streak if live else self.consecutive_prefills
        begin = time.perf_counter()
        selected = original_schedule(self, *args, **kwargs)
        schedule_ms = (time.perf_counter() - begin) * 1000
        selected_at = time.monotonic_ns()
        selected_at_unix = time.time_ns()
        if (
            live
            and selected
            and TaskPool.pool[selected[0]].task_type == TaskType.Prefill
        ):
            for tid in selected:
                gru.context[tid] = TaskPool.pool[tid].prefix_tokens_len
        state["calls"].append(
            {
                "gru": gru.name if live else None,
                "prediction": gru.report if live else None,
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
            if gru is not None and calls[0]["gru"]:
                (call,) = calls
                gru.after(call, elapsed)
                call["streak_after"] = gru.streak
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
                        "warmup": warming
                        or any(s.is_warmup_stage for s in Backend.schedulers),
                        "calls": calls,
                    }
                )
                + "\n"
            )
            state["step"] += 1
        return result

    Scheduler.schedule = schedule
    if not compact:
        engine.chitu_run_main_rank = run
    try:
        server.warmup_engine = warmup
        server.main()
    finally:
        if compact:
            writer.shutdown()
            for future in reports:
                future.result()
        trace.flush()


if __name__ == "__main__":
    main()
