"""Export fixed-K outcomes and pre-decision snapshots from single-GPU runs."""

import argparse
import csv
import json
from contextlib import ExitStack
from bisect import bisect_right
from pathlib import Path
from statistics import mean


def collect(directory, mode, trace):
    client = json.loads((directory / f"{mode}.json").read_text())
    args = client["args"]
    requests = client["requests"]
    if client["clock"] != "monotonic_ns" or args["mode"] != mode:
        raise ValueError(f"Unexpected run metadata in {directory}/{mode}.json")
    start = client["injection_start_monotonic_ns"]
    end = max(r["end_monotonic_ns"] for r in requests)
    added = [r for r in requests if r["id"].startswith("prefill-")]
    arrivals = sorted(r["start_monotonic_ns"] for r in added)
    n = len(arrivals)
    policy = directory.name
    k = int(policy) if policy.isdigit() else None
    scorer = (
        "request_preset,fcfs"
        if policy == "fcfs"
        else "request_preset,prefill_first,fcfs"
    )
    identity = dict(
        run_id=directory.parent.name,
        policy=policy,
        k=k,
        mode=mode,
        model=args["model"],
        cohort=args["cohort"],
        output_tokens=args["output_tokens"],
        injected_count=n,
        target_prompt_tokens=args["long_tokens"] if n else None,
        target_interval_s=args["interval"] if n > 1 else None,
        delay_s=args["delay"],
        trace=trace.name,
    )
    steps = []
    with trace.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["warmup"]:
                continue
            if row["clock"] != "monotonic_ns" or len(row["calls"]) != 1:
                raise ValueError("Expected a single-GPU monotonic trace")
            call = row["calls"][0]
            ts = call["snapshot_monotonic_ns"]
            if not start <= ts <= end:
                continue
            if call["max_consecutive_prefills"] != k or call["policy"] != scorer:
                raise ValueError(f"Trace policy does not match {directory}")
            queue = call["ready_prefill_count"]
            steps.append(
                dict(
                    **identity,
                    step=row["step"],
                    snapshot_monotonic_ns=ts,
                    elapsed_ms=(ts - start) / 1e6,
                    prefill_queue_length=queue,
                    mean_ready_prompt_tokens=(
                        call["ready_prefill_prompt_tokens"] / queue if queue else None
                    ),
                    ready_decode_count=len(call["ready_decode"]),
                    sends_last_1s=bisect_right(arrivals, ts)
                    - bisect_right(arrivals, ts - 1_000_000_000),
                    streak_before=call["streak_before"],
                    selected_type=call["types"][0],
                    selected_count=len(call["selected"]),
                    schedule_ms=call["schedule_ms"],
                    host_step_ms=row["host_step_ms"],
                )
            )
    if not steps:
        raise ValueError(f"No matching steps for {directory}/{mode}")
    summary = client["summary"]
    lengths = [r.get("usage", {}).get("prompt_tokens") for r in added]
    valid = (
        summary["valid_run"]
        and summary["decode_content_gap_max_ms"] is not None
        and n == {"train": args["count"], "single": 1, "control": 0}[mode]
        and all(x is not None for x in lengths)
        and (not n or any(s["selected_type"] == "Prefill" for s in steps))
    )
    if not valid:
        raise ValueError(f"Incomplete workload or trace: {directory}/{mode}")
    gaps = []
    for r in requests:
        if r["id"].startswith("decode-"):
            events = r["content_event_monotonic_ns"]
            gaps.append(
                max((b - a) / 1e6 for a, b in zip(events, events[1:]) if b >= start)
            )
    result = dict(
        **identity,
        target_rate_rps=1 / args["interval"] if n > 1 and args["interval"] else None,
        actual_send_rate_rps=(
            (n - 1) * 1e9 / (arrivals[-1] - arrivals[0])
            if n > 1 and arrivals[-1] > arrivals[0]
            else None
        ),
        mean_injected_prompt_tokens=mean(lengths) if lengths else None,
        steps=len(steps),
        mean_prefill_queue=mean(s["prefill_queue_length"] for s in steps),
        peak_prefill_queue=max(s["prefill_queue_length"] for s in steps),
        mean_ready_decode=mean(s["ready_decode_count"] for s in steps),
        mean_schedule_ms=mean(s["schedule_ms"] for s in steps),
        mean_request_max_gap_ms=mean(gaps),
        **{key: value for key, value in summary.items() if key != "note"},
    )
    return result, steps


def measurements(roots):
    for root in roots:
        for policy in ("pf", "fcfs", "1", "2", "4", "8"):
            directory = root / policy
            if not directory.is_dir():
                continue
            modes = [
                mode
                for mode in ("control", "single", "train")
                if not (directory / f"{mode}.invalid").exists()
            ]
            if not modes:
                continue
            traces = [
                p for p in directory.glob("scheduler_probe.*.jsonl") if p.stat().st_size
            ]
            if len(traces) != 1:
                raise ValueError(f"Expected one main-rank trace in {directory}")
            for mode in modes:
                yield collect(directory, mode, traces[0])


def export(roots, output):
    output.mkdir(parents=True, exist_ok=True)
    writers = {}
    counts = {"workload_results": 0, "scheduler_steps": 0}
    with ExitStack() as stack:
        for result, steps in measurements(roots):
            for name, rows in (
                ("workload_results", [result]),
                ("scheduler_steps", steps),
            ):
                if name not in writers:
                    path = output / f"{name}.csv.tmp"
                    stream = stack.enter_context(
                        path.open("w", newline="", encoding="utf-8")
                    )
                    writers[name] = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writers[name].writeheader()
                writers[name].writerows(rows)
                counts[name] += len(rows)
    if not writers:
        raise ValueError("No completed policy directories found")
    for name, count in counts.items():
        path = output / f"{name}.csv"
        (output / f"{name}.csv.tmp").replace(path)
        print(f"{path}: {count} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    export(options.roots, options.out)
