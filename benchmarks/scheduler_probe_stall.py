"""Count scheduled batches during the largest post-injection client decode gap.

Run client and server on the same host. Host iteration intervals are not GPU
execution intervals. Boundary-overlapping batches are reported separately.
"""

import argparse
import csv
import json
from pathlib import Path


def analyze(trace_path, client_path, output_prefix):
    client = json.loads(Path(client_path).read_text(encoding="utf-8"))
    if client.get("clock") != "monotonic_ns":
        raise ValueError(
            "Old client timing format. Rerun both updated probes; do not mix clocks."
        )
    gaps = [
        (b - a, a, b, request["id"])
        for request in client["requests"]
        if request["id"].startswith("decode-")
        for a, b in zip(
            request["content_event_monotonic_ns"],
            request["content_event_monotonic_ns"][1:],
        )
        if b >= client["injection_start_monotonic_ns"]
    ]
    if not gaps:
        raise ValueError("No decode intervals after injection")
    duration, gap_start, gap_end, request_id = max(gaps)
    timeline = []
    with open(trace_path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("clock") != "monotonic_ns":
                raise ValueError(
                    "Old server timing format. Rerun the updated probe server."
                )
            if row["warmup"]:
                continue
            start = row["start_monotonic_ns"]
            end = row.get("end_monotonic_ns")
            if end is None:
                raise ValueError("Use the updated probe server with end_monotonic_ns")
            selected = [call for call in row["calls"] if call["selected"]]
            if not selected:
                continue
            types = {kind for call in selected for kind in call["types"]}
            if len(types) != 1:
                raise ValueError("This analyzer expects one task type per step")
            if any(call["rank"] != 0 for call in row["calls"]):
                raise ValueError("This stall probe supports DP=1 only")
            ready = sorted(
                {tid for call in row["calls"] for tid in call["ready_decode"]}
            )
            selected_at = min(call["selected_at_monotonic_ns"] for call in selected)
            if end < gap_start - 100_000_000 or start > gap_end + 100_000_000:
                continue
            timeline.append(
                {
                    "step": row["step"],
                    "type": next(iter(types)),
                    "start_relative_to_gap_ms": (start - gap_start) / 1e6,
                    "end_relative_to_gap_ms": (end - gap_start) / 1e6,
                    "host_step_ms": row["host_step_ms"],
                    "ready_decode_count": len(ready),
                    "ready_decode_ids": ready,
                    "selected_count": sum(len(c["selected"]) for c in selected),
                    "host_overlaps_gap": start < gap_end and end > gap_start,
                    "host_fully_inside_gap": start >= gap_start and end <= gap_end,
                    "selection_inside_gap": gap_start <= selected_at < gap_end,
                }
            )
    overlapping = [row for row in timeline if row["host_overlaps_gap"]]
    if not overlapping:
        raise ValueError(
            "No trace steps overlap the gap. Check PID, host, trace flush, and run."
        )
    prefill = [row for row in overlapping if row["type"] == "Prefill"]
    streak = longest = 0
    for row in overlapping:
        if row["type"] == "Prefill" and row["ready_decode_count"]:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    ready_sets = [set(row["ready_decode_ids"]) for row in prefill]
    report = {
        "client_summary": client["summary"],
        "largest_gap_request": request_id,
        "largest_gap_ms": duration / 1e6,
        "gap_start_seconds_after_injection": (
            gap_start - client["injection_start_monotonic_ns"]
        )
        / 1e9,
        "gap_end_seconds_after_injection": (
            gap_end - client["injection_start_monotonic_ns"]
        )
        / 1e9,
        "prefill_steps_selected_inside_gap": sum(
            row["selection_inside_gap"] for row in timeline if row["type"] == "Prefill"
        ),
        "prefill_host_steps_fully_inside_gap": sum(
            row["host_fully_inside_gap"] for row in prefill
        ),
        "prefill_host_steps_overlapping_gap": len(prefill),
        "decode_host_steps_overlapping_gap": sum(
            row["type"] == "Decode" for row in overlapping
        ),
        "longest_prefill_streak_with_ready_decode": longest,
        "decode_ids_ready_at_every_overlapping_prefill": (
            sorted(set.intersection(*ready_sets)) if ready_sets else []
        ),
        "sum_overlapping_prefill_host_step_ms": sum(
            row["host_step_ms"] for row in prefill
        ),
        "max_overlapping_prefill_host_step_ms": max(
            (row["host_step_ms"] for row in prefill), default=None
        ),
        "limitations": [
            "One batch is one round, regardless of request count or prompt count.",
            "Host intervals and client gaps do not identify exact GPU execution boundaries.",
            "can_schedule() does not check every resource constraint.",
            "Longest streak counts consecutive nonempty scheduled batches.",
            "Shared pauses across requests are not independent observations.",
        ],
    }
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(timeline[0]))
        writer.writeheader()
        writer.writerows(timeline)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--client", required=True)
    parser.add_argument("--out", required=True, help="Output prefix for JSON and CSV")
    args = parser.parse_args()
    analyze(args.trace, args.client, args.out)
