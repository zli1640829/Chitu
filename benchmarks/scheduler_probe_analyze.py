"""Summarize server traces within one client probe's measurement window."""

import argparse
import json


def analyze(trace_path, client_path):
    with open(client_path, encoding="utf-8") as f:
        client = json.load(f)
    if client.get("clock") != "monotonic_ns":
        raise ValueError(
            "Old client timing format. Rerun both updated probes; do not mix clocks."
        )
    start = client["injection_start_monotonic_ns"]
    end = max(r["end_monotonic_ns"] for r in client["requests"])
    streak = longest = blocked_steps = empty_rank_steps = prefill_steps = 0
    durations = []
    examples = []
    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("clock") != "monotonic_ns":
                raise ValueError(
                    "Old server timing format. Rerun the updated probe server."
                )
            if row["warmup"] or not start <= row["start_monotonic_ns"] <= end:
                continue
            calls = row["calls"]
            types = {t for c in calls for t in c["types"]}
            has_prefill = "Prefill" in types
            ready_ranks = {c["rank"] for c in calls if c["ready_decode"]}
            selected_ranks = {c["rank"] for c in calls if c["selected"]}
            bypass = has_prefill and "Decode" not in types and bool(ready_ranks)
            streak = streak + 1 if bypass else 0
            longest = max(longest, streak)
            blocked_steps += int(bypass)
            empty_ranks = sorted(ready_ranks - selected_ranks) if has_prefill else []
            empty_rank_steps += len(empty_ranks)
            if has_prefill:
                prefill_steps += 1
                durations.append(row["host_step_ms"])
            if (bypass or empty_ranks) and len(examples) < 10:
                examples.append(
                    {
                        "step": row["step"],
                        "start_monotonic_ns": row["start_monotonic_ns"],
                        "host_step_ms": row["host_step_ms"],
                        "ready_decode_ranks": sorted(ready_ranks),
                        "empty_ranks_with_ready_decode": empty_ranks,
                    }
                )
    print(
        json.dumps(
            {
                "client": client["summary"],
                "prefill_steps": prefill_steps,
                "prefill_steps_with_ready_decode": blocked_steps,
                "longest_consecutive_prefill_with_ready_decode": longest,
                "empty_rank_steps_with_ready_decode_during_prefill": empty_rank_steps,
                "max_prefill_host_step_ms": max(durations, default=None),
                "examples": examples,
                "limitations": [
                    "Ready means can_schedule(), not verified KV/capacity feasibility.",
                    "Host step time is not synchronized GPU execution time.",
                    "Empty ranks are scheduling observations, not GPU utilization measurements.",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--client", required=True)
    args = parser.parse_args()
    analyze(args.trace, args.client)
