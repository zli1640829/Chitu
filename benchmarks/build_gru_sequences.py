"""Build one expert sequence per workload and repeat from the original traces."""

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import mean

from stall_features import CHUNK, KV_BYTES_PER_TOKEN, PROJECTION_WEIGHTS
from train_policy_tree import GRID, label, load, save

FEATURES = [
    "ready_decode",
    "ready_prefill",
    "queued_full_prompt_tokens",
    "mean_full_prompt_tokens",
    "prefill_streak",
    "since_decode_ms",
    "recent_decode_host_ms",
    "previous_host_ms",
    "queue_change",
    "decode_kv_mib_est",
    "prefill_projection_gflops_cap",
    "previous_action",
]


def sequence(
    stream, start, injection, end, cohort, prompt_length, policy, expected_steps
):
    # The original cohort has identical initial prompts, no prefix cache and
    # no speculative decoding. Exclude injected requests from KV reconstruction.
    context = {}
    decode_times = deque(maxlen=8)
    prev_action = prev_end = last_decode = None
    prev_queue = streak = steps = 0
    events = []
    for line in stream:
        row = json.loads(line)
        if row["warmup"]:
            continue
        (call,) = row["calls"]
        ts = call["snapshot_monotonic_ns"]
        if ts < start:
            continue
        if ts > end:
            raise ValueError("Incomplete trial before the next trial began")
        if (
            row["clock"] != "monotonic_ns"
            or call["policy"] != "request_preset,prefill_first,fcfs"
            or call["max_consecutive_prefills"]
            != (None if policy == "pf" else int(policy))
        ):
            raise ValueError("Unexpected clock or policy")
        ready = call["ready_decode"]
        q = call["ready_prefill_count"]
        tokens = call["ready_prefill_prompt_tokens"]
        if prev_end is not None and prev_end > ts:
            raise ValueError("Host interval overlaps next snapshot")
        if ts >= injection:
            steps += 1
        if ready and q and ts >= injection:
            if (
                last_decode is None
                or not decode_times
                or not set(ready) <= context.keys()
            ):
                raise ValueError("Cannot reconstruct previous decode context")
            # Compute X before consuming the selected action or current duration.
            inputs = [
                len(ready),
                q,
                tokens,
                tokens / q,
                streak,
                (ts - last_decode) / 1e6,
                mean(decode_times),
                prev_ms,
                q - prev_queue,
                sum(context[k] for k in ready) * KV_BYTES_PER_TOKEN / 2**20,
                2 * PROJECTION_WEIGHTS * min(tokens, CHUNK) / 1e9,
                prev_action,
            ]
            events.append(
                dict(
                    event=len(events),
                    step=row["step"],
                    snapshot_ns=ts,
                    **dict(zip(FEATURES, inputs)),
                    target=int(call["types"][0] == "Decode"),
                )
            )
        selected = call["selected"]
        kind = call["types"][0]
        if kind not in ("Decode", "Prefill") or set(call["types"]) != {kind}:
            raise ValueError("Expected a homogeneous step")
        if kind == "Decode":
            last_decode = ts
            decode_times.append(row["host_step_ms"])
            for k in selected:
                if k in context:
                    context[k] += 1
            streak = 0
        else:
            if ts < injection:
                for k in selected:
                    context[k] = prompt_length
            streak = streak + 1 if ready else 0
        prev_action = int(kind == "Decode")
        prev_ms = row["host_step_ms"]
        prev_end = row["end_monotonic_ns"]
        prev_queue = q
        if steps == expected_steps:
            break
    if not events or len(context) != cohort or steps != expected_steps:
        raise ValueError(
            f"Incomplete episode: cohort={len(context)}, events={len(events)}, steps={steps}"
        )
    return events


def build(root, rounds, out, name):
    windows = defaultdict(list)
    targets = {
        r: {w: label(group) for w, group in load(root, [r]).items()} for r in rounds
    }
    with (root / "matched_results.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rep = int(r["repeat"])
            if rep not in rounds:
                continue
            w = (
                int(r["cohort"]),
                int(r["target_prompt_tokens"]),
                round(float(r["target_interval_s"]) * 1000),
            )
            p = r["policy"]
            if p != targets[rep][w]:
                continue
            trial = root / r["trial_dir"]
            client = json.loads((trial / p / "train.json").read_text())
            requests = client["requests"]
            lengths = {
                x["usage"]["prompt_tokens"]
                for x in requests
                if x["id"].startswith("decode-")
            }
            (length,) = lengths
            windows[trial.parent / p / r["trace"]].append(
                (
                    min(x["start_monotonic_ns"] for x in requests),
                    client["injection_start_monotonic_ns"],
                    max(x["end_monotonic_ns"] for x in requests),
                    w[0],
                    length,
                    p,
                    int(r["steps"]),
                    rounds[rep],
                    r["workload_id"],
                )
            )
    episodes = {}
    for path, windows_for_trace in windows.items():
        with path.open() as stream:
            for *args, rep, wid in sorted(windows_for_trace):
                events = sequence(stream, *args)
                meta = dict(episode=f"r{rep}-{wid}", round=rep, workload_id=wid)
                if meta["episode"] in episodes:
                    raise ValueError("Duplicate episode")
                episodes[meta["episode"]] = (meta, args[5], events)
    if len(episodes) != len(rounds) * len(GRID):
        raise ValueError("Missing expert sequences")
    rows = []
    info = []
    for key in sorted(episodes):
        meta, expert, events = episodes[key]
        info.append(
            dict(
                **meta,
                expert=expert,
                events=len(events),
                decode=sum(e["target"] for e in events),
            )
        )
        rows.extend(dict(**meta, **e) for e in events)
    save(out / f"{name}.csv", rows)
    save(out / f"{name}_episodes.csv", info)
    print(
        name,
        len(info),
        Counter(r["expert"] for r in info),
        len(rows),
        Counter(r["target"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.train.resolve() == opts.test.resolve():
        parser.error("Use separate sweeps")
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / "features.json").write_text(json.dumps(FEATURES, indent=2))
    build(opts.train, {2: 2, 3: 3}, opts.out, "train")
    build(opts.test, {1: 4}, opts.out, "test")
