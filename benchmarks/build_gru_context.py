"""Reconstruct initial context for existing GRU episodes, before their first action."""

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean, pstdev

from stall_features import KV_BYTES_PER_TOKEN, PROJECTION_WEIGHTS
from train_policy_tree import save
from train_scheduler_gru import read


def encode(first, history):
    times = [ms for ts, ms in history]
    if not times or not math.isclose(
        mean(times), float(first["recent_decode_host_ms"])
    ):
        raise ValueError(f"Decode history mismatch: {first['episode']}")
    n = len(times)
    mid = (n - 1) / 2
    slope = sum((i - mid) * y for i, y in enumerate(times)) / max(
        0.5, sum((i - mid) ** 2 for i in range(n))
    )
    width = int(first["ready_decode"])
    kv = float(first["decode_kv_mib_est"]) * 2**20
    seconds = (int(first["snapshot_ns"]) - history[0][0]) / 1e9
    return dict(
        initial_decode=width,
        initial_prefill=int(first["ready_prefill"]),
        prompt_tokens=int(first["queued_full_prompt_tokens"]),
        mean_context_tokens=kv / KV_BYTES_PER_TOKEN / width,
        host_mean_ms=mean(times),
        host_std_ms=pstdev(times),
        host_max_ms=max(times),
        host_slope_ms=slope,
        kv_mib_est=kv / 2**20,
        decode_ai_est=2 * PROJECTION_WEIGHTS * width / (2 * PROJECTION_WEIGHTS + kv),
        prefill_gflops_cap=float(first["prefill_projection_gflops_cap"]),
        decode_steps_per_s=n / seconds,
    )


def extract(folder, root, split):
    with (folder / f"{split}_episodes.csv").open() as f:
        experts = {r["episode"]: r["expert"] for r in csv.DictReader(f)}
    first = {s[0]["episode"]: s[0] for s in read(folder, split)}
    windows = defaultdict(list)
    with (root / "matched_results.csv").open() as f:
        for row in csv.DictReader(f):
            rep = row["repeat"] if split == "train" else "4"
            episode = f"r{rep}-{row['workload_id']}"
            if experts.get(episode) != row["policy"]:
                continue
            trial = root / row["trial_dir"]
            client = json.loads((trial / row["policy"] / "train.json").read_text())
            start = min(r["start_monotonic_ns"] for r in client["requests"])
            trace = trial.parent / row["policy"] / row["trace"]
            windows[trace].append((start, int(first[episode]["snapshot_ns"]), episode))
    contexts = {}
    for trace, windows_for_trace in windows.items():
        with trace.open() as f:
            for start, stop, episode in sorted(windows_for_trace):
                history = deque(maxlen=8)
                for line in f:
                    step = json.loads(line)
                    if step["warmup"]:
                        continue
                    (call,) = step["calls"]
                    ts = call["snapshot_monotonic_ns"]
                    if ts < start:
                        continue
                    if ts >= stop:
                        if ts != stop or episode in contexts:
                            raise ValueError(episode)
                        contexts[episode] = dict(
                            episode=episode,
                            history_count=len(history),
                            **encode(first[episode], history),
                        )
                        break
                    if step["end_monotonic_ns"] > stop:
                        raise ValueError("Future host time in context")
                    if call["types"][0] == "Decode":
                        history.append((ts, step["host_step_ms"]))
    if set(contexts) != set(first):
        raise ValueError("Missing episodes")
    save(folder / f"{split}_context.csv", [contexts[k] for k in sorted(contexts)])
    print(
        split,
        len(contexts),
        "min history",
        min(r["history_count"] for r in contexts.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    extract(args.folder, args.train, "train")
    extract(args.folder, args.test, "test")
