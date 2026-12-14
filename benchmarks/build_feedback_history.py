"""Extract past-only timing data for fixed-timeline feedback experiments."""

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

from train_scheduler_gru import read
from train_policy_tree import save


def extract(folder, root, split):
    seqs = {s[0]["episode"]: s for s in read(folder, split)}
    with (folder / f"{split}_episodes.csv").open() as f:
        experts = {r["episode"]: r["expert"] for r in csv.DictReader(f)}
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
            windows[trace].append((start, episode))
    records = []
    for path, items in windows.items():
        with path.open() as stream:
            for start, ep in sorted(items):
                seq = seqs[ep]
                index = 0
                history = deque(maxlen=8)
                last_cost = 0
                for line in stream:
                    row = json.loads(line)
                    if row["warmup"]:
                        continue
                    call = row["calls"][0]
                    ts = call["snapshot_monotonic_ns"]
                    if ts < start:
                        continue
                    target = int(seq[index]["snapshot_ns"])
                    if ts > target:
                        raise ValueError(ep)
                    if ts == target:
                        n = (
                            8
                            if not index
                            else min(
                                8,
                                int(seq[index]["step"])
                                - int(seq[index - 1]["step"])
                                - 1,
                            )
                        )
                        if len(history) != n or int(
                            call["types"][0] == "Decode"
                        ) != int(seq[index]["target"]):
                            raise ValueError((ep, index))
                        records.append(
                            dict(
                                episode=ep,
                                event=index,
                                prior_competition_host_ms=last_cost,
                                forced_decode_ms=json.dumps(list(history)),
                            )
                        )
                        history.clear()
                        last_cost = row["host_step_ms"]
                        index += 1
                        if index == len(seq):
                            break
                    elif call["types"][0] == "Decode":
                        history.append(row["host_step_ms"])
                    elif index:
                        raise ValueError("Unexpected forced prefill")
                if index != len(seq):
                    raise ValueError(ep)
    if len(records) != sum(map(len, seqs.values())):
        raise ValueError("Incomplete history")
    save(folder / f"{split}_history.csv", records)
    print(split, len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    extract(args.folder, args.train, "train")
    extract(args.folder, args.test, "test")
