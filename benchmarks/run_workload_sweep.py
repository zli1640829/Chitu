"""Collect matched single-GPU workloads across fixed K and two baselines."""

import argparse
import csv
import fcntl
import itertools
import json
import random
import subprocess
from pathlib import Path
from statistics import mean

RUNNER = Path(__file__).with_name("run_k_bounded.sh").resolve()
POLICIES = ["pf", "fcfs", "1", "2", "4", "8"]
# Each grid specifies concurrent decodes, raw prompt tokens and spacing in ms.
GRIDS = {
    "smoke": ([2], [256, 512], [50]),
    "pilot": ([4, 8], [512, 2048], [50, 100]),
    "full": ([2, 4, 8, 12], [256, 512, 1024, 2048], [25, 50, 100, 200]),
}


def plan(preset, repeats, seed, closed_loop=False):
    smoke = preset == "smoke"
    policies = ["pf", "2"] if smoke else POLICIES
    if closed_loop:
        policies = ["pf", "fcfs", "1", "4", "tf0", "tf50"]
    rng = random.Random(seed)
    order = rng.sample(policies, len(policies))
    workloads = list(itertools.product(*GRIDS[preset]))
    blocks = []
    for rep in range(1, repeats + 1):
        # Match workload order across policies within a repeat.
        indices = rng.sample(range(len(workloads)), len(workloads))
        for policy in order:
            blocks.append([rep, policy, indices])
        order = order[1:] + order[:1]
    return dict(
        preset=preset,
        repeats=repeats,
        seed=seed,
        policies=policies,
        workloads=[list(w) for w in workloads],
        blocks=blocks,
        count=4 if smoke else 32,
        output_tokens=256 if smoke else 1024,
    )


def trial_id(rep, index):
    return f"r{rep:03d}-w{index:03d}"


def completed(root, config):
    rows = {}
    for path in sorted(root.glob("block-*/r*-w*/workload_results.csv")):
        with path.open(newline="") as f:
            (row,) = csv.DictReader(f)
        trial = path.parent.name
        rep, index = (int(s[1:]) for s in trial.split("-"))
        policy = row["policy"]
        cohort, tokens, ms = config["workloads"][index]
        key = (trial, policy)
        if (
            key in rows
            or row["run_id"] != trial
            or row["valid_run"] != "True"
            or policy not in config["policies"]
            or row["mode"] != "train"
            or not 1 <= rep <= config["repeats"]
            or int(row["cohort"]) != cohort
            or int(row["target_prompt_tokens"]) != tokens
            or float(row["target_interval_s"]) != ms / 1000
            or int(row["injected_count"]) != config["count"]
            or int(row["output_tokens"]) != config["output_tokens"]
            or not (path.parent / "scheduler_steps.csv").is_file()
        ):
            raise ValueError(f"Unexpected or duplicate trial in {path}")
        rows[key] = dict(
            workload_id=f"c{cohort}-p{tokens}-ms{ms}",
            repeat=rep,
            trial_dir=str(path.parent.relative_to(root)),
            **row,
        )
    return rows


def summarize(root, matched, repeats):
    inputs = [
        "workload_id",
        "cohort",
        "target_prompt_tokens",
        "target_interval_s",
        "policy",
    ]
    metrics = [
        "decode_content_gap_p95_ms",
        "decode_content_gap_p99_ms",
        "decode_content_gap_max_ms",
        "decode_gaps_over_100_ms",
        "injected_ttft_p95_ms",
        "output_tokens_per_second",
    ]
    groups = {}
    for row in matched:
        key = tuple(row[name] for name in inputs)
        groups.setdefault(key, []).append(row)
    tmp = root / "policy_summary.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(inputs + ["repeats"] + ["mean_" + name for name in metrics])
        for key, group in sorted(groups.items()):
            if len(group) == repeats:
                writer.writerow(
                    [
                        *key,
                        repeats,
                        *(mean(float(r[name]) for r in group) for name in metrics),
                    ]
                )
    tmp.replace(root / "policy_summary.csv")


def publish(root, config, rows, merge_steps=False):
    if not rows:
        return
    matched = [
        row
        for (trial, _), row in sorted(rows.items())
        if all((trial, p) in rows for p in config["policies"])
    ]
    for name, records in (
        ("workload_results", rows.values()),
        ("matched_results", matched),
    ):
        tmp = root / f"{name}.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(root / f"{name}.csv")
    print(f"Valid {len(rows)}, matched {len(matched)} policy rows", flush=True)
    summarize(root, matched, config["repeats"])
    if merge_steps:
        tmp = root / "scheduler_steps.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = None
            for row in matched:
                with (root / row["trial_dir"] / "scheduler_steps.csv").open(
                    newline=""
                ) as src:
                    reader = csv.DictReader(src)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
        tmp.replace(root / "scheduler_steps.csv")


def run(root, config):
    manifest = root / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise SystemExit(
                "Plan changed. Use the original arguments or a new directory."
            )
    else:
        if any(p.name != ".lock" for p in root.iterdir()):
            raise SystemExit("Choose an empty directory for a new sweep.")
        manifest.write_text(json.dumps(config, indent=2))
    rows = completed(root, config)
    publish(root, config, rows)
    for number, (rep, policy, indices) in enumerate(config["blocks"], 1):
        jobs = []
        for i in indices:
            trial = trial_id(rep, i)
            if (trial, policy) in rows:
                continue
            cohort, tokens, ms = config["workloads"][i]
            jobs.append(
                f"{trial} {cohort} {tokens} {ms/1000} {config['count']} {config['output_tokens']}\n"
            )
        if not jobs:
            continue
        path = root / "pending.tsv"
        path.write_text("".join(jobs))
        print(
            f"Block {number}/{len(config['blocks'])}: repeat {rep}, {policy}, {len(jobs)} workloads",
            flush=True,
        )
        proc = subprocess.run(["bash", str(RUNNER), "--jobs", str(path), policy])
        rows = completed(root, config)
        publish(root, config, rows)
        if proc.returncode not in (0, 3):
            raise SystemExit(
                f"Server or export failed ({proc.returncode}). Check the block log and resume."
            )
    total = len(config["blocks"]) * len(config["workloads"])
    if len(rows) != total:
        raise SystemExit(
            f"{total-len(rows)} missing trials. Rerun the same command to retry."
        )
    publish(root, config, rows, merge_steps=True)
    print(f"Complete: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preset", choices=GRIDS, default="pilot")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=290)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--closed-loop", action="store_true")
    args = parser.parse_args()
    repeats = (
        args.repeats
        if args.repeats is not None
        else (3 if args.preset == "full" else 1)
    )
    if repeats < 1:
        parser.error("repeats must be positive")
    config = plan(args.preset, repeats, args.seed, args.closed_loop)
    n = len(config["workloads"])
    print(
        f"{n} workloads x {len(config['policies'])} policies x {repeats} repeats = {n*len(config['blocks'])} trials",
        flush=True,
    )
    if args.dry_run:
        print("Policies:", ", ".join(config["policies"]))
        print(json.dumps(config["workloads"]))
        return
    root = args.out.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, config)


if __name__ == "__main__":
    main()
