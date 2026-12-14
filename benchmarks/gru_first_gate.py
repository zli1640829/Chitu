"""Offline first-conflict confidence gate. Does not change Chitu scheduling."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import torch

from gru_feedback import RATIOS, history, prepare, rollout, fit, summarize
from train_scheduler_gru import SEED, Policy, read
from train_policy_tree import save

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)


@torch.inference_mode()
def replay(seqs, data, model, norm, seed, ratio, scope, threshold):
    seen = torch.zeros(len(seqs), dtype=torch.bool)
    actions, checks = [], []
    lengths = torch.tensor([len(s) for s in seqs])

    def choose(j, streak, logits):
        eligible = (lengths > j) & ~seen
        if scope == "critical":
            eligible &= streak > 0
        seen.logical_or_(eligible)
        p = logits.softmax(-1)[:, 1]
        default = logits[:, 1] >= logits[:, 0]
        # 1.0 is an explicit always-prefill control even for rounded scores.
        action = torch.where(eligible, (p >= threshold) & (threshold < 1.0), default)
        actions.append(action)
        checks.append(eligible)
        return action

    logits = rollout(model, data, norm, 0, decision=choose)
    choices = torch.stack(actions, dim=1).int().tolist()
    gates = torch.stack(checks, dim=1).tolist()
    raw = logits.softmax(-1)[:, :, 1].tolist()
    # summarize expects scores thresholded at 0.5. Supply the binary decisions,
    # preserving original softmax values separately for calibration checks.
    row, _ = summarize(seqs, choices, "round4", seed, ratio, "self")
    detail = []
    for i, s in enumerate(seqs):
        for j, r in enumerate(s):
            if gates[i][j]:
                detail.append(
                    dict(
                        tf=ratio,
                        seed=seed,
                        scope=scope,
                        threshold=threshold,
                        episode=r["episode"],
                        event=j,
                        prob=raw[i][j],
                        target=int(r["target"]),
                        action=choices[i][j],
                    )
                )
    assert len(detail) == len(set(r["episode"] for r in detail))
    row.update(
        tf=ratio,
        scope=scope,
        threshold=threshold,
        gate_count=len(detail),
        overrides=sum(r["prob"] >= 0.5 and not r["action"] for r in detail),
        gate_max=max(r["prob"] for r in detail),
        gate_accuracy=mean(r["action"] == r["target"] for r in detail),
    )
    return row, detail


def main(src, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    features = json.loads((src / "features.json").read_text())
    train = read(src, "train")
    test = read(src, "test")
    a = prepare(train, features, history(src, "train"))
    b = prepare(test, features, history(src, "test"))
    with (src / "round4_metrics.csv").open() as f:
        reference = {
            (int(r["seed"]), r["variant"]): r
            for r in csv.DictReader(f)
            if r["history"] == "self"
        }
    rows = []
    details = []
    for seed in range(SEED, SEED + 5):
        for ratio in RATIOS:
            if seed == SEED:
                ck = torch.load(
                    src / f"TF{ratio}.pt", weights_only=True, map_location="cpu"
                )
                model = Policy(len(features), True)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                norm = ck["center"], ck["scale"]
            else:
                model, norm, _ = fit(a, seed, ratio)
            for scope in ("first", "critical"):
                for threshold in THRESHOLDS:
                    row, events = replay(
                        test, b, model, norm, seed, ratio, scope, threshold
                    )
                    if threshold == 0.5:
                        ref = reference[seed, row["variant"]]
                        for k in (
                            "overall_accuracy",
                            "first_correct",
                            "first_fp",
                            "first_decode_exact",
                            "first_decode_missed",
                            "decode_f1",
                        ):
                            assert abs(float(ref[k]) - row[k]) < 1e-9, (seed, ratio, k)
                    rows.append(row)
                    details.extend(events)
        print("seed", seed, "verified", flush=True)
        save(out / "per_seed.csv", rows)
    save(out / "gate_events.csv", details)
    groups = defaultdict(list)
    for r in rows:
        groups[r["tf"], r["scope"], r["threshold"]].append(r)
    results = []
    for (tf, scope, threshold), group in groups.items():
        summary = dict(tf=tf, scope=scope, threshold=threshold)
        for k in (
            "gate_count",
            "gate_accuracy",
            "overrides",
            "first_accuracy",
            "first_tp",
            "first_fp",
            "first_decode_exact",
            "first_decode_early",
            "first_decode_late",
            "first_decode_missed",
            "false_decode_no_target",
            "overall_accuracy",
            "decode_f1",
            "early_decode_episodes",
            "exact_episodes",
        ):
            vals = [r[k] for r in group]
            summary[k] = mean(vals)
            summary[k + "_sd"] = stdev(vals)
        summary["max_probability"] = max(r["gate_max"] for r in group)
        results.append(summary)
    save(out / "summary.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.src, args.out)
