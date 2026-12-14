"""Verify the checkpoint one event at a time and audit early decisions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch

from train_scheduler_gru import Policy, batch, metrics, read
from train_policy_tree import save


@torch.inference_mode()
def audit(folder):
    torch.set_num_threads(1)
    ckpt = torch.load(folder / "gru_v1.pt", map_location="cpu", weights_only=True)
    model = Policy(len(ckpt["features"]), True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with (folder / "round4_predictions.csv").open(newline="") as stream:
        pred = {(r["episode"], int(r["event"])): r for r in csv.DictReader(stream)}
    sequences = read(folder, "test")
    x, _ = batch(sequences, ckpt["features"])
    x = (x - ckpt["center"]) / ckpt["scale"]
    groups = defaultdict(list)
    summary = []
    models = ["gru", "mlp", "last_streak", "k1", "k2", "always_p"]
    for i, seq in enumerate(sequences):
        h = None
        first = True
        first_decode = True
        errors = 0
        for j, r in enumerate(seq):
            output, h = model.body(x[i : i + 1, j : j + 1], h)
            p = model.head(output).softmax(-1)[0, 0, 1].item()
            row = pred.pop((r["episode"], j))
            m = {k: int(row[k]) for k in ["target", *models]}
            if (
                abs(p - float(row["p_decode"])) > 1e-5
                or m["gru"] != int(p >= 0.5)
                or m["target"] != int(r["target"])
            ):
                raise ValueError("Step-by-step replay mismatch")
            errors += m["gru"] != m["target"]
            if int(r["prefill_streak"]) > 0:
                groups["after_prefill"].append(m)
                groups[
                    "first_after_prefill" if first else "later_after_prefill"
                ].append(m)
                first = False
            else:
                groups["no_prefill_streak"].append(m)
            if first_decode and m["target"]:
                groups["first_expert_decode"].append(m)
                first_decode = False
        summary.append(
            dict(
                episode=seq[0]["episode"],
                events=len(seq),
                errors=errors,
                exact=int(errors == 0),
                has_decode=int(not first_decode),
            )
        )
    if pred:
        raise ValueError("Unexpected extra predictions")
    save(folder / "episode_audit.csv", summary)
    save(
        folder / "decision_audit.csv",
        [metrics(name, rows, m) for name, rows in groups.items() for m in models],
    )
    print("Verified all events. Exact episodes:", sum(r["exact"] for r in summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
