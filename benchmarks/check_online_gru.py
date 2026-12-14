"""Compare CPU scheduling logits and recurrent state against the original GRU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from online_gru import FEATURES, OnlineGRU
from build_gru_sequences import sequence
from train_scheduler_gru import Policy, read


def load_reference(name):
    path = Path(__file__).with_name("gru_models") / f"{name.upper()}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    reference = Policy(len(FEATURES), True)
    reference.load_state_dict(ck["state_dict"])
    reference.eval()
    return reference, ck


@torch.inference_mode()
def check(name, dataset):
    runtime = OnlineGRU(name)
    reference, ck = load_reference(name)
    if dataset:
        episodes = [
            [[float(r[k]) for k in FEATURES] for r in s] for s in read(dataset, "test")
        ]
    else:
        episodes = [
            [
                [
                    8,
                    q,
                    2077 * q,
                    2077,
                    i % 4,
                    5 + 30 * (i % 4),
                    5,
                    27,
                    q - 2,
                    20 + i,
                    1800,
                    int(i % 4 == 0),
                ]
                for i, q in enumerate([1, 2, 3, 2] * 12)
            ]
        ]
    count = 0
    error = 0.0
    for seq in episodes:
        runtime.reset()
        x = torch.tensor(seq, dtype=torch.float32)
        x = (x.sign() * x.abs().log1p() - ck["center"]) / ck["scale"]
        outputs, _ = reference.body(x[None])
        expected = reference.head(outputs)[0].numpy()
        actual = []
        for row in seq:
            runtime.hidden, logits = runtime.step(row)
            actual.append(logits)
        actual = np.asarray(actual)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
        np.testing.assert_array_equal(
            actual[:, 1] >= actual[:, 0], expected[:, 1] >= expected[:, 0]
        )
        np.testing.assert_allclose(
            runtime.hidden, outputs[0, -1].numpy(), atol=2e-5, rtol=1e-5
        )
        count += len(seq)
        error = max(error, float(abs(actual - expected).max()))
    print(f"{name} matched {count} decisions, max logit error {error:.3g}")


@torch.inference_mode()
def check_live(root, name):
    reference, ck = load_reference(name)
    count = 0
    for block in root.glob("block-*"):
        traces = list((block / name).glob("scheduler_probe.*.jsonl"))
        trials = sorted(block.glob(f"r*-w*/{name}/train.json"))
        if not trials:
            continue
        (trace,) = traces
        windows = []
        for trial in trials:
            client = json.loads(trial.read_text())
            requests = client["requests"]
            (length,) = {
                r["usage"]["prompt_tokens"]
                for r in requests
                if r["id"].startswith("decode-")
            }
            windows.append(
                (
                    min(r["start_monotonic_ns"] for r in requests),
                    client["injection_start_monotonic_ns"],
                    max(r["end_monotonic_ns"] for r in requests),
                    client["args"]["cohort"],
                    length,
                    trial.parent.parent,
                )
            )
        with trace.open() as stream:
            for *args, directory in sorted(windows):
                with (directory / "scheduler_steps.csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                margins = [float(r["gru_margin"]) for r in rows if r["gru_margin"]]
                if not margins:
                    continue
                # The GRU uses the PF scorer with no bound. Reconstruct inputs
                # from actual executed steps using the training extractor.
                events = sequence(stream, *args, "pf", len(rows))
                x = torch.tensor(
                    [[r[k] for k in FEATURES] for r in events], dtype=torch.float32
                )
                x = (x.sign() * x.abs().log1p() - ck["center"]) / ck["scale"]
                logits = reference(x[None])[0]
                expected = (logits[:, 1] - logits[:, 0]).numpy()
                np.testing.assert_allclose(margins, expected, atol=3e-5, rtol=1e-5)
                count += len(events)
    if not count:
        raise ValueError(f"No live {name} decisions in {root}")
    print(f"{name} verified {count} live margins from reconstructed features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for variant in ("tf0", "tf50"):
        check(variant, args.dataset)
        if args.live:
            check_live(args.live, variant)
