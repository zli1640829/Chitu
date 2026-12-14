"""CPU teacher-forced imitation of scheduling decisions at contention events."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from train_policy_tree import save

SEED = 290
EPOCHS = 60
HIDDEN = 16


class Policy(nn.Module):
    def __init__(self, dim, recurrent):
        super().__init__()
        self.recurrent = recurrent
        self.body = (
            nn.GRU(dim, HIDDEN, batch_first=True)
            if recurrent
            else nn.Sequential(
                nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 28), nn.Tanh()
            )
        )
        self.head = nn.Linear(HIDDEN if recurrent else 28, 2)

    def forward(self, x):
        return self.head(self.body(x)[0] if self.recurrent else self.body(x))


def read(folder, split):
    seqs = defaultdict(list)
    with (folder / f"{split}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            seq = seqs[row["episode"]]
            if int(row["event"]) != len(seq):
                raise ValueError("Unexpected event order")
            if (
                seq
                and int(row["step"]) == int(seq[-1]["step"]) + 1
                and row["previous_action"] != seq[-1]["target"]
            ):
                raise ValueError("Misaligned previous action")
            seq.append(row)
    return list(seqs.values())


def batch(seqs, features):
    # previous_action and the other history fields come from the expert.
    # The GRU starts each sequence at zero and never sees later steps.
    x = pad_sequence(
        [torch.tensor([[float(r[c]) for c in features] for r in s]) for s in seqs],
        batch_first=True,
    )
    y = pad_sequence(
        [torch.tensor([int(r["target"]) for r in s]) for s in seqs],
        batch_first=True,
        padding_value=-100,
    )
    return x.sign() * x.abs().log1p(), y


def fit(seqs, features, recurrent):
    torch.manual_seed(SEED)
    x, y = batch(seqs, features)
    valid = x[y != -100]
    center = valid.mean(0)
    scale = valid.std(0).clamp_min(1e-5)
    x = (x - center) / scale
    model = Policy(len(features), recurrent)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=-100
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(epoch=epoch + 1, loss=loss.item()))
    return model.eval(), center, scale, losses


@torch.inference_mode()
def evaluate(seqs, features, models):
    x, y = batch(seqs, features)
    probs = {
        name: model((x - center) / scale).softmax(-1)[:, :, 1].tolist()
        for name, (model, center, scale, _) in models.items()
    }
    out = []
    for i, seq in enumerate(seqs):
        # Simple history baseline: start with K=2, then copy the last observed
        # prefill streak that led the expert to choose decode.
        last = 2
        for j, row in enumerate(seq):
            streak = int(row["prefill_streak"])
            action = int(row["target"])
            out.append(
                dict(
                    episode=row["episode"],
                    event=j,
                    step=row["step"],
                    target=action,
                    p_decode=probs["gru"][i][j],
                    gru=int(probs["gru"][i][j] >= 0.5),
                    mlp=int(probs["mlp"][i][j] >= 0.5),
                    always_p=0,
                    **{f"k{k}": int(streak >= k) for k in (1, 2, 4, 8)},
                    last_streak=int(streak >= last),
                )
            )
            if action and streak > 0:
                last = streak
    return out


def metrics(split, rows, model):
    tp = sum(r[model] and r["target"] for r in rows)
    fp = sum(r[model] and not r["target"] for r in rows)
    fn = sum(not r[model] and r["target"] for r in rows)
    tn = len(rows) - tp - fp - fn
    return dict(
        split=split,
        model=model,
        n=len(rows),
        accuracy=(tp + tn) / len(rows),
        decode_precision=tp / max(1, tp + fp),
        decode_recall=tp / max(1, tp + fn),
        decode_f1=2 * tp / max(1, 2 * tp + fp + fn),
        macro_f1=tp / max(1, 2 * tp + fp + fn) + tn / max(1, 2 * tn + fp + fn),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def main(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    features = json.loads((folder / "features.json").read_text())
    train = read(folder, "train")
    ids = sorted({s[0]["workload_id"] for s in train})
    random.Random(SEED).shuffle(ids)
    cv = []

    def models(seqs):
        return {n: fit(seqs, features, n == "gru") for n in ["gru", "mlp"]}

    for i in range(4):
        held = set(ids[i::4])
        valid = [s for s in train if s[0]["workload_id"] in held]
        rest = [s for s in train if s[0]["workload_id"] not in held]
        cv.extend(evaluate(valid, features, models(rest)))
        print("Completed fold", i + 1, flush=True)
    trained = models(train)
    model, center, scale, losses = trained["gru"]
    save(folder / "train_loss.csv", losses)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            center=center,
            scale=scale,
            features=features,
            hidden=HIDDEN,
            epochs=EPOCHS,
            seed=SEED,
            transform="signed_log1p",
        ),
        folder / "gru_v1.pt",
    )
    print(
        "GRU parameters",
        sum(p.numel() for p in model.parameters()),
        "loss",
        losses[0],
        losses[-1],
        flush=True,
    )
    test = read(folder, "test")
    metrics_rows = []
    for split, rows in [
        ("group_cv", cv),
        ("round4", evaluate(test, features, trained)),
    ]:
        save(folder / f"{split}_predictions.csv", rows)
        for name in ("always_p", "k1", "k2", "k4", "k8", "last_streak", "mlp", "gru"):
            result = metrics(split, rows, name)
            metrics_rows.append(result)
            print(
                split,
                name,
                *[
                    round(result[k], 4)
                    for k in [
                        "accuracy",
                        "decode_precision",
                        "decode_recall",
                        "decode_f1",
                        "macro_f1",
                    ]
                ],
            )
    save(folder / "metrics.csv", metrics_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
