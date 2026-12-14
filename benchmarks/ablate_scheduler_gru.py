"""Paired 2x2 GRU ablation on the V1 expert trajectories. No scheduler changes."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn

from train_policy_tree import save
from train_scheduler_gru import Policy, batch, read, metrics, EPOCHS, SEED, HIDDEN

VARIANTS = {
    "V1": (False, False),
    "V2-A": (True, False),
    "V2-B": (False, True),
    "V2-C": (True, True),
}


class ContextPolicy(Policy):
    def __init__(self, dim, ctx_dim):
        # Initialize the shared GRU and head first to match V1 for each seed.
        super().__init__(dim, True)
        self.encoder = nn.Sequential(
            nn.Linear(ctx_dim, 32), nn.ReLU(), nn.Linear(32, HIDDEN), nn.Tanh()
        )

    def forward(self, x, c):
        h0 = self.encoder(c).unsqueeze(0)
        return self.head(self.body(x, h0)[0])


def load_context(folder, split):
    with (folder / f"{split}_context.csv").open() as f:
        reader = csv.DictReader(f)
        cols = [k for k in reader.fieldnames if k not in ("episode", "history_count")]
        return cols, {r["episode"]: [float(r[k]) for k in cols] for r in reader}


def first(seq, field):
    return next((j for j, r in enumerate(seq) if int(r[field]) > 0), -1)


def prepare(seqs, features, contexts):
    x, y = batch(seqs, features)
    c = torch.tensor([contexts[s[0]["episode"]] for s in seqs], dtype=torch.float32)
    c = c.sign() * c.abs().log1p()
    weights = (y != -100).float()
    for i, s in enumerate(seqs):
        j = first(s, "prefill_streak")
        if j >= 0:
            weights[i, j] = 5
            weights[i, j + 1 : min(j + 3, len(s))] = 2
    return x, y, c, weights


def fit(data, variant, seed):
    x, y, c, weights = data
    embed, weighted = VARIANTS[variant]
    torch.manual_seed(seed)
    valid = x[y != -100]
    norm = dict(
        center=valid.mean(0),
        scale=valid.std(0).clamp_min(1e-5),
        ctx_center=c.mean(0),
        ctx_scale=c.std(0).clamp_min(1e-5),
    )
    x = (x - norm["center"]) / norm["scale"]
    c = (c - norm["ctx_center"]) / norm["ctx_scale"]
    model = ContextPolicy(x.size(-1), c.size(-1)) if embed else Policy(x.size(-1), True)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for epoch in range(EPOCHS):
        opt.zero_grad()
        logits = model(x, c) if embed else model(x)
        loss = nn.functional.cross_entropy(
            logits.flatten(0, 1),
            y.flatten(),
            ignore_index=-100,
            reduction="none" if weighted else "mean",
        )
        if weighted:
            loss = (loss * weights.flatten()).sum() / weights.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(dict(variant=variant, epoch=epoch + 1, loss=loss.item()))
    return model.eval(), norm, losses


@torch.inference_mode()
def predict(model, norm, data):
    x, _, c, _ = data
    x = (x - norm["center"]) / norm["scale"]
    c = (c - norm["ctx_center"]) / norm["ctx_scale"]
    logits = model(x, c) if isinstance(model, ContextPolicy) else model(x)
    return logits.softmax(-1)[:, :, 1].tolist()


def score(seqs, probs, split, seed, variant):
    records = []
    early = exact = 0
    for seq, pp in zip(seqs, probs):
        j = first(seq, "prefill_streak")
        d = first(seq, "target")
        preds = [int(p >= 0.5) for p in pp[: len(seq)]]
        early += any(preds[: d if d >= 0 else len(seq)])
        exact += all(p == int(r["target"]) for r, p in zip(seq, preds))
        for t, r in enumerate(seq):
            records.append(
                dict(
                    split=split,
                    variant=variant,
                    episode=r["episode"],
                    event=t,
                    target=int(r["target"]),
                    pred=preds[t],
                    p_decode=pp[t],
                    first_critical=int(t == j),
                    first_expert_decode=int(t == d),
                    after_prefill=int(int(r["prefill_streak"]) > 0),
                )
            )
    m = metrics(split, records, "pred")
    first_rows = [r for r in records if r["first_critical"]]
    f = metrics(split, first_rows, "pred")
    drows = [r for r in records if r["first_expert_decode"]]
    later = [r for r in records if r["after_prefill"] and not r["first_critical"]]

    def correct(rows):
        return sum(r["target"] == r["pred"] for r in rows)

    summary = dict(
        split=split,
        seed=seed,
        variant=variant,
        episodes=len(seqs),
        first_event_accuracy=correct([r for r in records if r["event"] == 0])
        / len(seqs),
        first_n=len(first_rows),
        first_correct=correct(first_rows),
        first_accuracy=f["accuracy"],
        first_tp=f["tp"],
        first_fp=f["fp"],
        first_fn=f["fn"],
        first_tn=f["tn"],
        first_decode_n=len(drows),
        first_decode_hits=correct(drows),
        first_decode_recall=correct(drows) / len(drows),
        early_decode_episodes=early,
        later_accuracy=correct(later) / len(later),
        overall_accuracy=m["accuracy"],
        decode_f1=m["decode_f1"],
        exact_episodes=exact,
    )
    return summary, records


def main(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    features = json.loads((folder / "features.json").read_text())
    train = read(folder, "train")
    cols, ctx = load_context(folder, "train")
    ids = sorted({s[0]["workload_id"] for s in train})
    random.Random(SEED).shuffle(ids)
    reports = []
    predictions = []
    losses = []
    cv = {v: [] for v in VARIANTS}
    held_seqs = []
    for i in range(4):
        held = set(ids[i::4])
        valid = [s for s in train if s[0]["workload_id"] in held]
        rest = [s for s in train if s[0]["workload_id"] not in held]
        held_seqs.extend(valid)
        a = prepare(rest, features, ctx)
        b = prepare(valid, features, ctx)
        for v in VARIANTS:
            model, norm, _ = fit(a, v, SEED)
            cv[v].extend(predict(model, norm, b))
        print("Fold", i + 1, flush=True)
    for v in VARIANTS:
        row, details = score(held_seqs, cv[v], "group_cv", SEED, v)
        reports.append(row)
        predictions.extend(details)
    a = prepare(train, features, ctx)
    fitted = {}
    for seed in range(SEED, SEED + 5):
        for v in VARIANTS:
            model, norm, loss = fit(a, v, seed)
            fitted[seed, v] = (model, norm)
            if seed == SEED:
                losses.extend(loss)
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        variant=v,
                        norm=norm,
                        features=features,
                        context=cols,
                        seed=seed,
                        hidden=HIDDEN,
                        epochs=EPOCHS,
                        transform="signed_log1p",
                    ),
                    folder / f"{v}.pt",
                )
        print("Trained", seed, flush=True)
    test = read(folder, "test")
    testcols, tc = load_context(folder, "test")
    if cols != testcols:
        raise ValueError("Context mismatch")
    b = prepare(test, features, tc)
    for (seed, v), (model, norm) in fitted.items():
        row, details = score(test, predict(model, norm, b), "round4", seed, v)
        reports.append(row)
        if seed == SEED:
            predictions.extend(details)
    save(folder / "metrics.csv", reports)
    save(folder / "predictions.csv", predictions)
    save(folder / "loss.csv", losses)
    for r in reports:
        print(
            r["split"],
            r["seed"],
            r["variant"],
            *[
                r[k]
                for k in (
                    "first_correct",
                    "first_decode_hits",
                    "first_fp",
                    "early_decode_episodes",
                    "exact_episodes",
                )
            ],
            round(r["overall_accuracy"], 4),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
