"""Scheduled sampling for the V1 GRU. Offline replay uses the recorded clock."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn

from train_policy_tree import save
from train_scheduler_gru import Policy, batch, read, EPOCHS, SEED
from ablate_scheduler_gru import score

RATIOS = (100, 75, 50, 25, 0)


def history(folder, split):
    with (folder / f"{split}_history.csv").open() as f:
        return {
            (r["episode"], int(r["event"])): (
                float(r["prior_competition_host_ms"]),
                json.loads(r["forced_decode_ms"]),
            )
            for r in csv.DictReader(f)
        }


def prepare(seqs, features, records):
    x, y = batch(seqs, features)
    lookup = []
    for seq in seqs:
        rows = []
        for j, r in enumerate(seq):
            cost, forced = records[r["episode"], j]
            prev = seq[j - 1] if j else r
            gap = int(r["step"]) - int(prev["step"]) - 1 if j else 0
            assert len(forced) == (min(8, gap) if j else 8)
            rows.append(
                [
                    gap,
                    (int(r["snapshot_ns"]) - int(prev["snapshot_ns"])) / 1e6,
                    float(r["since_decode_ms"]),
                    int(r["ready_decode"]) * 12 / 1024,
                    float(r["decode_kv_mib_est"]),
                    cost,
                    len(forced),
                    *forced,
                    *([0.0] * (8 - len(forced))),
                ]
            )
        lookup.append(torch.tensor(rows))
    aux = nn.utils.rnn.pad_sequence(lookup, batch_first=True)
    idx = [
        features.index(k)
        for k in (
            "prefill_streak",
            "since_decode_ms",
            "recent_decode_host_ms",
            "decode_kv_mib_est",
            "previous_action",
        )
    ]
    return x, y, aux, idx


def rollout(model, data, norm, ratio, generator=None, check=False, decision=None):
    x, y, aux, idx = data
    if decision is not None and ratio != 0:
        raise ValueError("Decision overrides require self-feedback replay")
    n, t = y.shape
    mean, std = norm
    fixed = (x - mean) / std
    if ratio == 100 and not check:
        return model(fixed)
    teacher = torch.rand(t, n, generator=generator) < ratio / 100
    hidden = None
    outputs = []
    columns = torch.arange(8)
    h = aux[:, 0, 7:]
    kv = aux[:, 0, 4]
    for j in range(t):
        inp = fixed[:, j].clone()
        a = aux[:, j]
        if j == 0:
            streak = torch.zeros(n)
            age = a[:, 2]
            prev = torch.ones(n)
        else:
            # Advance the reconstructed history with the previous sampled action.
            # Noncompetitive intervening steps in these traces were all Decode.
            gap, dt, observed_age, unit, _, cost, count = a[:, :7].unbind(1)
            kv = kv + (gap + act) * unit
            prev = torch.where(gap > 0, 1.0, act)
            streak = (1 - prev) * (streak + 1)
            age = torch.where(gap > 0, observed_age, dt + (1 - act) * age)
            h = torch.where(
                act[:, None].bool(), torch.cat((h[:, 1:], cost[:, None]), 1), h
            )
            # Keep recorded time slots, even when the action in a slot changes.
            h = torch.cat((h, a[:, 7:]), 1).gather(1, columns + count.long()[:, None])
        state = torch.stack((streak, age, h.mean(1), kv, prev), dim=1)
        if check:
            mask = y[:, j] != -100
            torch.testing.assert_close(
                state[mask].log1p(), x[mask, j][:, idx], atol=1e-5, rtol=1e-5
            )
        inp[:, idx] = (state.log1p() - mean[idx]) / std[idx]
        out, hidden = model.body(inp[:, None, :], hidden)
        logits = model.head(out[:, 0])
        outputs.append(logits)
        if decision is None:
            pred = (logits[:, 1].detach() >= logits[:, 0].detach()).float()
        else:
            # Feed the action actually taken back into the next decision.
            pred = decision(j, streak, logits.detach()).float()
        act = torch.where(teacher[j], y[:, j].clamp_min(0).float(), pred)
    return torch.stack(outputs, dim=1)


def fit(data, seed, ratio):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    x, y, _, _ = data
    valid = x[y != -100]
    norm = (valid.mean(0), valid.std(0).clamp_min(1e-5))
    model = Policy(x.shape[-1], True)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for epoch in range(EPOCHS):
        opt.zero_grad()
        logits = rollout(model, data, norm, ratio, generator)
        loss = nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=-100
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(dict(epoch=epoch + 1, tf=ratio, seed=seed, loss=loss.item()))
    return model.eval(), norm, losses


@torch.inference_mode()
def evaluate(model, data, norm, verify=False):
    if verify:
        # Padded suffixes have no corresponding scheduling state or loss.
        valid = data[1] != -100
        torch.testing.assert_close(
            rollout(model, data, norm, 100, check=True)[valid],
            rollout(model, data, norm, 100)[valid],
            atol=1e-5,
            rtol=1e-5,
        )
    return {
        mode: rollout(model, data, norm, ratio).softmax(-1)[:, :, 1].tolist()
        for mode, ratio in (("expert", 100), ("self", 0))
    }


def summarize(seqs, probs, split, seed, ratio, mode):
    row, details = score(seqs, probs, split, seed, f"TF{ratio}")
    row["history"] = mode
    exact_first = late = miss = early = no_decode_fp = 0
    for seq, pp in zip(seqs, probs):
        truth = next((j for j, r in enumerate(seq) if int(r["target"])), None)
        guess = next((j for j, p in enumerate(pp[: len(seq)]) if p >= 0.5), None)
        if truth is None:
            no_decode_fp += guess is not None
        elif guess is None:
            miss += 1
        elif guess == truth:
            exact_first += 1
        elif guess < truth:
            early += 1
        else:
            late += 1
    row.update(
        first_decode_exact=exact_first,
        first_decode_early=early,
        first_decode_late=late,
        first_decode_missed=miss,
        false_decode_no_target=no_decode_fp,
    )
    for r in details:
        r["history"] = mode
    return row, details


def main(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    features = json.loads((folder / "features.json").read_text())
    train = read(folder, "train")
    rec = history(folder, "train")
    data = prepare(train, features, rec)
    models = {}
    losses = []
    for seed in range(SEED, SEED + 5):
        for ratio in RATIOS:
            model, norm, curve = fit(data, seed, ratio)
            models[seed, ratio] = model, norm
            losses.extend(curve)
            if seed == SEED:
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        center=norm[0],
                        scale=norm[1],
                        features=features,
                        tf_percent=ratio,
                        seed=seed,
                        transform="signed_log1p",
                    ),
                    folder / f"TF{ratio}.pt",
                )
        print("trained seed", seed, flush=True)
    save(folder / "loss.csv", losses)
    test = read(folder, "test")
    testdata = prepare(test, features, history(folder, "test"))
    reports = []
    predictions = []
    for (seed, ratio), (model, norm) in models.items():
        for mode, probs in evaluate(
            model, testdata, norm, seed == SEED and ratio == 100
        ).items():
            row, details = summarize(test, probs, "round4", seed, ratio, mode)
            reports.append(row)
            if seed == SEED:
                predictions.extend(details)
    save(folder / "round4_metrics.csv", reports)
    save(folder / "round4_predictions.csv", predictions)
    ids = sorted({s[0]["workload_id"] for s in train})
    random.Random(SEED).shuffle(ids)
    held_seqs = []
    cv = {(r, m): [] for r in RATIOS for m in ("expert", "self")}
    for i in range(4):
        held = set(ids[i::4])
        valid = [s for s in train if s[0]["workload_id"] in held]
        rest = [s for s in train if s[0]["workload_id"] not in held]
        held_seqs.extend(valid)
        a = prepare(rest, features, rec)
        b = prepare(valid, features, rec)
        for ratio in RATIOS:
            model, norm, _ = fit(a, SEED, ratio)
            for mode, probs in evaluate(model, b, norm, ratio == 100).items():
                cv[ratio, mode].extend(probs)
        print("fold", i + 1, flush=True)
    cvrows = []
    for (ratio, mode), probs in cv.items():
        row, _ = summarize(held_seqs, probs, "group_cv", SEED, ratio, mode)
        cvrows.append(row)
    save(folder / "group_cv_metrics.csv", cvrows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
