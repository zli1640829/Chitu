"""Offline workload-level policy selection. Fit and evaluate in separate commands."""

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

POLICIES = ("pf", "fcfs", "1", "2", "4", "8")
FEATURES = ["cohort", "target_prompt_tokens", "interval_ms"]
METRICS = [
    "decode_content_gap_max_ms",
    "decode_content_gap_p95_ms",
    "decode_content_gap_p99_ms",
    "injected_ttft_p95_ms",
    "output_tokens_per_second",
]
GRID = sorted(
    itertools.product([2, 4, 8, 12], [256, 512, 1024, 2048], [25, 50, 100, 200])
)
PARAMS = dict(max_depth=3, min_samples_leaf=4, random_state=290)


def load(root, repeats):
    rows = defaultdict(dict)
    with (root / "matched_results.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            rep = int(r["repeat"])
            if rep not in repeats:
                continue
            c, t = int(r["cohort"]), int(r["target_prompt_tokens"])
            ms = float(r["target_interval_s"]) * 1000
            w = (c, t, int(ms))
            p = r["policy"]
            vals = [float(r[m]) for m in METRICS]
            if not (
                ms.is_integer()
                and w in GRID
                and p in POLICIES
                and rep not in rows[w, p]
                and r["workload_id"] == f"c{c}-p{t}-ms{int(ms)}"
                and r["mode"] == "train"
                and r["model"] == "Qwen2.5-0.5B-Instruct"
                and r["valid_run"] == "True"
                and int(r["failed_requests"]) == 0
                and int(r["active_decode_at_injection"]) == c
                and int(r["injected_count"]) == 32
                and int(r["output_tokens"]) == 1024
                and float(r["delay_s"]) == 0.2
                and all(math.isfinite(v) and v > 0 for v in vals)
            ):
                raise ValueError(f"Unexpected or duplicate row: {w}, {p}, {rep}")
            rows[w, p][rep] = vals
    data = {}
    for w in GRID:
        data[w] = {}
        for p in POLICIES:
            if set(rows[w, p]) != set(repeats):
                raise ValueError(f"Missing measurements for {w} {p}")
            data[w][p] = [mean(v) for v in zip(*rows[w, p].values())]
    return data


def feasible(group, p):
    return group[p][3] <= 1.1 * group["pf"][3] and group[p][4] >= 0.9 * group["pf"][4]


def label(group):
    # PF is always feasible and wins ties. FCFS is a comparison only.
    return min(
        (p for p in POLICIES if p != "fcfs" and feasible(group, p)),
        key=lambda p: group[p][0],
    )


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(data, predictions, out, name):
    actual = [label(data[w]) for w in GRID]
    details = []
    for w, p, y in zip(GRID, predictions, actual):
        group = data[w]
        details.append(
            dict(
                **dict(zip(FEATURES, w)),
                target=y,
                predicted=p,
                meets_constraints=feasible(group, p),
                **dict(zip(METRICS, group[p])),
                pf_max_ms=group["pf"][0],
                k1_max_ms=group["1"][0],
            )
        )
    save(out / f"{name}_predictions.csv", details)
    print(name, "labels", Counter(actual), "predictions", Counter(predictions))
    results = []
    for policy, choices in (
        [("tree", predictions)]
        + [(p, [p] * len(GRID)) for p in POLICIES]
        + [("oracle", actual)]
    ):
        scores = [data[w][p] for w, p in zip(GRID, choices)]
        row = dict(
            policy=policy,
            correct=sum(a == b for a, b in zip(actual, choices)),
            feasible=sum(feasible(data[w], p) for w, p in zip(GRID, choices)),
            **{m: mean(v) for m, v in zip(METRICS, zip(*scores))},
        )
        results.append(row)
        print(
            policy,
            row["correct"],
            row["feasible"],
            *[round(row[m], 2) for m in METRICS],
        )
    save(out / f"{name}_metrics.csv", results)


def predict(node, w):
    while "policy" not in node:
        node = node[
            (
                "left"
                if w[FEATURES.index(node["feature"])] <= node["threshold"]
                else "right"
            )
        ]
    return node["policy"]


def fit(data, out):
    import sklearn
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.model_selection import KFold, cross_val_predict

    y = [label(data[w]) for w in GRID]
    model = DecisionTreeClassifier(**PARAMS)
    # Each row represents one unique workload, with the two repeats averaged.
    folds = KFold(n_splits=5, shuffle=True, random_state=290)
    pred = cross_val_predict(model, GRID, y, cv=folds).tolist()
    report(data, pred, out, "cv")
    model.fit(GRID, y)
    tree = model.tree_

    def encode(i):
        if tree.children_left[i] == -1:
            return dict(
                policy=str(model.classes_[tree.value[i][0].argmax()]),
                samples=int(tree.n_node_samples[i]),
            )
        return dict(
            feature=FEATURES[tree.feature[i]],
            threshold=float(tree.threshold[i]),
            left=encode(tree.children_left[i]),
            right=encode(tree.children_right[i]),
        )

    rules = encode(0)
    if [predict(rules, w) for w in GRID] != model.predict(GRID).tolist():
        raise RuntimeError("Exported rules disagree with fitted tree")
    (out / "model.json").write_text(
        json.dumps(
            dict(
                sklearn=sklearn.__version__,
                parameters=PARAMS,
                features=FEATURES,
                training_rounds=[2, 3],
                ttft_ratio_limit=1.1,
                throughput_ratio_floor=0.9,
                tree=rules,
            ),
            indent=2,
        )
    )
    text = export_text(model, feature_names=FEATURES)
    (out / "rules.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(load(args.data, [2, 3]), args.out)
    else:
        # Round 4 was collected as a separate one-repeat sweep.
        rules = json.loads((args.out / "model.json").read_text())["tree"]
        choices = [predict(rules, w) for w in GRID]
        report(load(args.data, [1]), choices, args.out, "round4")
