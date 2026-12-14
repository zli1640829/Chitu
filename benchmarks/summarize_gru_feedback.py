"""Summarize fixed-timeline scheduled sampling and verify the first-decision counts."""

import csv
import sys
from pathlib import Path
from statistics import mean, stdev


def load(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(folder):
    rows = load(folder / "round4_metrics.csv")
    stats = []
    for tf in [100, 75, 50, 25, 0]:
        for mode in ("expert", "self"):
            models = sorted(
                [r for r in rows if r["variant"] == f"TF{tf}" and r["history"] == mode],
                key=lambda r: r["seed"],
            )
            assert len(models) == 5
            for r in models:
                assert (
                    sum(
                        int(r[k])
                        for k in [
                            "first_decode_exact",
                            "first_decode_early",
                            "first_decode_late",
                            "first_decode_missed",
                        ]
                    )
                    == int(r["first_decode_n"])
                    == 20
                )
                assert int(r["first_n"]) == 38
            result = dict(tf=tf, history=mode)
            for k in [
                "first_event_accuracy",
                "first_accuracy",
                "first_decode_recall",
                "first_decode_exact",
                "first_decode_early",
                "first_decode_late",
                "first_decode_missed",
                "false_decode_no_target",
                "first_tp",
                "first_fp",
                "early_decode_episodes",
                "overall_accuracy",
                "decode_f1",
                "later_accuracy",
                "exact_episodes",
            ]:
                values = [float(r[k]) for r in models]
                result[k] = mean(values)
                result[k + "_sd"] = stdev(values)
            stats.append(result)
            print(
                tf,
                mode,
                *[
                    round(result[k], 4)
                    for k in (
                        "first_event_accuracy",
                        "first_accuracy",
                        "first_accuracy_sd",
                        "first_decode_recall",
                        "first_decode_exact",
                        "first_decode_early",
                        "first_decode_late",
                        "first_decode_missed",
                        "false_decode_no_target",
                        "first_tp",
                        "first_fp",
                        "overall_accuracy",
                        "decode_f1",
                        "later_accuracy",
                    )
                ],
            )
            if mode == "self":
                print(
                    "by seed",
                    [(r["first_correct"], r["first_decode_exact"]) for r in models],
                )
    with (folder / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
