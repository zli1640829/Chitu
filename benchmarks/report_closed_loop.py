"""Audit matched trials and compare GRUs against PF and fixed K."""

import argparse
import csv
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median


def report(root):
    plan = json.loads((root / "plan.json").read_text())
    expected = len(plan["workloads"]) * plan["repeats"]
    groups = defaultdict(dict)
    with (root / "matched_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            group = groups[row["run_id"]]
            if row["policy"] in group or row["valid_run"] != "True":
                raise ValueError(f"Invalid or duplicate row in {row['run_id']}")
            group[row["policy"]] = row
    if len(groups) != expected or any(
        set(g) != set(plan["policies"]) for g in groups.values()
    ):
        raise ValueError(f"Expected {expected} complete groups, found {len(groups)}")
    print(f"{expected} matched trials per policy")
    gap = "decode_content_gap_max_ms"
    ttft = "injected_ttft_p95_ms"
    rate = "output_tokens_per_second"
    for policy in plan["policies"]:
        rows = [g[policy] for g in groups.values()]

        def ratios(key, baseline="pf"):
            return [
                float(g[policy][key]) / float(g[baseline][key]) for g in groups.values()
            ]

        gaps, delays, rates = ratios(gap), ratios(ttft), ratios(rate)
        wins = sum(
            g < 1 and t <= 1.1 and r >= 0.9 for g, t, r in zip(gaps, delays, rates)
        )
        print(
            f"{policy:>5}  median paired change vs PF  "
            f"max gap {median(gaps)-1:+.1%}  TTFT {median(delays)-1:+.1%}  "
            f"throughput {median(rates)-1:+.1%}  constrained wins {wins}/{expected}"
        )
        if policy not in ("tf0", "tf50"):
            continue
        for k in ("1", "4"):
            if k in plan["policies"]:
                print(
                    f"       median paired change vs K={k}  "
                    f"max gap {median(ratios(gap, k))-1:+.1%}  "
                    f"TTFT {median(ratios(ttft, k))-1:+.1%}  "
                    f"throughput {median(ratios(rate, k))-1:+.1%}"
                )
        times = []
        for row in rows:
            with (root / row["trial_dir"] / "scheduler_steps.csv").open(
                newline=""
            ) as f:
                for step in csv.DictReader(f):
                    if step["gru_us"]:
                        if not int(step["ready_decode_count"]) or not int(
                            step["prefill_queue_length"]
                        ):
                            raise ValueError("GRU ran without competing work")
                        times.append(float(step["gru_us"]))
        times.sort()
        if not times or len(times) != sum(int(r["gru_calls"]) for r in rows):
            raise ValueError(f"Missing or inconsistent GRU decisions for {policy}")
        print(
            f"       calls {len(times)}, Decode votes {sum(int(r['gru_decode_calls']) for r in rows)}, "
            f"action mismatches {sum(int(r['gru_overrides']) for r in rows)}, "
            f"trials without calls {sum(int(r['gru_calls']) == 0 for r in rows)}, "
            f"mean {mean(times):.1f} us, p95 {times[ceil(.95*len(times))-1]:.1f} us, "
            f"amortized {sum(times)/sum(int(r['steps']) for r in rows):.2f} us/step"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
