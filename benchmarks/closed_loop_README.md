# Closed-loop GRU experiment

Run from the repository root in Linux or WSL with the Chitu environment
active. The CPU model check requires PyTorch and NumPy.

```bash
set -o pipefail
mkdir -p ~/chitu-experiment-logs
nvidia-smi
python benchmarks/check_online_gru.py
```

Keep GPU 0 and port 21002 available. The runner starts and stops Chitu for
each policy block. It uses Qwen2.5-0.5B-Instruct in
`~/models/Qwen2.5-0.5B-Instruct`, one GPU, Triton attention, paged KV,
batch size 32, maximum sequence length 4096, prefill chunk size 2048 and
prefix caching off. It loads the seed 290 checkpoints under
`benchmarks/gru_models`. No separate server or training process is needed.

## Short check

```bash
python -u benchmarks/run_workload_sweep.py --closed-loop --preset smoke --repeats 1 --seed 290 --out ~/chitu-gru-smoke-v2
python benchmarks/report_closed_loop.py ~/chitu-gru-smoke-v2
python benchmarks/check_online_gru.py --live ~/chitu-gru-smoke-v2
```

The 12 short trials check the pipeline. The short prompts can lead to zero
Decode votes. For a stronger test with 8 existing requests and 32 long
arrivals, run the following separately.

```bash
bash benchmarks/run_k_bounded.sh --cohort 8 --long-tokens 2048 --interval 0.05 --count 32 --output-tokens 1024 tf0 tf50
```

This command runs control, single and train for each GRU. It prints its
temporary result directory at startup. The train name refers to a stream
of arriving requests. Both checkpoints remain frozen.

## Matched comparison

```bash
python -u benchmarks/run_workload_sweep.py --closed-loop --preset full --repeats 3 --seed 290 --out ~/chitu-gru-full-v2 2>&1 | tee -a ~/chitu-experiment-logs/gru-full-v2.log
python benchmarks/report_closed_loop.py ~/chitu-gru-full-v2
python benchmarks/check_online_gru.py --live ~/chitu-gru-full-v2
```

An optional pilot uses `--preset pilot --repeats 1` and a separate output
directory. Repeating an identical command resumes exported trials. Use a
fresh directory after changing weights or code. Do not run sweeps in parallel.

The full grid crosses cohort sizes 2, 4, 8, 12, raw prompt lengths 256,
512, 1024, 2048 and intervals 25, 50, 100, 200 ms. Each cohort request
generates 1024 tokens. Each trial injects 32 one-token requests after a
0.2 s delay following cohort readiness. The chat template adds tokens.
The six policies are PF, FCFS, K=1, K=4, TF0 and TF50. Within each repeat they share a shuffled workload order. Policy
blocks rotate. The full sweep has 1,152 trials and 192 matched groups.

## Reading the data

- `matched_results.csv` contains one row per policy per fully matched trial.
- `policy_summary.csv` averages completed repeats for each workload and policy.
- `scheduler_steps.csv` records post-injection decisions. Blank GRU fields
  indicate no prediction. Positive margin favors Decode. The runner uses
  the original 0.5 threshold at every eligible event.
- The report shows median changes relative to paired PF trials. It also compares each GRU directly with K=1 and K=4 for the same workload and repeat. A constrained
  win requires a shorter maximum streaming gap, p95 TTFT at most 110% of PF
  and throughput at least 90% of PF. Streaming content gaps approximate ITL.
- GRU microseconds include feature assembly inside the callback, normalization,
  forward pass and decision. They exclude shared trace collection, history
  bookkeeping outside the callback and disk writes. Amortized time divides
  total callback time by all recorded post-injection steps.

## Scope

Only the probe launcher installs the live policy. The standard Chitu entry
point retains its configured scheduler. GRU inference runs synchronously
on CPU only when both phases compete at the highest priority after Decode
history exists. A new cohort starts with zero hidden state when the pool
empties or previous request IDs disappear. The policy updates history from
the actual batch and host interval. KV length is estimated under the original
single-GPU, non-speculative workload assumptions. The benchmark uses bounded
request streams and imposes no fixed K or extra confidence gate on GRU runs.
It provides no starvation guarantee for unbounded arrivals.

## Training from local traces

The [sequence builder](build_gru_sequences.py) extracts 12 features at each
contention event. The reference actions come from a policy chosen for the
whole trial. They do not establish the best action at each individual step.
The [training loop](gru_feedback.py) fits a 16-unit GRU with different
teacher forcing probabilities. The [CPU implementation](online_gru.py)
uses the same normalization and gate order.

To retrain, collect two independent fixed-policy sweeps. The builder takes
rounds 2 and 3 from the first sweep and the later repeat from the second
for evaluation. Both cover the same workload grid.

```bash
train=~/chitu-k-train
test=~/chitu-k-test
out=~/chitu-gru-training
python benchmarks/run_workload_sweep.py --preset full --repeats 3 --out "$train"
python benchmarks/run_workload_sweep.py --preset full --repeats 1 --out "$test"
python benchmarks/build_gru_sequences.py --train "$train" --test "$test" --out "$out"
python benchmarks/build_feedback_history.py "$out" --train "$train" --test "$test"
python benchmarks/gru_feedback.py "$out"
python benchmarks/summarize_gru_feedback.py "$out"
```

Training writes new checkpoints to `$out`. The server continues to load
the bundled TF0 and TF50 weights until you replace them explicitly.
