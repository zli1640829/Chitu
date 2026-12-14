# Minimal prefill interference probes

## Collect workloads for a decision tree

Use a dedicated GPU and the same WSL environment, checkpoint and port as the
fixed K runner below. Run one command at a time from the repository root.

```bash
python benchmarks/run_workload_sweep.py --preset smoke --out ~/chitu-k-smoke
python benchmarks/run_workload_sweep.py --preset pilot --out ~/chitu-k-pilot
python benchmarks/run_workload_sweep.py --preset full --repeats 3 --out ~/chitu-k-full --dry-run
python benchmarks/run_workload_sweep.py --preset full --repeats 3 --out ~/chitu-k-full
```

The smoke check uses two policies and shortened requests. Keep it separate.
Pilot covers eight workloads once. Full crosses 2, 4, 8 or 12 active streams
with 256, 512, 1024 or 2048 raw prompt tokens and 25, 50, 100 or 200 ms between
sends. Pilot and full use 1024 output tokens per initial stream and 32 new
one-token requests. Only the sustained injection mode runs. A slow arrival
schedule can outlast the original streams. Check the traces for actual overlap.

Each repeat shuffles workloads with a fixed seed and reuses the same order
for all policies. Policies rotate across repeats. One server handles a block
of workloads under a single policy. A successful trial publishes its own
CSV files before the next trial starts. Repeat the same command to resume.
Use a fresh directory if the model, machine, code or experiment plan changes.

The root contains the plan and four CSVs. After each block, workload_results
lists valid trials, matched_results includes only complete policy comparisons
within a repeat, and policy_summary averages metrics across all planned repeats
per workload and policy. The final scheduler_steps file joins to matched_results
on run_id and policy within a sweep. The raw trace is under the block's policy
folder. Each trial directory contains client attempts and per-trial exports.

For a workload-level classifier, define the objective and constraints before
assigning one winning K per workload. Use cohort, target_prompt_tokens and
target_interval_s as candidate inputs. Keep all repeats and policies for a
workload_id in the same split. Outcome metrics and post-decision queue statistics
would leak information. The full grid gives 64 distinct workload settings.

## Fixed K experiment on WSL

Activate the Chitu environment and run from the repository root:

```bash
bash benchmarks/run_k_bounded.sh 2
bash benchmarks/run_k_bounded.sh pf fcfs 1 2 4 8
```

Each invocation creates a new directory under the Linux home directory. Each
policy gets its own server, log, trace, three client reports and schedule
summaries. The train workload also has a stall report and CSV timeline.
Use a fresh invocation for each repetition and vary policy order across runs.
The script expects Qwen2.5-0.5B-Instruct under ~/models and port 21002 free.

Use a dedicated server. The initial requests set Chitu's shared minimum batch
size to the cohort size. Warmup and injected requests use one. The client waits
for two content events from each stream before the delay. It checks for further
output from every stream after the first send (or the control timestamp).
These checks measure streaming overlap. Inspect the trace for GPU scheduling.

The runner logs to `experiment.log` and keeps individual attempts under each
policy's `attempts/` directory. A failed client or invalid measurement gets
up to three retries. Only the first valid attempt becomes the mode's JSON.
After four failures the runner writes a `.invalid` marker, skips that mode in
both CSVs, continues the remaining workloads and returns a nonzero exit code.
Server startup and trace analysis errors still stop the run.

### Collect workload features and outcomes

Pass workload overrides before the policies. For example, use a 100 ms
interarrival interval (10 requests/s) and four ongoing requests:

```bash
bash benchmarks/run_k_bounded.sh --cohort 4 --long-tokens 512 --interval 0.1 --count 32 pf fcfs 1 2 4 8
python benchmarks/scheduler_probe_export.py ~/chitu-k-RUN1 ~/chitu-k-RUN2 --out ~/fixed-k-dataset
```

Replace RUN1 and RUN2 with actual run suffixes. Only use new runs containing
pre-decision snapshots. The runner refreshes both CSVs at the run root after
each completed policy. The standalone exporter merges explicit run directories.

- `workload_results.csv` has one row per run, policy and mode. Queue and
  concurrency means weight each nonempty scheduling step equally, from injection
  to the final response. Actual send rate is (N-1) divided by the time between
  first and last client sends. Fewer than two sends leave rate fields blank.
- `scheduler_steps.csv` uses the same identifiers plus step. Queue length counts
  ready prefill tasks including partially processed prompts before admission
  and KV checks. Prompt lengths are full lengths. Decode counts are ready tasks.
  Sends in the trailing second use client timestamps, not server admission times.
  Schedule time excludes feature gathering and trace serialization.

For later training, match policies by workload parameters across repetitions.
Use the same reference policy and sampling window for workload features.
Avoid using the winning policy's post-decision queue, latency or throughput as
model inputs. K is the tested value; no optimal K is assigned by the exporter.

The policy uses scheduler.max_consecutive_prefills (null for both baselines).
Only successful prefill batches with a waiting top-priority decode count.
After K batches the scheduler tries decode with normal capacity checks. A
decode attempt resets the counter even if no batch fits. K bounds opportunities,
not the latency of an individual request. The probe counts all ready decodes,
so use equal request priorities for comparisons.

Check valid_run before comparing results. Throughput includes all output tokens
from the first measured request until the last finishes, excluding warmup.
Gaps above 100 ms are counted across streams, so one shared pause can count
eight times. Compare repeated runs on an otherwise idle GPU.

## Manual tracing with a separate Qwen3 setup

The following manual example uses a different model and sequence budget.
Use the automated runner above to reproduce the Qwen2.5 results.
Run on the GPU server from the repository root. The launcher wraps the standard
`Scheduler.schedule` and main-rank iteration; it does not change task ordering.
Use the same launcher for every comparison because tracing has overhead.

## 1. Start one GPU

Verify the actual GPU with `nvidia-smi`; do not assume the CSUG GPU model.
Use your existing working Chitu environment and local Qwen3 checkpoint.

```bash
torchrun --standalone --nproc_per_node=1 benchmarks/scheduler_probe_server.py \
  models=Qwen3-0.6B models.ckpt_dir=/absolute/path/to/Qwen3-0.6B \
  infer.tp_size=1 infer.pp_size=1 infer.dp_size=1 infer.cache_type=paged \
  float_16bit_variant=bfloat16 infer.max_seq_len=8192 infer.max_batch_size=32 \
  infer.prefill_chunk_size=2048 infer.enable_prefix_caching=False \
  'scheduler.type="request_preset,prefill_first,fcfs"'
```

Keep the resolved settings and server startup log. Each process writes
`scheduler_probe.<PID>.jsonl` in its working directory; the main-rank file is the
nonempty one. Trace rows are flushed approximately once per second. Stop the server
gracefully after the probes, and preserve the trace before restarting.

The batch limit must exceed the eight-request decode cohort. The repository's
default limit of eight can prevent new prefill admission while the cohort runs,
masking the contention this probe is intended to observe.

## 2. Run three small probes, sequentially

The client requires `aiohttp`. It warms up, starts eight long-output requests,
waits for all eight to emit content, then injects the selected traffic.
Injected requests generate only one output token to emphasize prefill work.

```bash
python benchmarks/scheduler_probe_client.py --mode control --out pf-control.json
python benchmarks/scheduler_probe_client.py --mode single --out pf-single.json
python benchmarks/scheduler_probe_client.py --mode train --out pf-train.json
```

- `control`: existing decode cohort only.
- `single`: one 2,048-token prompt after decode has started.
- `train`: 32 such prompts at a fixed 50 ms interval, independent of completions.

`active_decode_at_injection` should equal `cohort_size`; if not, increase
`--output-tokens` (and server sequence limit if necessary), or reduce `--delay`.
Check every request's usage and errors: requested output length alone does not
establish that EOS handling worked. Content-event intervals are an ITL proxy;
role-only and terminal events are excluded, but events may contain multiple tokens.
The prompt token targets exclude chat-template overhead and detokenization may
change exact lengths; inspect usage for actual lengths.

If the train has no overlap or no consecutive prefill, try `--interval 0.01`.
If the run exhausts memory or becomes heavily backlogged, lower `--count` or
increase the interval. Report these changes and apply identical settings to both
policies. Repeated prompt text is intentional; prefix caching must stay disabled.

Restart the server with the same settings except
`'scheduler.type="request_preset,fcfs"'`, then repeat with filenames
`fcfs-control.json`, `fcfs-single.json`, and `fcfs-train.json`.
This is the two-policy baseline, with no K-bound implementation.

## 3. Summarize each run

On the same server, after allowing the trace to flush:

```bash
python benchmarks/scheduler_probe_analyze.py \
  --trace scheduler_probe.MAIN_PID.jsonl --client pf-train.json > pf-train-summary.json
```

Repeat for the other files using their matching server trace. Client and server
must run on the same Linux/WSL instance and during the same boot because analysis
aligns `time.monotonic_ns()` timestamps. Keep both processes in the same time
namespace. Unix timestamps are retained only as log labels; latency calculations
and trace alignment never use them. Restart the server after updating the scripts.
The analyzers reject old timing formats instead of mixing clock domains. Old files
cannot recover missing monotonic timestamps and must be recollected.

Evidence supporting repeated-prefill interference is a larger decode content-gap
p95/max than control, together with
`longest_consecutive_prefill_with_ready_decode > 1`. A reduction under FCFS
strengthens the attribution but is not required for the mechanism to exist.
Inspect individual request event times and trace examples, not only aggregate p95.

A gap increase in `single` with a long prefill host step is only a clue about
individual execution duration. `host_step_ms` includes host work and is NOT a CUDA
event measurement. For a stronger follow-up, repeat the single probe under both
policies with `infer.prefill_chunk_size=null` and `--long-tokens 4096`, then compare
against a server using `infer.prefill_chunk_size=512`. Keep sequence limits and
memory sufficient. A longer prompt can require multiple chunks in the primary run.

## 4. Optional two-GPU test for the second issue

Requires two actual GPUs; one GPU cannot establish cross-rank waiting.
Start the same launcher with `--nproc_per_node=2`, `infer.dp_size=2`, and TP=PP=1.
Use `infer.prefill_chunk_size=4096` to retain a 2,048-token budget per DP rank:
this configuration is a global budget divided among DP ranks.
Keep the default prefill-first policy and repeat control/single/train, naming the
outputs `dp2-*.json`. Use the nonempty main-rank trace for analysis.

`empty_rank_steps_with_ready_decode_during_prefill > 0` means at least one DP rank
had a decode task passing `can_schedule()`, selected no task, while another rank
selected prefill. This supports the suspected type-selection restriction. It does
not prove that all resource constraints would permit decode, or measure GPU idle
time. A zero count is inconclusive: the request distribution may never produce an
asymmetric step. Try `--cohort 2 --mode single`, then `--cohort 4 --mode train`.

Removing the scorer alone is not a clean DP baseline: the outer multi-DP loop
still tries prefill before decode. Do not interpret a DP1-versus-DP2 throughput
comparison as an isolated test of scheduling policy.

## Send back

Send the six client JSON files, matching trace files (or summaries initially),
server command/config, GPU model/count, and any errors. For DP2 include its client
files and trace too. Three repeated runs with distinct filenames are useful if
the first result is marginal. No result from this probe establishes that mixed
prefill/decode batches would improve throughput; that requires a further baseline.
