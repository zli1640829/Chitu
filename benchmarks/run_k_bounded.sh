#!/usr/bin/env bash
# Run from WSL with the Chitu virtual environment active.
set -euo pipefail
bench=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$(dirname "$bench")${PYTHONPATH:+:$PYTHONPATH}"
model=Qwen2.5-0.5B-Instruct
port=21002
url="http://127.0.0.1:$port"
jobs=
if [[ ${1:-} == --jobs ]]; then
    jobs=$(realpath "$2")
    [[ -s "$jobs" && $# == 3 ]] || exit 2
    shift 2
    result=$(mktemp -d "$(dirname "$jobs")/block-XXXXXXXX")
else
    result=$(mktemp -d "$HOME/chitu-k-XXXXXXXX")
fi
exec > >(tee "$result/experiment.log") 2>&1
incomplete=0
echo "Results: $result"
workload=()
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --cohort|--long-tokens|--interval|--count|--output-tokens|--delay)
            workload+=("$1" "${2:?Missing workload value}")
            shift 2 ;;
        *) echo "Unknown workload option: $1" >&2; exit 2 ;;
    esac
done
policies=("$@")
if (( ! ${#policies[@]} )); then
    policies=(pf fcfs 1 2 4 8)
fi
stop_server() {
    if [[ -n ${pid:-} ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
run_mode() {
    local mode=$1 attempt prefix
    for attempt in 1 2 3 4; do
        prefix="attempts/$mode-$attempt"
        echo "$policy $mode attempt $attempt/4"
        if python "$bench/scheduler_probe_client.py" --url "$url" --model "$model" \
            --mode "$mode" --out "$prefix.json" "${workload[@]}" 2>&1 | tee "$prefix.log" &&
            python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["summary"]["valid_run"])' "$prefix.json"; then
            cp "$prefix.json" "$mode.json"
            return
        fi
        echo "Invalid attempt: $PWD/$prefix.log"
        if (( attempt < 4 )); then sleep 2; fi
    done
    echo "$policy $mode failed after four attempts" | tee "$mode.invalid"
    incomplete=1
}
trap stop_server EXIT
trap 'exit 130' INT TERM
for policy in "${policies[@]}"; do
    scorer=request_preset,prefill_first,fcfs
    bound=null
    extra=()
    case "$policy" in
        pf) ;;
        fcfs) scorer=request_preset,fcfs ;;
        1|2|4|8) bound=$policy ;;
        tf0|tf50) extra=(--gru "$policy") ;;
        *) echo "Expected pf, fcfs, 1, 2, 4, 8, tf0 or tf50" >&2; exit 2 ;;
    esac
    mkdir "$result/$policy"
    cd "$result/$policy"
    python -c "import socket; socket.create_server(('127.0.0.1', $port)).close()"
    echo "Starting $policy in $PWD"
    python -m torch.distributed.run --standalone --nproc_per_node=1 \
        "$bench/scheduler_probe_server.py" "${extra[@]}" models="$model" \
        "models.ckpt_dir=$HOME/models/$model" infer.tp_size=1 infer.pp_size=1 \
        infer.dp_size=1 infer.cache_type=paged infer.attn_type=triton \
        infer.max_batch_size=32 infer.max_seq_len=4096 infer.prefill_chunk_size=2048 \
        infer.enable_prefix_caching=False serve.host=127.0.0.1 serve.port="$port" \
        "scheduler.type=\"$scorer\"" scheduler.max_consecutive_prefills="$bound" \
        >server.log 2>&1 &
    pid=$!
    deadline=$((SECONDS + 300))
    until curl -fsS --max-time 2 "$url/v1/models" >models.json 2>/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            tail -40 server.log
            exit 1
        fi
        sleep 1
    done
    if [[ -n $jobs ]]; then
        offset=0
        while read -r trial cohort tokens interval count output <&3; do
            [[ $trial =~ ^r[0-9]+-w[0-9]+$ ]] || exit 2
            kill -0 "$pid"
            echo "$trial $policy cohort=$cohort prompt=$tokens interval=$interval"
            mkdir -p "$result/$trial/$policy/attempts"
            cd "$result/$trial/$policy"
            workload=(--cohort "$cohort" --long-tokens "$tokens" --interval "$interval"
                      --count "$count" --output-tokens "$output")
            run_mode train
            # Allow any in-flight host iteration to finish before taking the offset.
            sleep 2
            traces=("$result/$policy"/scheduler_probe.*.jsonl)
            [[ ${#traces[@]} == 1 && -s ${traces[0]} ]] || exit 1
            if [[ -f train.json ]]; then
                python "$bench/scheduler_probe_export.py" "$result/$trial" \
                    --out "$result/$trial" --train-offset "$offset"
            fi
            offset=$(stat -c %s "${traces[0]}")
        done 3<"$jobs"
        stop_server
        continue
    fi
    mkdir attempts
    for mode in control single train; do
        run_mode "$mode"
    done
    sleep 2
    stop_server
    if [[ -f control.invalid && -f single.invalid && -f train.invalid ]]; then
        continue
    fi
    traces=(scheduler_probe.*.jsonl)
    [[ ${#traces[@]} == 1 && -s ${traces[0]} ]] || exit 1
    for mode in control single train; do
        [[ -f $mode.invalid ]] && continue
        python "$bench/scheduler_probe_analyze.py" --trace "${traces[0]}" \
            --client "$mode.json" >"$mode-schedule.json"
    done
    if [[ -f train.json ]]; then
        python "$bench/scheduler_probe_stall.py" --trace "${traces[0]}" \
            --client train.json --out train-stall >stall.log
        grep 'longest_consecutive_prefill' train-schedule.json
    fi
    python "$bench/scheduler_probe_export.py" "$result" --out "$result"
done
if [[ -n $jobs && $incomplete == 1 ]]; then exit 3; fi
exit "$incomplete"
