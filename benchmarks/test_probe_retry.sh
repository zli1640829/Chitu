#!/usr/bin/env bash
set -eu
export HOME=$(mktemp -d)
function curl { return 0; }
function sleep { return 0; }
function python {
    case "$1" in
        -m) return 0 ;;
        */scheduler_probe_client.py)
            echo trace >scheduler_probe.mock.jsonl
            case "$9" in
                *control-1*) return 1 ;;
                *single*) echo '{"summary":{"valid_run":false}}' > "$9" ;;
                *) echo '{"summary":{"valid_run":true}}' > "$9" ;;
            esac ;;
        */scheduler_probe_analyze.py) echo longest_consecutive_prefill ;;
        */scheduler_probe_*) return 0 ;;
        -c) if [[ $2 != *create_server* ]]; then command python "$@"; fi ;;
        *) return 2 ;;
    esac
}
export -f curl sleep python
status=0
bash benchmarks/run_k_bounded.sh pf fcfs || status=$?
test "$status" = 1
for p in "$HOME"/chitu-k-*/{pf,fcfs}; do
    test -f "$p/attempts/control-2.json"
    test -f "$p/single.invalid"
    test ! -f "$p/single.json"
    test -f "$p/train.json"
done
echo TEST_PASSED
