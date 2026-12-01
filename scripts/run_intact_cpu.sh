#!/usr/bin/env bash
# Run inside halo-rocm: intact by default, or compare the two unrecovered expert selections.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$#:${1:-}" in
    0:) queue=intact-bf16-cpu ;;
    1:--compare-pruning) queue=compare-pruning-cpu ;;
    *) echo "Usage: $0 [--compare-pruning]" >&2; exit 2 ;;
esac
mkdir -p logs results
exec >>"logs/$queue-queue.log" 2>&1
# Both modes use the same lock so their CPU timings do not overlap.
exec 9>>logs/intact-bf16-cpu.lock
flock -n 9 || { echo "Another CPU baseline evaluation is active"; exit 1; }
export OMP_NUM_THREADS=24

evaluate() {
    local model=$1 prefix=$2 offset=$3 samples=$4 suffix=$5
    local name="$prefix-clean-v1$suffix"
    if [[ -f "results/$name.json" ]]; then
        echo "$(date -Is) Checking saved $name"
    else
        echo "$(date -Is) Starting $name"
        python3 -u scripts/04_eval_typst.py --model "$model" --device cpu \
            --offset "$offset" --samples "$samples" --max-new-tokens 1024 \
            --run-name "$name" 2>&1 | tee -a "logs/$name.log"
    fi

    PYTHONPATH=scripts python3 - "$name" "$model" "$offset" "$samples" "$suffix" <<'PY'
from pathlib import Path
import sys

from run_b_two_arm import PROTOCOL, pairs, read

name, model, offset, samples, suffix = sys.argv[1:]
results = Path("results")
report = read(results / f"{name}.json")
control = read(results / f"freq40-ctx1024-bare-500-clean-v1{suffix}.json")
if not (report["run_name"] == name and report["model"] == model and report["device"] == "cpu"
        and report["adapter"] is None and report["stage3_bias"] is None
        and report["offset"] == int(offset) and len(report["results"]) == report["samples"] == int(samples)
        and all(report[k] == control[k] for k in PROTOCOL) and pairs(report) == pairs(control)):
    sys.exit(f"Incompatible CPU evaluation: results/{name}.json")
print(f"{name}: matched {samples} prompts; compiled={report['compile_rate']:.0%}, "
      f"nonempty={report['rendered_nonempty_rate']:.0%}")
PY
}

evaluate_model() {
    local model=$1 prefix=$2 label=$3
    evaluate "$model" "$prefix" 0 25 ""
    evaluate "$model" "$prefix" 25 25 "-next25"
    evaluate "$model" "$prefix" 50 50 "-last50"
    echo "$(date -Is) $label CPU evaluation complete: 100 matched prompts."
}

if [[ $# == 0 ]]; then
    evaluate_model /models/qwen3.6 intact-bf16-cpu Intact
else
    evaluate_model /artifacts/qwen36-pruned-base freq40-base-bf16-cpu Freq-40
    evaluate_model /artifacts/qwen36-goodfire-div40 goodfire-div40-base-bf16-cpu Goodfire-Div-40
fi
