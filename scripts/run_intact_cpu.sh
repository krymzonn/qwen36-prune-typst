#!/usr/bin/env bash
# Run inside halo-rocm. Each complete clean-v1 slice can be reused on restart.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results
exec >>logs/intact-bf16-cpu-queue.log 2>&1
exec 9>>logs/intact-bf16-cpu.lock
flock -n 9 || { echo "Another intact CPU evaluation is active"; exit 1; }
export OMP_NUM_THREADS=24
model=/models/qwen3.6

evaluate() {
    local offset=$1 samples=$2 suffix=$3
    local name="intact-bf16-cpu-clean-v1$suffix"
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
    sys.exit(f"Incompatible intact CPU evaluation: results/{name}.json")
print(f"{name}: matched {samples} prompts; compiled={report['compile_rate']:.0%}, "
      f"nonempty={report['rendered_nonempty_rate']:.0%}")
PY
}

evaluate 0 25 ""
evaluate 25 25 "-next25"
evaluate 50 50 "-last50"
echo "$(date -Is) Intact CPU evaluation complete: 100 matched prompts."
