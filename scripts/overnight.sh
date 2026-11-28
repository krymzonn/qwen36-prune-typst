#!/usr/bin/env bash
# Run inside halo-rocm while the clean-v1 base eval is already running.
set -euo pipefail
cd /workspace
mkdir -p logs
exec 9>logs/overnight.lock
flock -n 9 || { echo "An overnight queue is already active."; exit 1; }

wait_eval() {
    local name=$1
    # Match the Python command, not this queue or a terminal displaying its log.
    local pattern="^([^[:space:]]*/)?python3[[:space:]]+(-u[[:space:]]+)?[^[:space:]]*04_eval_typst[.]py[[:space:]].*--run-name[[:space:]]+${name}([[:space:]]|$)"
    while pgrep -f "$pattern" >/dev/null; do sleep 5; done
}

check_report() {
    python3 - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

name, adapter = sys.argv[1:]
report = json.loads(Path(f"results/{name}.json").read_text())
if not (report["run_name"] == name and report["eval_protocol"] == "clean-v1"
        and report["model"] == "/artifacts/qwen36-pruned-base"
        and report["adapter"] == (adapter or None) and len(report["results"]) == 25
        and report["max_new_tokens"] == 1024):
    sys.exit(f"Incomplete or unexpected report: {name}")
print(f'{name}: compile={report["compile_rate"]:.1%}, loss={report["completion_loss"]:.3f}', flush=True)
PY
}

eval_adapter() {
    local name=$1 adapter=$2
    wait_eval "$name"
    if [[ ! -e "results/$name.json" ]]; then
        python3 -u scripts/04_eval_typst.py --adapter "$adapter" --run-name "$name"
    fi
    check_report "$name" "$adapter"
}

base=pruned40-base-clean-v1
echo "Waiting for the current base eval; its output stays in its original terminal."
wait_eval "$base"
check_report "$base" ""
# Allow an immediately following command in the original shell to start.
sleep 5
eval_adapter pruned40-recovered-clean-v1 /artifacts/pruned40-recovery

adapter=/artifacts/pruned40-recovery-500
if [[ ! -e "$adapter" ]]; then
    python3 -u scripts/05_train_trl.py --max-steps 500 --max-length 384 \
        --accumulation 4 --output "$adapter"
fi
python3 - "$adapter" <<'PY'
import json
import sys
from pathlib import Path

adapter = Path(sys.argv[1])
report = json.loads((adapter / "training.json").read_text())
if not (report["model"] == "/artifacts/qwen36-pruned-base" and report["max_steps"] == 500
        and report["accumulation"] == 4 and report["max_length"] == 384):
    sys.exit(f"Unexpected training configuration in {adapter}")
PY
cp "$adapter/training.json" results/pruned40-training500.json
eval_adapter pruned40-recovered500-clean-v1 "$adapter"
echo "Overnight queue complete."
