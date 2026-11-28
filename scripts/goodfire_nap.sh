#!/usr/bin/env bash
# Start inside halo-rocm. Completed stages are reused only after checking their manifests.
set -euo pipefail
cd /workspace
mkdir -p logs results
exec 9>logs/overnight.lock
flock -n 9 || { echo "Another GPU queue holds logs/overnight.lock"; exit 1; }
base=/artifacts/qwen36-goodfire-div40
adapter=/artifacts/goodfire-div40-recovery-500
desc=extra-sources/qwen-experts.json
echo "$(date -Is) Goodfire-Div-40: automated selection, no overrides"
if [[ ! -e "$base" ]]; then
    OPENBLAS_NUM_THREADS=1 python3 -u scripts/03_prune.py \
        --goodfire "$desc" --keep 40 --output "$base"
fi
python3 - "$base" "$desc" <<'PY'
import hashlib, json, sys
from pathlib import Path

p = json.loads((Path(sys.argv[1]) / "pruning.json").read_text())
s = json.loads(Path("results/goodfire_div40_selection.json").read_text())
if not (s["method"] == p["method"] == "goodfire-div40-v1" and not s["overrides"]
        and s["descriptor_sha256"] == hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
        and s["original_expert_ids"] == p["original_expert_ids"] and p["parameters"] == 7463826048):
    sys.exit("Unexpected Goodfire selection or checkpoint")
print(f'{sum(s["changes_per_layer"])} replacements; retained assignment fraction {p["mean_retained_assignment_fraction"]:.4f}')
PY

evaluate() {
    local name=$1 comparison=$2 recovery=${3:-}
    local flags=()
    if [[ -n "$recovery" ]]; then flags+=(--adapter "$recovery"); fi
    if [[ ! -e "results/$name.json" ]]; then
        python3 -u scripts/04_eval_typst.py --model "$base" "${flags[@]}" \
            --offset 0 --samples 25 --max-new-tokens 1024 --run-name "$name"
    fi
    python3 - "$name" "$comparison" "$base" "$recovery" <<'PY'
import json, sys
from pathlib import Path

name, comparison, base, adapter = sys.argv[1:]
report, control = [json.loads(Path(f"results/{n}.json").read_text()) for n in (name, comparison)]
keys = ("eval_protocol", "revision", "max_new_tokens", "system_prompt", "enable_thinking", "reference_loss_token_limit")
if not (report["model"] == base and report["adapter"] == (adapter or None)
        and all(report[k] == control[k] for k in keys) and len(report["results"]) == 25
        and [r["prompt_key"] for r in report["results"]] == [r["prompt_key"] for r in control["results"]]):
    sys.exit(f"Unexpected eval configuration or prompts: {name}")
print(f'{name}: compile={report["compile_rate"]:.0%}, nonempty={report["rendered_nonempty_rate"]:.0%}, loss={report["completion_loss"]:.3f}')
PY
}

evaluate goodfire-div40-base-clean-v1 pruned40-base-clean-v1
if [[ ! -e "$adapter" ]]; then
    python3 -u scripts/05_train_trl.py --model "$base" --max-steps 500 \
        --max-length 384 --accumulation 4 --output "$adapter"
fi
python3 - "$base" "$adapter" <<'PY'
import json, sys
from pathlib import Path

base, adapter = sys.argv[1:]
report = json.loads((Path(adapter) / "training.json").read_text())
control = json.loads(Path("results/pruned40-training500.json").read_text())
keys = ("max_steps", "max_length", "accumulation", "dataset", "revision", "eligible_rows", "trainable_parameters")
if not (report["model"] == base and all(report[k] == control[k] for k in keys)):
    sys.exit("Unexpected recovery configuration")
PY
cp "$adapter/training.json" results/goodfire-div40-training500.json
evaluate goodfire-div40-recovered500-clean-v1 pruned40-recovered500-clean-v1 "$adapter"
echo "$(date -Is) Goodfire queue complete."
