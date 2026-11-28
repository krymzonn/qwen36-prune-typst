#!/usr/bin/env bash
# Start in halo-rocm after the current GPU eval. Resume completed stages by their manifests.
set -euo pipefail
cd /workspace
mkdir -p logs results
exec 9>logs/overnight.lock
flock -n 9 || { echo "Another GPU queue is active"; exit 1; }
base=/artifacts/qwen36-pruned-base
smoke=/artifacts/expert-tie-smoke
adapter=/artifacts/expert-tie-recovery-500
sanity=results/experttie-sanity.json
if [[ ! -e "$sanity" ]]; then
    python3 -u scripts/06_experttie_check.py --model "$base"
fi
bias=$(python3 - "$sanity" "$base" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
if report["model"] != sys.argv[2] or report["selected_bias"] is None:
    sys.exit("Step-zero sanity check did not pass; inspect results/experttie-sanity.json")
print(report["selected_bias"])
PY
)
echo "$(date -Is) Stage 3 sibling bias: $bias"

train() {
    local output=$1 steps=$2 accumulation=$3
    shift 3
    if [[ ! -e "$output" ]]; then
        python3 -u scripts/05_train_trl.py --model "$base" --stage3-bias "$bias" \
            --max-steps "$steps" --accumulation "$accumulation" --max-length 384 --output "$output" "$@"
    fi
    python3 - "$output" "$base" "$bias" "$steps" "$accumulation" <<'PY'
import json, sys
from pathlib import Path
out, base, bias, steps, accumulation = sys.argv[1:]
d = json.loads((Path(out) / "training.json").read_text())
control = json.loads(Path("results/pruned40-training500.json").read_text())
if not (d["model"] == base and d["stage3_bias"] == float(bias) and d["max_steps"] == int(steps)
        and d["accumulation"] == int(accumulation)
        and all(d[k] == control[k] for k in ("dataset", "revision", "eligible_rows", "max_length"))):
    sys.exit(f"Unexpected training manifest: {out}")
PY
}
evaluate() {
    local name=$1 offset=$2 recovery=${3:-}
    local flags=()
    if [[ -n "$recovery" ]]; then flags+=(--adapter "$recovery"); fi
    if [[ ! -e "results/$name.json" ]]; then
        python3 -u scripts/04_eval_typst.py --model "$base" --stage3-bias "$bias" "${flags[@]}" \
            --run-name "$name" --offset "$offset" --samples 25 --max-new-tokens 1024
    fi
    python3 - "$name" "$base" "$bias" "$offset" "$recovery" <<'PY'
import json, sys
from pathlib import Path
name, base, bias, offset, recovery = sys.argv[1:]
suffix = "-next25" if offset == "25" else ""
report, control = [json.loads(Path(f"results/{n}.json").read_text()) for n in (name, f"pruned40-base-clean-v1{suffix}")]
if not (report["model"] == base and report["adapter"] == (recovery or None) and report["stage3_bias"] == float(bias)
        and all(report[k] == control[k] for k in ("revision", "eval_protocol", "max_new_tokens", "reference_loss_token_limit"))
        and [r["prompt_key"] for r in report["results"]] == [r["prompt_key"] for r in control["results"]]):
    sys.exit(f"Unexpected evaluation manifest: {name}")
print(f'{name}: compile={report["compile_rate"]:.0%}, nonempty={report["rendered_nonempty_rate"]:.0%}, loss={report["completion_loss"]:.3f}')
PY
}

train "$smoke" 1 1 --save-roundtrip-probe
python3 -u scripts/06_experttie_check.py --model "$base" --verify-adapter "$smoke"
evaluate experttie-base-clean-v1 0
train "$adapter" 500 4
cp "$adapter/training.json" results/experttie-training500.json
evaluate experttie-recovered500-clean-v1 0 "$adapter"
python3 - <<'PY'
import json
from pathlib import Path
results = Path("results")
combined = {}
for name in ("experttie-base-clean-v1", "experttie-recovered500-clean-v1"):
    report = json.loads((results / f"{name}.json").read_text())
    combined[name] = report["borrowing"]
(results / "experttie_borrowing.json").write_text(json.dumps(combined, indent=2) + "\n")
PY
evaluate experttie-recovered500-clean-v1-next25 25 "$adapter"
echo "$(date -Is) EXPERT-TIE queue complete."
