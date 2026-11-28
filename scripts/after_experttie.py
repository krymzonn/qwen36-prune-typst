"""Wait for the active EXPERT-TIE queue, then finish the paired clean-v1 evaluations."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FREQ = "/artifacts/qwen36-pruned-base"
GOODFIRE = "/artifacts/qwen36-goodfire-div40"
TIE_ADAPTER = "/artifacts/expert-tie-recovery-500"


def report(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def keys(data):
    return [row["prompt_key"] for row in data["results"]]


def main():
    jobs = [
        ("goodfire-div40-base-clean-v1-next25", GOODFIRE, None, 25),
        ("experttie-base-clean-v1-next25", FREQ, None, 25),
        ("pruned40-recovered500-clean-v1-last50", FREQ, "/artifacts/pruned40-recovery-500", 50),
        ("goodfire-div40-recovered500-clean-v1-last50", GOODFIRE, "/artifacts/goodfire-div40-recovery-500", 50),
        ("experttie-recovered500-clean-v1-last50", FREQ, TIE_ADAPTER, 50),
    ]
    with (ROOT / "logs/overnight.lock").open("a") as lock:
        print("Waiting for the EXPERT-TIE queue to release the GPU.", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = report("pruned40-base-clean-v1")
        second = report("pruned40-base-clean-v1-next25")
        bias = report("experttie-sanity")["selected_bias"]
        last_stage = RESULTS / "experttie-recovered500-clean-v1-next25.json"
        if not last_stage.exists():
            sys.exit("EXPERT-TIE stopped before its final report. Check logs/experttie.log; follow-up not started.")
        final = json.loads(last_stage.read_text())
        if (final["adapter"] != TIE_ADAPTER or final["stage3_bias"] != bias or keys(final) != keys(second)
                or len(keys(second)) != 25 or first["validation_size"] < 100):
            sys.exit("Unexpected prerequisite reports; follow-up not started.")
        seen = set(keys(first) + keys(second))
        last_keys = None
        for name, base, adapter, offset in jobs:
            count = 25 if offset == 25 else 50
            stage_bias = bias if name.startswith("experttie-") else None
            if not (RESULTS / f"{name}.json").exists():
                cmd = [sys.executable, "-u", str(ROOT / "scripts/04_eval_typst.py"), "--model", base,
                       "--run-name", name, "--offset", str(offset), "--samples", str(count),
                       "--max-new-tokens", "1024"]
                if adapter:
                    cmd.extend(["--adapter", adapter])
                if stage_bias is not None:
                    cmd.extend(["--stage3-bias", str(stage_bias)])
                print(f"Starting {name}", flush=True)
                subprocess.run(cmd, check=True, pass_fds=(lock.fileno(),))
            data = report(name)
            ids = keys(data)
            if (data["model"] != base or data["adapter"] != adapter or data.get("stage3_bias") != stage_bias
                    or data["offset"] != offset or len(ids) != count or any(data[k] != first[k] for k in
                    ("revision", "eval_protocol", "max_new_tokens", "reference_loss_token_limit", "system_prompt"))):
                sys.exit(f"Incompatible report: {name}")
            if offset == 25:
                if ids != keys(second):
                    sys.exit(f"Second-slice prompt mismatch: {name}")
            else:
                if seen.intersection(ids) or (last_keys is not None and ids != last_keys):
                    sys.exit(f"Final-slice prompt mismatch: {name}")
                last_keys = ids
            print(f'{name}: compiled={data["compile_rate"]:.0%}, nonempty={data["rendered_nonempty_rate"]:.0%}',
                  flush=True)
    print("Follow-up queue complete.", flush=True)


if __name__ == "__main__":
    main()
