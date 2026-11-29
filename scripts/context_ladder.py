"""Run A (original targets) then B (bare targets), each from Freq-40 on the frozen cohort."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE = "/artifacts/qwen36-pruned-base"


def read(path):
    return json.loads(path.read_text())


def main():
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    pinned = RESULTS / "context-preflight.json"
    control = read(RESULTS / "pruned40-training500.json")
    with (logdir / "overnight.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def run(script, *args):
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                           check=True, pass_fds=(lock.fileno(),))

        for arm, fmt in (("A", "original"), ("B", "bare")):
            name = f"freq40-ctx1024-{fmt}-500"
            adapter = Path("/artifacts") / name
            expected = read(pinned)[f"1024-{fmt}"]
            print(f"Run {arm}: {name}", flush=True)
            if not adapter.exists():
                run("05_train_trl.py", "--model", BASE, "--max-steps", 500, "--accumulation", 4,
                    "--max-length", 1024, "--cohort-limit", 384, "--target-format", fmt,
                    "--expected-data", pinned, "--output", adapter)
            training = read(adapter / "training.json")
            if not (training["model"] == BASE and training["target_format"] == fmt
                    and training["max_length"] == 1024 and training["cohort_limit"] == 384
                    and training["stage3_bias"] is None and not training["length_probe"]
                    and all(training[k] == v for k, v in expected.items())
                    and all(training[k] == control[k] for k in (
                        "max_steps", "accumulation", "revision", "eligible_rows", "trainable_parameters"))):
                raise ValueError(f"Incompatible training manifest: {adapter}")
            (RESULTS / f"{name}-training.json").write_text(json.dumps(training, indent=2) + "\n")
            all_rows = []
            for offset, size, suffix in ((0, 25, ""), (25, 25, "-next25"), (50, 50, "-last50")):
                label = f"{name}-clean-v1{suffix}"
                out = RESULTS / f"{label}.json"
                if not out.exists():
                    run("04_eval_typst.py", "--model", BASE, "--adapter", adapter, "--run-name", label,
                        "--offset", offset, "--samples", size, "--max-new-tokens", 1024)
                report = read(out)
                reference = read(RESULTS / f"pruned40-recovered500-clean-v1{suffix}.json")
                pairs = list(zip(report["results"], reference["results"], strict=True))
                if not (report["adapter"] == str(adapter) and report["model"] == BASE
                        and len(pairs) == size and report["offset"] == offset
                        and all(report[k] == reference[k] for k in ("revision", "system_prompt",
                            "max_new_tokens", "eval_protocol", "reference_loss_token_limit", "enable_thinking"))
                        and all((a["prompt_key"], a["loss_tokens"]) == (b["prompt_key"], b["loss_tokens"])
                                for a, b in pairs)):
                    raise ValueError(f"Mismatched evaluation: {out}")
                all_rows.extend(report["results"])
            if len({r["prompt_key"] for r in all_rows}) != 100:
                raise ValueError("Expected 100 distinct prompts")
            print(f"Run {arm} complete: {sum(r['compile_pass'] for r in all_rows)}/100 compiled; "
                  f"{sum(r['rendered_nonempty'] for r in all_rows)}/100 rendered nonempty; "
                  f"{sum(r['at_token_limit'] for r in all_rows)}/100 at cap.", flush=True)


if __name__ == "__main__":
    main()
