#!/usr/bin/env python3
"""Probe, train, and evaluate Goodfire-Div-40 and EXPERT-TIE on Run B's data contract."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ARTIFACTS = Path("/artifacts")
FREQ = ARTIFACTS / "qwen36-pruned-base"
GOODFIRE = ARTIFACTS / "qwen36-goodfire-div40"
PREFLIGHT = RESULTS / "context-preflight.json"
SLICES = ((0, 25, ""), (25, 25, "-next25"), (50, 50, "-last50"))
PROTOCOL = ("offset", "samples", "dataset", "revision", "eval_protocol", "typst", "system_prompt",
            "max_new_tokens", "reference_loss_token_limit", "loss_chunk_tokens", "enable_thinking",
            "do_sample", "num_beams", "dtype", "attention", "experts")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(report):
    return [(row["prompt_key"], row["loss_tokens"]) for row in report["results"]]


def preflight():
    pinned = read(PREFLIGHT)
    require(pinned["1024-bare"]["eligible_rows"] == 767, "Expected the frozen 767-row cohort")
    sanity = read(RESULTS / "experttie-sanity.json")
    require(sanity["model"] == str(FREQ) and sanity["selected_bias"] == -2.5
            and sanity["revision"] == pinned["revision"], "Incompatible Stage 3 sanity report")

    for base in (FREQ, GOODFIRE):
        pruning = read(base / "pruning.json")
        require(pruning["parameters"] == 7463826048 and pruning["experts_per_layer"] == 40
                and pruning["top_k"] == 8, f"Unexpected pruning configuration: {base}")
        shards = set(read(base / "model.safetensors.index.json")["weight_map"].values())
        require(shards and all((base / name).is_file() for name in
                               (*shards, "config.json", "tokenizer.json")), f"Incomplete checkpoint: {base}")

    freq = read(FREQ / "pruning.json")
    good = read(GOODFIRE / "pruning.json")
    selection = read(RESULTS / "goodfire_div40_selection.json")
    require(not freq.get("method") and good["method"] == selection["method"] == "goodfire-div40-v1"
            and good["original_expert_ids"] == selection["original_expert_ids"],
            "Base checkpoints do not match the published selections")
    changes = [len(set(g) - set(f)) for g, f in
               zip(good["original_expert_ids"], freq["original_expert_ids"], strict=True)]
    require(changes == selection["changes_per_layer"] and sum(changes) == 374,
            "Goodfire and Freq-40 differ from the published slot comparison")

    require(shutil.which("typst") and shutil.which("pdftotext"), "Need typst and pdftotext on PATH")
    typst = subprocess.check_output(["typst", "--version"], text=True).strip()
    controls = {}
    for offset, size, suffix in SLICES:
        ref = read(RESULTS / f"freq40-ctx1024-bare-500-clean-v1{suffix}.json")
        require((ref["offset"], ref["samples"], len(ref["results"])) == (offset, size, size)
                and ref["typst"] == typst and ref["revision"] == pinned["revision"],
                f"Incompatible Run B reference slice at offset {offset}")
        controls[suffix] = ref
    require(len({key for ref in controls.values() for key, _ in pairs(ref)}) == 100,
            "Expected 100 distinct reference prompts")
    return pinned, controls


def run_queue(lock):
    pinned, controls = preflight()
    run = Path(mkdtemp(prefix="runb-", dir=ARTIFACTS))
    print(f"Artifact directory: {run}", flush=True)
    arms = (("goodfire-div40", GOODFIRE, [], 11386880),
            ("experttie", FREQ, ["--stage3-bias", "-2.5"], 19256320))

    def invoke(script, *args):
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                       cwd=ROOT, check=True, pass_fds=(lock.fileno(),))

    def train(base, stage, dest, steps, *extra):
        invoke("05_train_trl.py", "--model", base, "--output", dest, "--max-length", 1024,
               "--cohort-limit", 384, "--target-format", "bare", "--accumulation", 4,
               "--max-steps", steps, *stage, *extra)

    # Length probes select full-length examples only. The full cohort hash applies to training.
    for name, base, stage, _ in arms:
        probe = run / f"{name}-probe"
        train(base, stage, probe, 2, "--length-probe")
        peak = read(probe / "training.json")["peak_gpu_bytes_allocated"] / 2**30
        print(f"{name}: full-length probe passed, peak allocated {peak:.2f} GiB", flush=True)

    for name, base, stage, params in arms:
        adapter = run / name
        prefix = f"{name}-ctx1024-bare-500-{run.name}"
        train(base, stage, adapter, 500, "--expected-data", PREFLIGHT)
        training = read(adapter / "training.json")
        bias = -2.5 if stage else None
        require(all(training[k] == v for k, v in pinned["1024-bare"].items())
                and training["revision"] == pinned["revision"] and training["model"] == str(base)
                and training["stage3_bias"] == bias and training["trainable_parameters"] == params
                and not training["length_probe"], f"Unexpected training manifest: {adapter}")
        with (RESULTS / f"{prefix}-training.json").open("x") as out:
            out.write(json.dumps(training, indent=2) + "\n")

        rows = []
        for offset, size, suffix in SLICES:
            label = f"{prefix}-clean-v1{suffix}"
            invoke("04_eval_typst.py", "--model", base, "--adapter", adapter, *stage,
                   "--run-name", label, "--offset", offset, "--samples", size, "--max-new-tokens", 1024)
            report = read(RESULTS / f"{label}.json")
            ref = controls[suffix]
            require(report["model"] == str(base) and report["adapter"] == str(adapter)
                    and report["stage3_bias"] == bias and all(report[k] == ref[k] for k in PROTOCOL)
                    and pairs(report) == pairs(ref), f"Evaluation does not match Run B: {label}")
            rows.extend(report["results"])
        print(f"{name}: {sum(r['compile_pass'] for r in rows)}/100 compiled, "
              f"{sum(r['rendered_nonempty'] for r in rows)}/100 nonempty, "
              f"{sum(r['at_token_limit'] for r in rows)}/100 at cap", flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "overnight.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another GPU queue holds logs/overnight.lock")
        run_queue(lock)


if __name__ == "__main__":
    main()
