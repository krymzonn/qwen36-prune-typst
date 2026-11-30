#!/usr/bin/env python3
"""Probe, train, and evaluate Goodfire-Div-40 and EXPERT-TIE on Run B's data contract."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import mkdtemp
import time

from recovery_checkpoints import checkpoints, publish_json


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


def check_smoke(control, resumed):
    """Compare every saved LoRA/router tensor as well as the actual microbatch and LR sequences."""
    from safetensors.torch import load_file
    import torch

    a, b = (read(path / "training.json") for path in (control, resumed))
    require(b["resume_steps"] == [2] and b["global_step"] == 4, "Smoke did not resume step 2 → 4")
    require(len(a["batch_trace"]) == 16 and a["batch_trace"] == b["batch_trace"], "Microbatch order changed")
    require(len(a["lr_trace"]) == 4 and a["lr_trace"] == b["lr_trace"], "Learning-rate schedule changed")
    expected, actual = (load_file(str(path / "adapter_model.safetensors")) for path in (control, resumed))
    require(expected.keys() == actual.keys(), "Saved adapter keys changed")
    require(sum(t.numel() for t in expected.values()) == a["trainable_parameters"],
            "Smoke adapter does not cover all trainable parameters")
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, atol=0, rtol=0, msg=lambda m: f"{name}: {m}")
    print(f"{resumed.name}: resume smoke passed (step 2 → 4; batches, LR, all adapter tensors match)", flush=True)


def run_queue(lock, args):
    pinned, controls = preflight()
    if args.resume_run:
        run = args.resume_run.resolve()
        require(run.parent == ARTIFACTS and run.name.startswith("runb-") and run.is_dir(),
                "--resume-run must be an existing /artifacts/runb-* directory")
    else:
        run = Path(mkdtemp(prefix="smoke-runb-" if args.smoke_test else "runb-", dir=ARTIFACTS))
    print(f"Artifact directory: {run}", flush=True)
    arms = (("goodfire-div40", GOODFIRE, [], 11386880),
            ("experttie", FREQ, ["--stage3-bias", "-2.5"], 19256320))

    def invoke(script, *flags, output, checkpointed=False):
        for attempt in range(args.max_retries + 1):
            cmd = [sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, flags)]
            saved = checkpoints(output) if checkpointed else []
            if saved:
                cmd.extend(["--resume-from-checkpoint", str(saved[-1])])
            try:
                subprocess.run(cmd, cwd=ROOT, check=True, pass_fds=(lock.fileno(),))
                return
            except subprocess.CalledProcessError as exc:
                if exc.returncode not in (-signal.SIGBUS, -signal.SIGSEGV, -signal.SIGABRT):
                    raise
                if output.exists():  # publication finished; caller still validates the product
                    return
                if attempt == args.max_retries:
                    raise
                saved = checkpoints(output) if checkpointed else []
                origin = saved[-1].name if saved else "the beginning of this stage"
                print(f"{script} died with {signal.Signals(-exc.returncode).name}. "
                      f"Retry {attempt + 1}/{args.max_retries} from {origin} in 30 seconds.", flush=True)
                time.sleep(30)

    def train(base, stage, dest, steps, *extra, interval=0):
        invoke("05_train_trl.py", "--model", base, "--output", dest, "--max-length", 1024,
               "--cohort-limit", 384, "--target-format", "bare", "--accumulation", 4,
               "--max-steps", steps, "--checkpoint-steps", interval, *stage, *extra,
               output=dest, checkpointed=bool(interval))

    if args.smoke_test:
        for name, base, stage, _ in arms:
            if args.smoke_test not in ("both", name):
                continue
            control, resumed = run / f"{name}-control", run / name
            flags = ("--expected-data", PREFLIGHT, "--smoke-trace")
            train(base, stage, control, 4, *flags)
            train(base, stage, resumed, 4, *flags, "--stop-after-checkpoint", interval=2)
            require(not resumed.exists() and len(checkpoints(resumed)) == 1, "Smoke interruption failed")
            train(base, stage, resumed, 4, *flags, interval=2)
            check_smoke(control, resumed)
        return

    # Length probes select full-length examples only. The full cohort hash applies to training.
    for name, base, stage, params in arms:
        probe = run / f"{name}-probe"
        if not probe.exists():
            train(base, stage, probe, 2, "--length-probe")
        meta = read(probe / "training.json")
        require(meta["length_probe"] and meta["output"] == str(probe)
                and meta["model"] == str(base) and meta["revision"] == pinned["revision"]
                and meta["stage3_bias"] == (-2.5 if stage else None) and meta["trainable_parameters"] == params
                and (meta["max_length"], meta["cohort_limit"], meta["target_format"], meta["accumulation"],
                     meta["max_steps"]) == (1024, 384, "bare", 4, 2), f"Unexpected probe: {probe}")
        peak = meta["peak_gpu_bytes_allocated"] / 2**30
        print(f"{name}: full-length probe passed, peak allocated {peak:.2f} GiB", flush=True)

    for name, base, stage, params in arms:
        adapter = run / name
        prefix = f"{name}-ctx1024-bare-500-{run.name}"
        if not adapter.exists():
            train(base, stage, adapter, 500, "--expected-data", PREFLIGHT, interval=50)
        training = read(adapter / "training.json")
        bias = -2.5 if stage else None
        require(all(training[k] == v for k, v in pinned["1024-bare"].items())
                and training["revision"] == pinned["revision"] and training["model"] == str(base)
                and training["stage3_bias"] == bias and training["trainable_parameters"] == params
                and not training["length_probe"] and training["output"] == str(adapter)
                and (adapter / "adapter_model.safetensors").is_file() and (adapter / "adapter_config.json").is_file()
                and (training["max_steps"], training["accumulation"], training["max_length"],
                     training["cohort_limit"], training["target_format"]) == (500, 4, 1024, 384, "bare"),
                f"Unexpected training manifest: {adapter}")
        summary = RESULTS / f"{prefix}-training.json"
        if summary.exists():
            require(read(summary) == training, f"Training summary disagrees with {adapter}: {summary}")
        else:
            publish_json(summary, training)

        rows = []
        for offset, size, suffix in SLICES:
            label = f"{prefix}-clean-v1{suffix}"
            output = RESULTS / f"{label}.json"
            if not output.exists():
                invoke("04_eval_typst.py", "--model", base, "--adapter", adapter, *stage,
                       "--run-name", label, "--offset", offset, "--samples", size, "--max-new-tokens", 1024,
                       output=output)
            report = read(output)
            ref = controls[suffix]
            require(report["model"] == str(base) and report["adapter"] == str(adapter)
                    and report["stage3_bias"] == bias and all(report[k] == ref[k] for k in PROTOCOL)
                    and pairs(report) == pairs(ref), f"Evaluation does not match Run B: {label}")
            rows.extend(report["results"])
        print(f"{name}: {sum(r['compile_pass'] for r in rows)}/100 compiled, "
              f"{sum(r['rendered_nonempty'] for r in rows)}/100 nonempty, "
              f"{sum(r['at_token_limit'] for r in rows)}/100 at cap", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-run", type=Path, help="Continue this existing /artifacts/runb-* queue")
    mode.add_argument("--smoke-test", nargs="?", const="both", choices=("both", "goodfire-div40", "experttie"),
                      help="Compare interrupted and uninterrupted 4-step training, then exit (default: both arms)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Automatic retries per child on SIGBUS/SIGSEGV/SIGABRT (default %(default)s; 0 disables)")
    args = parser.parse_args()
    if args.max_retries < 0:
        parser.error("--max-retries must be nonnegative")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "overnight.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another GPU queue holds logs/overnight.lock")
        run_queue(lock, args)


if __name__ == "__main__":
    main()
