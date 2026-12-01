"""Replay the Page 3 holdout checks from saved generations, the pinned corpus, and a tokenizer."""

import argparse
from difflib import unified_diff
from functools import cache
from importlib import import_module
import json
from os.path import commonprefix
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from recovery_data import bare_target, examples_for_training
from run_b_two_arm import SLICES, pairs
from typst_instruct import (
    DATASET, REVISION, SYSTEM, eligible_for_clean_eval, extract_source, format_prompt, prompt_key, source, split_rows,
)


RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = {
    "Intact CPU": "intact-bf16-cpu",
    "Freq CPU": "freq40-base-bf16-cpu",
    "Goodfire CPU": "goodfire-div40-base-bf16-cpu",
    "Freq 384": "pruned40-recovered500",
    "Goodfire 384": "goodfire-div40-recovered500",
    "TIE 384": "experttie-recovered500",
    "Freq A": "freq40-ctx1024-original-500",
    "Freq B": "freq40-ctx1024-bare-500",
    "Goodfire B": "goodfire-div40-ctx1024-bare-500-runb-uo1htaxq",
    "TIE B": "experttie-ctx1024-bare-500-runb-uo1htaxq",
}
BASE_GPU = {"Freq GPU": "pruned40-base", "Goodfire GPU": "goodfire-div40-base", "TIE GPU": "experttie-base"}
grade = import_module("04_eval_typst").grade


@cache
def document(text):
    scored = grade(text)
    if not scored["compile_pass"]:
        return False, False, 0
    with TemporaryDirectory() as tmp:
        Path(tmp, "out.typ").write_text(text)
        query = subprocess.run(
            ["typst", "eval", "--root", ".", "--in", "out.typ", "query(table).len()"],
            cwd=tmp, text=True, capture_output=True, timeout=10,
        )
        if query.returncode:
            raise RuntimeError(f"Table query failed on a compilable document:\n{query.stderr.strip()}")
    return True, scored["rendered_nonempty"], int(query.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="/models/qwen3.6", help="Local tokenizer directory; no weights needed")
    parser.add_argument("--parquet", type=Path, help="Use a local copy of the pinned train parquet")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    if args.parquet:
        import pyarrow.parquet as pq
        dataset = pq.read_table(args.parquet).to_pylist()
    else:
        from datasets import load_dataset
        dataset = load_dataset(DATASET, revision=REVISION, split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    train, val = split_rows(dataset)
    examples, cohort = examples_for_training(train, tokenizer, 1024, 384, "bare")
    pinned = json.loads((RESULTS / "context-preflight.json").read_text())
    if cohort != pinned["1024-bare"] or pinned["revision"] != REVISION:
        raise ValueError("Corpus or tokenizer does not match the training preflight")
    val = [r for r in val if eligible_for_clean_eval(r)]
    original = [source(r["completion"]) for r in val]
    controls = [(prompt_key(r["prompt"]), min(512, len(tokens(ref)))) for r, ref in zip(val, original, strict=True)]
    if len(controls) != 100 or len(set(k for k, _ in controls)) != 100:
        raise ValueError("Expected 100 distinct eligible prompts")
    gold = [bare_target(r["completion"]) for r in val]
    bodies = [tokens(s) for s in gold]
    documents = [document(s) for s in gold]
    asks = {i for i, (r, (_, _, tables)) in enumerate(zip(val, documents, strict=True))
            if tables and re.search(r"\btables?\b", r["prompt"], re.I)}
    print(f"References: {sum(c for c, _, _ in documents)} compiled, {sum(t for _, t, _ in documents)} with text, "
          f"{sum(n > 0 for _, _, n in documents)} with a table; {len(asks)} also mention 'table(s)' in the prompt.")

    protocol = {
        "dataset": DATASET, "revision": REVISION, "eval_protocol": "clean-v1", "system_prompt": SYSTEM,
        "typst": subprocess.check_output(["typst", "--version"], text=True).strip(),
        "max_new_tokens": 1024, "reference_loss_token_limit": 512, "enable_thinking": False,
        "do_sample": False, "num_beams": 1, "dtype": "bfloat16", "attention": "sdpa", "experts": "eager",
    }
    all_rows = {}
    for arm, prefix in (RUNS | BASE_GPU).items():
        rows = []
        for offset, size, suffix in (SLICES[:2] if arm in BASE_GPU else SLICES):
            path = RESULTS / f"{prefix}-clean-v1{suffix}.json"
            d = json.loads(path.read_text())
            if (any(d[field] != value for field, value in protocol.items())
                    or d.get("offset", 0) != offset or d["samples"] != size
                    or pairs(d) != controls[offset:offset + size]):
                raise ValueError(f"Incompatible report: {path}")
            rows.extend(d["results"])
        all_rows[arm] = rows
        table_calls = table_text = tables = 0
        short = long = long_capped = capped = compiled = 0
        for i, r in enumerate(rows):
            text, status = extract_source(r["raw"])
            diff = unified_diff(original[i].splitlines(), text.splitlines(), lineterm="")
            if r["prompt"] != val[i]["prompt"] or r["extraction"] != status or r["diff"] != list(diff):
                raise ValueError(f"Saved prompt, reference or extraction changed: {arm}, prompt {i + 1}")
            ok, nonempty, n = document(text)
            if (ok, nonempty) != (r["compile_pass"], r["rendered_nonempty"]):
                raise ValueError(f"Grade changed: {arm}, prompt {i + 1}")
            if i in asks:
                table_calls += bool(re.search(r"#table\s*\(", text))
                table_text += nonempty
                tables += n > 0
            if len(bodies[i]) < 512:
                short += nonempty
            else:
                long += nonempty
                long_capped += r["at_token_limit"]
            compiled += ok
            capped += r["at_token_limit"]
        loss = sum(r["loss"] * r["loss_tokens"] for r in rows) / sum(r["loss_tokens"] for r in rows)
        print(f"{arm} ({len(rows)}): compiled={compiled}, text={short + long}, capped={capped}, NLL={loss:.4f}, "
              f"text by short/long reference={short}/{long}, long capped={long_capped}; "
              f"table subset: {table_calls} with calls, {table_text} with PDF text, {tables} with native tables")

    candidates = zip(*(all_rows[a] for a in ("Freq B", "Goodfire B", "TIE B")), strict=True)
    selected = oracle = 0
    for three in candidates:
        selected += min(three, key=lambda r: r["loss"])["rendered_nonempty"]
        oracle += any(r["rendered_nonempty"] for r in three)
    print(f"Run B text: lowest reference loss per prompt={selected}, any of three={oracle}")

    # Compare against only the tokens actually presented under the Run B training budget.
    shown = [[x for x in e["labels"] if x != -100] for e in examples]
    full_train_bodies = {bare_target(r["completion"]) for r in train
                         if len(tokens(format_prompt(tokenizer, r["prompt"]))) < 384
                         and tokens(source(r["completion"]))}
    for i, body in enumerate(bodies):
        matches = [target for target in shown if len(body) >= 512 and target[:512] == body[:512]]
        if matches:
            length = max(len(commonprefix([body, target])) for target in matches)
            print(f"Prompt {i + 1}: shared supervised prefix={length} tokens; "
                  f"exact full training body before clipping={gold[i] in full_train_bodies}")


if __name__ == "__main__":
    main()
