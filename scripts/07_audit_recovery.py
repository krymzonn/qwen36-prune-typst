"""Audit SFT token budgets and the 300 saved clean-v1 generations without loading model weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from typst_instruct import DATASET, REVISION, extract_source, format_prompt, source, split_rows


def training_lengths(tokenizer, rows):
    train, _ = split_rows(rows)
    lengths = []
    for row in train:
        prefix = tokenizer(format_prompt(tokenizer, row["prompt"]), add_special_tokens=False).input_ids
        text = source(row["completion"])
        answer = tokenizer(text, add_special_tokens=False).input_ids
        if answer:
            # Match 05_train_trl.py: one appended EOS; do not add one to a cut target.
            fence = re.search(r"(?mi)^[ \t]*```(?:typst|typ)[ \t]*\n.*?^[ \t]*```[ \t]*$", text, re.S)
            outside = (text[:fence.start()] + "\n" + text[fence.end():]) if fence else ""
            clean, status = extract_source(text)
            lengths.append((len(prefix), len(prefix) + len(answer) + 1,
                            bool(re.search(r"(?mi)^[ \t]*```(?:typst|typ)[ \t]*$", text)),
                            bool(re.search(r"[A-Za-z]{2,}", outside)),
                            len(prefix) + len(tokenizer(clean, add_special_tokens=False).input_ids) + 1,
                            status))
    cohort = [r for r in lengths if r[0] < 384]
    summary = {}
    for cap in (384, 512, 768, 1024):
        eligible = [r for r in lengths if r[0] < cap]
        summary[cap] = {"eligible_at_limit": len(eligible), "fit_at_limit": sum(r[1] <= cap for r in eligible),
                        "fit_in_original_384_cohort": sum(r[1] <= cap for r in cohort),
                        "fit_after_single_block_extraction_same_cohort": sum(r[4] <= cap for r in cohort)}
    return {"train_rows": len(train), "eligible_at_384": len(cohort),
            "residual_typst_fence_in_384_cohort": sum(r[2] for r in cohort),
            "words_outside_complete_typst_fence": sum(r[3] for r in cohort),
            "extraction_status_same_cohort": dict(Counter(r[5] for r in cohort)), "limits": summary}


ORIGINAL_RUNS = {arm: arm + "-recovered500" for arm in ("pruned40", "goodfire-div40", "experttie")}


def outputs(results, runs=ORIGINAL_RUNS):
    summaries, successes, classifications = {}, {}, {}
    reference_keys = None
    for model, prefix in runs.items():
        rows = []
        for suffix in ("", "-next25", "-last50"):
            rows.extend(json.loads((results / f"{prefix}-clean-v1{suffix}.json").read_text())["results"])
        keys = [r["prompt_key"] for r in rows]
        if len(set(keys)) != 100 or len(keys) != 100 or (reference_keys and keys != reference_keys):
            raise ValueError("Expected the same 100 distinct ordered prompts")
        reference_keys = keys
        categories, errors = Counter(), Counter()
        successes[model] = set()
        classifications[model] = {}
        for r in rows:
            if r["rendered_nonempty"]:
                category = "nonempty"
                successes[model].add(r["prompt_key"])
            elif r["compile_pass"]:
                category = "compiled_empty"
            elif not r["at_token_limit"]:
                category = "uncapped_compile_failure"
                errors[r.get("error", "unspecified").splitlines()[0]] += 1
            else:
                # High-specificity *surface* loop flag; neither completeness nor validity
                # of the other truncated documents follows from absence of this pattern.
                tail = r["raw"][-800:]
                loop = re.search(r"([^\s])\1{23,}|(\S.{2,75}?)(?:\2){4,}", tail, re.S)
                category = "capped_repeat_flag" if loop else "capped_other"
            classifications[model][r["prompt_key"]] = category
            categories[category] += 1
        summaries[model] = {"counts": dict(categories), "uncapped_top_errors": errors.most_common(5),
                            "all_capped_including_success": sum(r["at_token_limit"] for r in rows)}
    # Keep the published oracle specific to the original three recovered arms.
    successes = {arm: successes[arm] for arm in ORIGINAL_RUNS}
    sets = list(successes.values())
    return {"models": summaries, "oracle_nonempty": len(set.union(*sets)), "all_three": len(set.intersection(*sets)),
            "only_one": {m: len(s - set.union(*(v for k, v in successes.items() if k != m)))
                         for m, s in successes.items()}, "classifications": classifications}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="/artifacts/qwen36-pruned-base")
    parser.add_argument("--parquet", type=Path, help="Local copy of the pinned training parquet")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--wrap", action="store_true", help="Summarize all five completed arms from saved JSON alone")
    args = parser.parse_args()
    if args.wrap:
        runs = {**ORIGINAL_RUNS, "A": "freq40-ctx1024-original-500", "B": "freq40-ctx1024-bare-500"}
        summary = outputs(args.results, runs)
        del summary["classifications"]
        manifest = json.loads((args.results / "context-preflight.json").read_text())
        eos = {}
        for arm, key in (("pruned40", "384-original"), ("A", "1024-original"), ("B", "1024-bare")):
            data = manifest[key]
            if arm in ("A", "B"):
                trained = json.loads((args.results / f"{runs[arm]}-training.json").read_text())
                if any(trained[k] != v for k, v in data.items()):
                    raise ValueError(f"Training and preflight disagree for {arm}")
            eos[arm] = {"complete": data["rows_with_appended_eos"], "rows": data["eligible_rows"]}
        replay = json.loads((args.results / "experttie-borrowed-experts-cpu.json").read_text())
        experts = {}
        for edge in replay["edges"]:
            key = (edge["donor_layer"], edge["original_expert"])
            expert = experts.setdefault(key, dict(donor_layer=key[0], original_expert=key[1],
                                                  principle=edge["principle"], before=0, after=0, delta=0))
            for field in ("before", "after", "delta"):
                expert[field] += edge[field]
        summary.update(eos=eos, top_absolute_expert_shifts=sorted(
            experts.values(), key=lambda e: -abs(e["delta"]))[:5])
        out = args.results / "five-arm-wrap.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print(out)
        return
    from datasets import Dataset, load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = Dataset.from_parquet(str(args.parquet)) if args.parquet else load_dataset(DATASET, revision=REVISION, split="train")
    report = {"revision": REVISION, "lengths": training_lengths(tokenizer, rows), **outputs(args.results)}
    (args.results / "recovery-diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "classifications"}, indent=2))


if __name__ == "__main__":
    main()
