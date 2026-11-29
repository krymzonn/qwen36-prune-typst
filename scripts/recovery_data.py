"""Prepare matched recovery examples from the pinned typst-instruct training split."""

import hashlib
import json
import re

from typst_instruct import format_prompt, source


def bare_target(completion):
    """Dataset-specific outer document wrapper; preserve raw code examples inside it."""
    lines = completion.splitlines()
    start = next((i for i, line in enumerate(lines) if re.fullmatch(r"```(?:typst|typ)\s*", line, re.I)), None)
    if start is None:
        raise ValueError("Expected a labeled Typst reference block in the frozen cohort")
    # Closing wrapper has the same (zero) indentation as the opening wrapper.
    # Nested snippets may also have standalone fences. The outer document ends
    # before the author's Key Features summary, which may itself contain snippets.
    stops = [i for i in range(start + 1, len(lines)) if re.fullmatch(r"```[ \t]*", lines[i])]
    if not stops:
        raise ValueError("Missing outer reference closing fence")
    end = stops[-1]
    for i in stops:
        following = "\n".join(lines[i + 1:i + 4]).lstrip()
        if re.match(r"(?:#{1,3}\s+)?\*\*Key Features\b", following, re.I):
            end = i
            break
    body = "\n".join(lines[start + 1:end]).strip()
    if not body:
        raise ValueError("Empty extracted reference")
    return body


def examples_for_training(rows, tokenizer, max_length, cohort_limit, target_format, length_probe=False):
    examples = []
    cohort = hashlib.sha256()
    eos_rows = 0
    target_tokens = 0
    presented_tokens = 0
    for row in rows:
        prefix = tokenizer(format_prompt(tokenizer, row["prompt"]), add_special_tokens=False).input_ids
        if len(prefix) >= cohort_limit:
            continue
        original = source(row["completion"])
        answer = tokenizer(original, add_special_tokens=False).input_ids
        if not answer:
            continue
        if target_format == "bare":
            answer = tokenizer(bare_target(row["completion"]), add_special_tokens=False).input_ids
        if not answer:
            raise ValueError("Extraction removed the entire answer")
        target = (answer + [tokenizer.eos_token_id])[:max_length - len(prefix)]
        if length_probe and len(prefix) + len(target) != max_length:
            continue
        cohort.update(json.dumps([row["prompt"], row["completion"]], ensure_ascii=False).encode() + b"\n")
        examples.append({"input_ids": prefix + target, "labels": [-100] * len(prefix) + target})
        eos_rows += len(target) == len(answer) + 1
        target_tokens += len(target)
        presented_tokens += len(prefix) + len(target)
    return examples, {"cohort_sha256": cohort.hexdigest(), "eligible_rows": len(examples),
                      "rows_with_appended_eos": eos_rows, "supervised_tokens_per_pass": target_tokens,
                      "input_tokens_per_pass": presented_tokens}
