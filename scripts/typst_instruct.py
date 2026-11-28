"""Pinned recovery corpus and formatting shared by training and evaluation."""

import hashlib
import re


DATASET = "AlvaroCentellas/typst-instruct"
REVISION = "eb34b7907a0ebfe1a8601cf33d235ee5490e8d52"
SYSTEM = "Return only the requested Typst source, without Markdown fences or explanations."


def prompt_key(prompt):
    return hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()


def split_rows(rows):
    """Hold out one tenth of distinct prompts; return validation in stable hash order."""
    keys = sorted({prompt_key(row["prompt"]) for row in rows})
    held = set(keys[:max(1, len(keys) // 10)])
    train, val = [], []
    for row in rows:
        (val if prompt_key(row["prompt"]) in held else train).append(row)
    return train, sorted(val, key=lambda row: prompt_key(row["prompt"]))


def source(text):
    match = re.fullmatch(r"```(?:typst|typ)?[ \t]*\n(.*?)\n```", text.strip(), re.S | re.I)
    return match[1] if match else text.strip()


def extract_source(text):
    """Extract one complete Typst fence; never close an unfinished generation."""
    lines = text.strip().splitlines()
    blocks = []
    opener = None
    for i, line in enumerate(lines):
        if opener is None:
            match = re.fullmatch(r"[ \t]*(`{3,})([\w+-]*)[ \t]*", line)
            if match:
                opener = (i, match[1], match[2].lower())
        elif line.strip() == opener[1]:
            start, _, language = opener
            if language in ("typ", "typst") or (not language and start == 0 and i == len(lines) - 1):
                blocks.append("\n".join(lines[start + 1:i]))
            opener = None
    if opener is not None:
        return text.strip(), "unclosed"
    if len(blocks) == 1:
        return blocks[0], "extracted"
    return text.strip(), "ambiguous" if blocks else "unchanged"


def eligible_for_clean_eval(row):
    # Conservative, reproducible filter for image-file tasks, including code-context image().
    text = row["prompt"] + "\n" + row["completion"]
    return not re.search(r"\bimage\s*\(|\.(?:png|jpe?g|svg|webp|gif)\b", text, re.I)


def format_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=False, enable_thinking=False, add_generation_prompt=True,
    )


def reference_batch(tokenizer, row, device):
    """Exact clean-v1 teacher-forced inputs; mask the prompt and cap the reference at 512."""
    import torch
    prompt = format_prompt(tokenizer, row["prompt"])
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    ref = source(row["completion"])
    target = tokenizer(ref, add_special_tokens=False, truncation=True, max_length=512,
                       return_tensors="pt").input_ids.to(device)
    joined = torch.cat((ids, target), dim=1)
    labels = joined.clone()
    labels[:, :ids.shape[1]] = -100
    return ids, ref, joined, labels, target.numel()
