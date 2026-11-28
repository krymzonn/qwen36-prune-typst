"""Goodfire-Div-40 selection and human-readable audits (original expert IDs)."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np


TECH = re.compile(
    r"\b(?:typst|latex|tex|markdown|html|xml|css|tables?|layouts?|format(?:s|ting)?|"
    r"syntax|brackets?|delimiters?|code|coding|programming|scripts?|math(?:ematics|ematical)?|"
    r"equations?|formulas?|symbols?|logic(?:al)?|reasoning|chain[- ]of[- ]thought|discourse|"
    r"structur(?:e|es|al)|lists?|citations?|bibliograph(?:y|ies))\b", re.I)
TRIVIA = re.compile(r"\b(?:celebrit(?:y|ies)|pop culture|sports?|football|basketball|roleplay|fanfiction)\b", re.I)


def descriptors(path):
    data = json.loads(path.read_text())
    mapped = {}
    for values in data["experts"]:
        row = dict(zip(data["cols"], values, strict=True))
        key = (row["layer"], row["expert"])
        if key in mapped:
            raise ValueError(f"Duplicate descriptor: {key}")
        mapped[key] = row
    if set(mapped) != {(i, j) for i in range(40) for j in range(256)}:
        raise ValueError("Expected 40 × 256 original expert IDs")
    return mapped


def semantic(row, low_frequency):
    text = " ".join([row["principle"], *row["themes"]])
    hits = len(set(TECH.findall(text.lower())))
    if hits:
        return min(0.60, 0.35 + 0.125 * (hits - 1))
    if low_frequency and row["breadth"] >= 4 and TRIVIA.search(text):
        return -0.25
    return 0.0


def select_layer(counts, weights, rows, allow, deny):
    norms = np.linalg.norm(weights, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid router row norm")
    unit = weights / norms
    cosine = unit @ unit.T
    freq = np.log1p(counts)
    if freq.max() > freq.min():
        freq = (freq - freq.min()) / np.ptp(freq)
    else:
        freq = np.zeros_like(freq)
    low = counts < np.quantile(counts, 0.25)
    sem = np.array([semantic(row, low[j]) for j, row in enumerate(rows)])
    utility = 0.70 * freq + 0.30 * sem
    picked = sorted(allow)
    blocked = np.zeros(len(rows), dtype=bool)
    blocked[list(deny) + picked] = True
    while len(picked) < 40:
        score = utility.copy() if not picked else 0.75 * utility - 0.25 * cosine[:, picked].max(axis=1)
        score[blocked] = -np.inf
        j = int(np.argmax(score))
        picked.append(j)
        blocked[j] = True
    return sorted(picked), sem, cosine


def read_overrides(path):
    """JSON maps layer strings to {"allow": [original IDs], "deny": [original IDs]}."""
    data = json.loads(path.read_text()) if path else {}
    for layer, rules in data.items():
        if layer not in {str(i) for i in range(40)} or set(rules) - {"allow", "deny"}:
            raise ValueError(f"Invalid override layer or rule: {layer}")
        allow, deny = rules.get("allow", []), rules.get("deny", [])
        if (any(type(j) is not int or not 0 <= j < 256 for j in allow + deny)
                or set(allow) & set(deny) or len(set(allow)) > 40 or len(set(deny)) > 216):
            raise ValueError(f"Infeasible overrides at layer {layer}")
    return data


def make_selection(model, counts, freq_ids, baseline, path, overrides_path, output):
    rows = descriptors(path)
    overrides = read_overrides(overrides_path)
    if freq_ids.tolist() != baseline["original_expert_ids"]:
        raise ValueError("Profile frequency ranking disagrees with Freq-40 checkpoint")
    tiers = Counter()
    groups = {name: [] for name in ("kept", "dropped technical", "swapped in", "swapped out")}
    similar = []
    selected, changes = [], []
    for i, layer in enumerate(model.model.layers):
        old_ids = freq_ids[i].tolist()
        old = set(old_ids)
        rules = overrides.get(str(i), {})
        new_ids, sem, cosine = select_layer(
            counts[i].numpy(), layer.mlp.gate.weight.detach().float().cpu().numpy(),
            [rows[i, j] for j in range(256)], set(rules.get("allow", [])), set(rules.get("deny", [])),
        )
        selected.append(new_ids)
        new = set(new_ids)
        changes.append(len(new - old))
        # Record the closest pair in each original frequency-selected layer.
        a, b = np.triu_indices(40, k=1)
        similarities = cosine[np.array(old_ids)[a], np.array(old_ids)[b]]
        best = int(np.argmax(similarities))
        similar.append((float(similarities[best]), i, old_ids[a[best]], old_ids[b[best]]))
        for j in range(256):
            row = rows[i, j]
            status = "kept" if j in old else "dropped"
            for field in ("breadth", "structure"):
                tiers[field, str(row[field]), status] += 1
            item = (int(counts[i, j]), i, j, row["principle"])
            if j in old:
                groups["kept"].append(item)
            elif sem[j] > 0:
                groups["dropped technical"].append(item)
            if (j in old) != (j in new):
                groups["swapped in" if j in new else "swapped out"].append(item)

    def table(name):
        lines = [f"\n## {name} (top 25 by calibration count)", "|Count|Layer|Expert|Principle|",
                 "|---:|---:|---:|---|"]
        for n, i, j, desc in sorted(groups[name], key=lambda x: (-x[0], x[1], x[2]))[:25]:
            lines.append(f"|{n}|{i}|{j}|{desc.replace('|', '/')}|")
        return lines

    audit = ["# Freq-40 audit", "|Field|Value|Kept|Dropped|", "|---|---|---:|---:|"]
    for field, val in sorted({(f, v) for f, v, _ in tiers}):
        audit.append(f"|{field}|{val}|{tiers[field,val,'kept']}|{tiers[field,val,'dropped']}|")
    audit += table("kept") + table("dropped technical")
    audit.append("\n## Closest router rows (top five layer maxima; not proof of functional redundancy)")
    for sim, i, a, b in sorted(similar, reverse=True)[:5]:
        audit.append(f"- L{i}: E{a} / E{b}, cosine {sim:.4f}; {rows[i,a]['principle']} / {rows[i,b]['principle']}")
    diff = [f"# Goodfire-Div-40: {sum(changes)} replacements across 1,600 slots"]
    diff += table("swapped in") + table("swapped out")
    manifest = {
        "method": "goodfire-div40-v1", "descriptor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frequency_weight": 0.70, "semantic_weight": 0.30, "mmr_lambda": 0.75,
        "low_frequency": "below layer's 25th percentile count", "overrides": overrides,
        "original_expert_ids": selected, "changes_per_layer": changes,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "goodfire_freq40_audit.md").write_text("\n".join(audit) + "\n")
    (output / "goodfire_div40_diff.md").write_text("\n".join(diff) + "\n")
    (output / "goodfire_div40_selection.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return selected
