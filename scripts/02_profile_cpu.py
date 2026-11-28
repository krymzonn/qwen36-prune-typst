"""Count actual top-k router assignments on a reproducible sample of Typst source."""

import argparse
import json
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile


DATASET = "TechxGenus/Typst-Train"
REVISION = "a2c78228d501cfdcea8db923531a5b7341d992f4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/qwen3.6")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/artifacts/profile_typst.pt"))
    args = parser.parse_args()
    if min(args.samples, args.max_tokens) < 1:
        parser.error("--samples and --max-tokens must be positive")

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

    dataset = load_dataset(DATASET, revision=REVISION, split="train")
    dataset = dataset.filter(lambda row: row["language"] == "typst" and bool(row["content"].strip()))
    if args.samples > len(dataset):
        parser.error(f"only {len(dataset)} nonempty Typst samples available")
    samples = dataset.shuffle(seed=args.seed).select(range(args.samples))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map="cpu",
        attn_implementation="sdpa", experts_implementation="eager", output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Incomplete text checkpoint load: {info['missing_keys']=}, {info['mismatched_keys']=}")
    model.eval()
    layers = model.model.layers
    experts = model.config.num_experts
    top_k = model.config.num_experts_per_tok
    counts = torch.zeros(len(layers), experts, dtype=torch.int64)

    def count_routes(module, inputs, output, *, layer):
        logits, _, indices = output
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite router logits at layer {layer}")
        if indices.dtype != torch.long or indices.shape != (logits.shape[0], top_k):
            raise ValueError(f"Unexpected router index layout at layer {layer}")
        counts[layer] += indices.flatten().bincount(minlength=experts)

    tokens = 0
    files = []
    start = time.monotonic()
    with ExitStack() as stack, torch.inference_mode():
        for i, layer in enumerate(layers):
            stack.enter_context(layer.mlp.gate.register_forward_hook(partial(count_routes, layer=i)))
        for i, row in enumerate(samples, 1):
            ids = tokenizer(row["content"], return_tensors="pt", truncation=True,
                            max_length=args.max_tokens, add_special_tokens=False).input_ids
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            if not torch.isfinite(hidden).all():
                raise ValueError(f"Nonfinite hidden state at sample {i}")
            tokens += ids.numel()
            files.append(row["file"])
            if not (counts.sum(dim=1) == tokens * top_k).all():
                raise RuntimeError(f"Router totals disagree with token count at sample {i}")
            if i == 1 or i % 10 == 0:
                print(json.dumps({"samples": i, "tokens": tokens, "forward_seconds": time.monotonic() - start}), flush=True)

    summary = {
        "model": args.model, "dataset": DATASET, "revision": REVISION, "seed": args.seed,
        "samples": len(files), "tokens": tokens, "max_tokens": args.max_tokens,
        "top_k": top_k, "counts_shape": list(counts.shape), "assignments_per_layer": tokens * top_k,
        "forward_seconds": time.monotonic() - start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save({**summary, "files": files, "counts": counts}, temp)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps({**summary, "output": str(args.output)}))


if __name__ == "__main__":
    main()
