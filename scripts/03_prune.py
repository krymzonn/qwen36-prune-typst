"""Prune routed experts by calibration count, then verify the saved CPU checkpoint."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/qwen3.6")
    parser.add_argument("--profile", type=Path, default=Path("/artifacts/profile_typst.pt"))
    parser.add_argument("--keep", type=int, default=40)
    parser.add_argument("--goodfire", type=Path, help="Select by frequency, descriptors and router-row diversity")
    parser.add_argument("--manual-overrides", type=Path, help='Optional {"0":{"allow":[1],"deny":[2]}}')
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path, default=Path("/artifacts/qwen36-pruned-base"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.manual_overrides and not args.goodfire or args.goodfire and args.keep != 40:
        parser.error("Goodfire selection requires --goodfire and --keep 40")

    import torch
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForCausalLM

    config = AutoConfig.from_pretrained(args.model, local_files_only=True).get_text_config()
    experts = config.num_experts
    top_k = config.num_experts_per_tok
    if not top_k <= args.keep < experts:
        parser.error(f"--keep must be in [{top_k}, {experts})")
    profile = torch.load(args.profile, map_location="cpu", weights_only=True)
    counts = profile["counts"]
    total = profile["tokens"] * top_k
    if (Path(profile["model"]).resolve() != Path(args.model).resolve()
            or profile["top_k"] != top_k or counts.dtype != torch.int64
            or counts.shape != (config.num_hidden_layers, experts)
            or total <= 0 or counts.min() < 0 or not counts.sum(1).eq(total).all()):
        parser.error("profile does not match model geometry, token totals, or source path")

    # Stable sorting breaks count ties by original ID. Preserve original row order on disk.
    kept = counts.argsort(dim=1, descending=True, stable=True)[:, :args.keep].sort(dim=1).values
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, device_map="cpu",
                  attn_implementation="sdpa", experts_implementation="eager", output_loading_info=True)

    def load(path):
        model, info = Qwen3_5MoeForCausalLM.from_pretrained(path, **kwargs)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"Incomplete checkpoint load: {info['missing_keys']=}, {info['mismatched_keys']=}")
        return model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    probe = tokenizer("= Typst", return_tensors="pt").input_ids
    model = load(args.model)
    if args.goodfire:
        from goodfire import make_selection
        baseline = json.loads(Path("/artifacts/qwen36-pruned-base/pruning.json").read_text())
        ids = make_selection(model, counts, kept, baseline, args.goodfire, args.manual_overrides, args.report_dir)
        kept = torch.tensor(ids, dtype=torch.long)
    coverage = counts.gather(1, kept).sum(1).double() / total
    with torch.no_grad():
        for layer, ids in zip(model.model.layers, kept, strict=True):
            mlp = layer.mlp
            for module, key in ((mlp.gate, "weight"), (mlp.experts, "gate_up_proj"),
                                (mlp.experts, "down_proj")):
                param = getattr(module, key)
                if param.shape[0] != experts:
                    raise ValueError(f"Unexpected {key} shape: {param.shape}")
                setattr(module, key, torch.nn.Parameter(param.index_select(0, ids), param.requires_grad))
            mlp.gate.num_experts = mlp.experts.num_experts = args.keep
        model.config.num_experts = args.keep
        expected = model(probe, use_cache=False).logits[:, -1].clone()
        if not torch.isfinite(expected).all():
            raise RuntimeError("Pruned model produced nonfinite logits")

    summary = {
        "model": args.model, "profile": str(args.profile), "experts_per_layer": args.keep,
        "top_k": top_k, "parameters": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "mean_retained_assignment_fraction": coverage.mean().item(),
        "min_retained_assignment_fraction": coverage.min().item(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.goodfire:
        summary["method"] = "goodfire-div40-v1"
        if summary["parameters"] != baseline["parameters"] or summary["parameter_bytes"] != baseline["parameter_bytes"]:
            raise ValueError("Goodfire checkpoint size disagrees with Freq-40")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        model.save_pretrained(checkpoint, max_shard_size="4GB")
        tokenizer.save_pretrained(checkpoint)
        manifest = {**summary, "original_expert_ids": kept.tolist(), "coverage_by_layer": coverage.tolist()}
        (checkpoint / "pruning.json").write_text(json.dumps(manifest, indent=2) + "\n")
        del model
        gc.collect()
        reloaded = load(checkpoint)
        if reloaded.config.num_experts != args.keep:
            raise RuntimeError("Reloaded expert count differs from requested count")
        with torch.inference_mode():
            actual = reloaded(probe, use_cache=False).logits[:, -1]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        checkpoint.rename(args.output)
    print(json.dumps({**summary, "output": str(args.output), "reload_logits_match": True}))


if __name__ == "__main__":
    main()
