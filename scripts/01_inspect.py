"""Inspect the installed text model and estimate pruned BF16 parameter storage."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/qwen3.6")
    parser.add_argument("--keep", nargs="+", type=int, default=[48, 64])
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, Qwen3_5MoeForCausalLM

    config = AutoConfig.from_pretrained(args.model, local_files_only=True).get_text_config()
    config._attn_implementation = "sdpa"
    original = config.num_experts
    for keep in args.keep:
        if not config.num_experts_per_tok <= keep <= original:
            parser.error(f"--keep must be between {config.num_experts_per_tok} and {original}")

    report = {"model": args.model, "top_k": config.num_experts_per_tok, "estimates": []}
    for keep in dict.fromkeys([original, *args.keep]):
        config.num_experts = keep
        with torch.device("meta"):
            model = Qwen3_5MoeForCausalLM(config)
        if keep == original:
            report["first_layer_parameters"] = {
                name: list(param.shape)
                for name, param in model.named_parameters()
                if ".layers.0." in name
            }
        count = sum(param.numel() for param in model.parameters())
        report["estimates"].append(
            {"experts_per_layer": keep, "parameters": count, "bf16_bytes": count * 2}
        )
        del model
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
