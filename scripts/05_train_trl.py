"""Run BF16 completion-only recovery of the pruned checkpoint with LoRA and trainable routers."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from typst_instruct import DATASET, REVISION, split_rows
from recovery_data import examples_for_training
from recovery_checkpoints import checkpoints, checkpoint_step, publish_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/artifacts/qwen36-pruned-base")
    parser.add_argument("--output", type=Path, default=Path("/artifacts/pruned40-recovery"))
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--cohort-limit", type=int, help="Eligibility under the original prompt-length limit")
    parser.add_argument("--target-format", choices=("original", "bare"), default="original")
    parser.add_argument("--expected-data", help="Preflight manifest to check before loading weights")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--stage3-bias", type=float, help="Reconstruct Stage 3 on Freq-40 before adding PEFT")
    parser.add_argument("--save-roundtrip-probe", action="store_true", help="Save verification logits for the smoke adapter")
    parser.add_argument("--length-probe", action="store_true",
                        help="Two-step VRAM smoke using only examples that reach --max-length")
    parser.add_argument("--checkpoint-steps", type=int, default=0,
                        help="Save full Trainer state every N optimizer steps beside --output; keep two")
    parser.add_argument("--resume-from-checkpoint", help="Latest complete checkpoint for this output")
    parser.add_argument("--smoke-trace", action="store_true", help="Record input hashes and learning rates for resume QA")
    parser.add_argument("--stop-after-checkpoint", action="store_true",
                        help="Smoke test: exit after publishing the first intermediate checkpoint")
    args = parser.parse_args()
    if min(args.max_length, args.max_steps, args.accumulation) <= 0 or args.output.exists():
        parser.error("use positive training limits and a new output path")
    if args.length_probe and args.max_steps != 2:
        parser.error("--length-probe requires --max-steps 2")
    if args.cohort_limit is not None and not 0 < args.cohort_limit <= args.max_length:
        parser.error("--cohort-limit must be positive and no greater than --max-length")
    if args.checkpoint_steps < 0 or (args.resume_from_checkpoint and not args.checkpoint_steps):
        parser.error("resuming requires a positive --checkpoint-steps")
    if args.stop_after_checkpoint and not (args.smoke_trace and 0 < args.checkpoint_steps < args.max_steps):
        parser.error("--stop-after-checkpoint needs --smoke-trace and an intermediate save step")
    resume = Path(args.resume_from_checkpoint).resolve() if args.resume_from_checkpoint else None
    if args.checkpoint_steps:
        existing = checkpoints(args.output.resolve())
        if resume != (existing[-1] if existing else None):
            parser.error("Use the latest published checkpoint for this output, or a fresh output path")

    import torch
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    class CheckedTrainer(SFTTrainer):
        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            # Trainer's default PEFT reload uses autocast_adapter_dtype=True.
            # Match our BF16 training path and load into the already reconstructed routers.
            lm = self.model if model is None else model
            lm.load_adapter(resume_from_checkpoint, "default", is_trainable=True, torch_device="cpu",
                            autocast_adapter_dtype=False, strict_adapter_check="error")

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if args.smoke_trace:
                batch_trace.append(hashlib.sha256(inputs["input_ids"].detach().cpu().numpy().tobytes()).hexdigest())
            if args.stage3_bias is None:
                result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                loss = result[0] if return_outputs else result
            else:
                from expert_tie import capture_gate_logits, mixed_width_aux_loss
                with capture_gate_logits(layers) as logits:
                    result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                loss = result[0] if return_outputs else result
                # TRL makes an additional logits-only forward when return_outputs is requested.
                aux = mixed_width_aux_loss(logits[:40] if return_outputs else logits, 8, inputs["attention_mask"])
                steps = self.current_gradient_accumulation_steps if kwargs.get("num_items_in_batch") is not None else 1
                loss = loss + aux_coef * aux / steps
                mode = "train" if self.model.training else "eval"
                self._metrics[mode]["aux_loss"].append(aux.detach().item())
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Nonfinite SFT loss")
            return (loss, result[1]) if return_outputs else loss

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows, _ = split_rows(load_dataset(DATASET, revision=REVISION, split="train"))
    examples, cohort = examples_for_training(rows, tokenizer, args.max_length, args.cohort_limit or args.max_length,
                                             args.target_format, args.length_probe)
    if not examples:
        parser.error("no completions fit --max-length")
    if args.expected_data:
        pinned = json.loads(Path(args.expected_data).read_text())
        if pinned["revision"] != REVISION or cohort != pinned.get(f"{args.max_length}-{args.target_format}"):
            parser.error("Tokenized data disagree with the pinned cohort preflight")
    resume_steps, batch_trace = [], []
    if args.checkpoint_steps:
        contract = {k: getattr(args, k) for k in ("model", "stage3_bias", "max_steps", "accumulation",
                    "max_length", "cohort_limit", "target_format", "checkpoint_steps", "length_probe", "smoke_trace")}
        contract.update(output=str(args.output.resolve()), revision=REVISION, **cohort,
                        pruning_sha256=hashlib.sha256((Path(args.model) / "pruning.json").read_bytes()).hexdigest(),
                        versions={k: version(k) for k in ("torch", "transformers", "accelerate", "peft", "trl")})
        if resume:
            previous = json.loads((resume / "recovery.json").read_text())
            step = checkpoint_step(resume)
            if previous["contract"] != contract or not 0 < step < args.max_steps:
                parser.error(f"Incompatible recovery checkpoint: {resume}")
            resume_steps = previous["resume_steps"] + [step]
            batch_trace = previous["batch_trace"]
            print(f"Resuming {args.output} from optimizer step {step} of {args.max_steps}", flush=True)

    class PublishCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # The final product is the atomic adapter below. Never resume an extra step
            # from an already finished schedule if publication of that adapter was interrupted.
            if state.global_step == state.max_steps:
                control.should_save = False

        def on_save(self, training_args, state, control, **kwargs):
            staging = Path(training_args.output_dir) / f"checkpoint-{state.global_step}"
            path = publish_checkpoint(staging, args.output, {"contract": contract, "resume_steps": resume_steps,
                                                            "batch_trace": batch_trace})
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            print(f"Published {path} ({size / 2**20:.1f} MiB)", flush=True)
            if args.stop_after_checkpoint:
                raise SystemExit(0)

    print(json.dumps(cohort), flush=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", experts_implementation="eager",
    )
    model.config.use_cache = False
    if args.stage3_bias is not None:
        from expert_tie import apply_stage3_expert_tie
        apply_stage3_expert_tie(model, args.stage3_bias)
        layers = model.model.layers
        aux_coef = model.config.router_aux_loss_coef
        model.config.output_router_logits = False
    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj",
                        "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"],
        modules_to_save=["mlp.gate"],
    )
    model = get_peft_model(model, adapter, autocast_adapter_dtype=False)
    routers = [p for n, p in model.named_parameters() if ".mlp.gate." in n and p.requires_grad]
    expected_biases = 32 if args.stage3_bias is not None else 0
    if (sum(p.ndim == 2 for p in routers) != model.config.num_hidden_layers
            or sum(p.ndim == 1 for p in routers) != expected_biases):
        raise RuntimeError("Expected one trainable router weight per layer")

    # Batch size is fixed at one: no padding or cross-example attention.
    def collate(rows):
        batch = {key: torch.tensor([row[key] for row in rows]) for key in ("input_ids", "labels")}
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        return batch

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        config = SFTConfig(
            output_dir=tmp, max_steps=args.max_steps, max_length=args.max_length,
            per_device_train_batch_size=1, gradient_accumulation_steps=args.accumulation,
            bf16=True, fp16=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=1e-4,
            optim="adamw_torch", logging_steps=1, logging_nan_inf_filter=False,
            save_strategy="steps" if args.checkpoint_steps else "no", save_steps=args.checkpoint_steps or 500,
            report_to="none", seed=42, packing=False,
            dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False,
            **({"router_aux_loss_coef": 0.0} if args.stage3_bias is not None else {}),
        )
        trainer = CheckedTrainer(model=model, args=config, train_dataset=Dataset.from_list(examples),
                                 data_collator=collate, processing_class=tokenizer,
                                 callbacks=[PublishCheckpoint()] if args.checkpoint_steps else [])
        before = routers[0].detach().clone()
        metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
        if trainer.state.global_step != args.max_steps:
            raise RuntimeError(f"Training stopped at step {trainer.state.global_step}, expected {args.max_steps}")
        if torch.equal(before, routers[0]) or not all(p.isfinite().all() for p in routers):
            raise RuntimeError("Router update check failed")
        checkpoint = Path(tmp) / "adapter"
        model.save_pretrained(checkpoint)
        if args.save_roundtrip_probe:
            from expert_tie import adapter_probe
            inference_model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            torch.save(adapter_probe(inference_model, tokenizer), checkpoint / "roundtrip_logits.pt")
        report = {**vars(args), "output": str(args.output), "dataset": DATASET, "revision": REVISION,
                  **cohort, "trainable_parameters": model.get_nb_trainable_parameters()[0],
                  "peak_gpu_bytes_allocated": torch.cuda.max_memory_allocated(), **metrics}
        if args.checkpoint_steps:
            report.update(global_step=trainer.state.global_step, resume_steps=resume_steps)
            if resume_steps:
                report["metrics_note"] = "Trainer timing, peak memory and train_loss are from the final process."
        if args.smoke_trace:
            report["batch_trace"] = batch_trace
            report["lr_trace"] = [(row["step"], row["learning_rate"]) for row in trainer.state.log_history
                                  if "learning_rate" in row]
        (checkpoint / "training.json").write_text(json.dumps(report, indent=2))
        checkpoint.rename(args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
