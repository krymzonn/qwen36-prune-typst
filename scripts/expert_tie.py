"""Stage 3 is reconstructed from Freq-40; only adapters and expanded routers are saved."""

from contextlib import ExitStack, contextmanager
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F


class PoolRouter(nn.Module):
    def __init__(self, keys, slot, sibling_bias, top_k):
        super().__init__()
        self.weight = nn.Parameter(keys.clone())
        self.num_experts, self.hidden_dim = keys.shape
        self.top_k = top_k
        bias = keys.new_full((self.num_experts,), sibling_bias)
        bias[slot * 40:(slot + 1) * 40] = 0
        self.bias = nn.Parameter(bias)

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight) + self.bias
        probs, indices = logits.float().softmax(-1).topk(self.top_k, dim=-1)
        scores = probs / probs.sum(dim=-1, keepdim=True)
        return logits, scores.to(logits.dtype), indices


@torch.no_grad()
def apply_stage3_expert_tie(model, sibling_bias=-2.0):
    layers = model.model.layers
    if (len(layers) != 40 or model.config.num_experts != 40 or model.config.num_experts_per_tok != 8
            or not math.isfinite(sibling_bias) or sibling_bias >= 0):
        raise ValueError("Stage 3 requires Freq-40, top-8 and a finite negative sibling bias")
    for start in range(4, 36, 4):
        mlps = [layer.mlp for layer in layers[start:start + 4]]
        if any(mlp.gate.weight.shape[0] != 40 for mlp in mlps):
            raise ValueError("Expected an unmodified Freq-40 checkpoint")
        keys = torch.cat([mlp.gate.weight for mlp in mlps])
        pool = mlps[0].experts
        for name in ("gate_up_proj", "down_proj"):
            joined = torch.cat([getattr(mlp.experts, name) for mlp in mlps])
            setattr(pool, name, nn.Parameter(joined, requires_grad=False))
        pool.num_experts = 160
        for slot, mlp in enumerate(mlps):
            mlp.experts = pool
            mlp.gate = PoolRouter(keys, slot, sibling_bias, model.config.num_experts_per_tok)
    return model


@contextmanager
def measure_borrowing(layers, counts):
    """Count top-k routes on explicitly scoped forwards, outside training/recomputation."""
    def observe(module, inputs, output, *, index):
        ids = output[2].detach()
        foreign = (ids // 40 != index % 4).sum()
        previous, total = counts.get(index, (0, 0))
        counts[index] = previous + foreign, total + ids.numel()

    with ExitStack() as stack:
        for i in range(4, 36):
            stack.enter_context(layers[i].mlp.gate.register_forward_hook(partial(observe, index=i)))
        yield counts


def borrowing_report(counts):
    blocks = []
    for start in range(4, 36, 4):
        foreign = sum(int(counts[i][0]) for i in range(start, start + 4))
        total = sum(counts[i][1] for i in range(start, start + 4))
        blocks.append({"block": start // 4, "sibling_assignments": foreign, "assignments": total,
                       "borrowing_rate": foreign / total})
    return {"scope": "clean-v1 teacher-forced prompt and reference tokens", "blocks": blocks,
            "self_routing_fraction": 1 - sum(b["sibling_assignments"] for b in blocks) / sum(b["assignments"] for b in blocks)}


@contextmanager
def capture_gate_logits(layers):
    logits = []

    def capture(module, inputs, output):
        logits.append(output[0])

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.mlp.gate.register_forward_hook(capture))
        yield logits


def mixed_width_aux_loss(logits, top_k, attention_mask):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func

    # Use the upstream objective separately on each width, weighted by layer count.
    # The default objective accumulates all router probabilities into one fixed-size vector.
    if [x.shape[-1] for x in logits] != [40] * 4 + [160] * 32 + [40] * 4:
        raise ValueError("Unexpected Stage 3 router outputs during training")
    loss = 0
    for width in (40, 160):
        group = tuple(x for x in logits if x.shape[-1] == width)
        loss = loss + len(group) / len(logits) * load_balancing_loss_func(group, width, top_k, attention_mask)
    return loss


@torch.inference_mode()
def adapter_probe(model, tokenizer):
    ids = tokenizer("= Stage 3\nA routing check.", return_tensors="pt").input_ids.to(model.device)
    logits = model.eval()(ids, use_cache=False).logits.detach().cpu()
    if not logits.isfinite().all():
        raise ValueError("Nonfinite Stage 3 probe logits")
    return logits
