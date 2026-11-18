"""Hold plain speech at the frozen base model while a LoRA is trained.

A plain line is a training line whose text has no bracket tag. On the masked
audio cells of plain lines the trainer adds

    kl_weight * KL(base || adapted)

to the upstream cross-entropy. The base distribution comes from the same model
with its adapters disabled, so no second copy of the weights is loaded. Tagged
lines get the upstream loss only.

Usage:
    train_loader, eval_loader = build_dataloaders(config, tokenizer)
    flag_plain_lines(train_loader)
    PreservingTrainer(kl_weight=1.0, model=..., train_dataloader=train_loader, ...)
"""
import re

import torch
import torch.nn.functional as F

from omnivoice.training.trainer import OmniTrainer

TAG = re.compile(r"\[[^\[\]]+\]")


def is_plain(text: str) -> bool:
    return TAG.search(text) is None


class _PlainFlagProcessor:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, sample):
        out = self.inner(sample)
        out["preserve"] = is_plain(sample["label"]["text"])
        return out


class _PlainFlagCollator:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, samples):
        batch = self.inner(samples)
        batch["preserve"] = torch.tensor([s["preserve"] for s in samples])
        return batch


def flag_plain_lines(loader):
    """Make the loader's batches carry `preserve` [B], true for plain lines.

    Call it before the first iteration. Works with the padding collator only.
    """
    loader.dataset.processor = _PlainFlagProcessor(loader.dataset.processor)
    loader.collate_fn = _PlainFlagCollator(loader.collate_fn)


@torch.no_grad()
def base_logits(model, batch):
    """Logits of the frozen base model: LoRA and trained I/O layers bypassed."""
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    with model.disable_adapter():
        return model(**inputs).logits


def kl_to_base(base, adapted, cells, codebook_weights):
    """KL(base || adapted) over `cells` [B, C, S], weighted like the upstream loss."""
    log_base = F.log_softmax(base.float(), dim=-1)
    log_adapted = F.log_softmax(adapted.float(), dim=-1)
    kl = (log_base.exp() * (log_base - log_adapted)).sum(-1)
    cells = cells.float()
    per_codebook = (kl * cells).sum(dim=(0, 2)) / cells.sum(dim=(0, 2)).clamp(min=1.0)
    return (per_codebook * codebook_weights.to(kl.device)).sum()


def codebook_weights(config):
    weights = torch.tensor(config.audio_codebook_weights, dtype=torch.float32)
    return weights / weights.sum()


class PreservingTrainer(OmniTrainer):
    def __init__(self, *args, kl_weight: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_weight = kl_weight
        self.codebook_weights = codebook_weights(self.config)

    def compute_loss(self, batch):
        preserve = batch.pop("preserve")
        cells = (batch["labels"] != -100) & preserve[:, None, None]
        base = base_logits(self.model, batch) if cells.any() else None
        outputs = self.model(**batch)
        if base is None:
            return outputs.loss
        return outputs.loss + self.kl_weight * kl_to_base(
            base, outputs.logits, cells, self.codebook_weights
        )


@torch.no_grad()
def heldout_kl(model, loader, weights, passes: int, seed: int, device):
    """KL(base || adapted) on masked cells of a flagged loader, plain and tagged apart.

    The same seed gives the same masks, so two models can be compared.
    """
    was_training = model.training
    model.eval()
    totals = {"plain": [0.0, 0], "tagged": [0.0, 0]}
    torch.manual_seed(seed)
    for _ in range(passes):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preserve = batch.pop("preserve")
            masked = batch.pop("labels") != -100
            base = base_logits(model, batch)
            adapted = model(**batch).logits
            for name, rows in (("plain", preserve), ("tagged", ~preserve)):
                cells = masked & rows[:, None, None]
                n = int(cells.sum())
                if n:
                    totals[name][0] += kl_to_base(base, adapted, cells, weights).item() * n
                    totals[name][1] += n
    model.train(was_training)
    return {
        name: {"kl": total / n if n else None, "cells": n}
        for name, (total, n) in totals.items()
    }
