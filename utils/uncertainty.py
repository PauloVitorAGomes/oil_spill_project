"""Estimativa de incerteza por MC dropout."""
import math

import torch

from models import mc_dropout


@torch.no_grad()
def mc_forward_probs(model, x, T=8, use_amp=True):
    """Retorna (probs médias [B,C,H,W], entropia normalizada [B,H,W])."""
    probs = None
    with mc_dropout(model):
        for _ in range(T):
            with torch.autocast("cuda", enabled=use_amp and x.is_cuda):
                logits = model(x)
            p = torch.softmax(logits.float(), dim=1)
            probs = p if probs is None else probs + p
    probs = probs / T

    entropy = -(probs.clamp_min(1e-8).log() * probs).sum(1)
    entropy = entropy / math.log(probs.shape[1])
    return probs, entropy