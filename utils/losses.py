"""Perdas supervisionadas e semi-supervisionadas com consciência de incerteza."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, eps=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.softmax(logits, 1)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        tgt = torch.where(target == self.ignore_index,
                          torch.zeros_like(target), target)
        onehot = F.one_hot(tgt, self.num_classes).permute(0, 3, 1, 2).float()

        probs = probs * valid
        onehot = onehot * valid
        inter = (probs * onehot).sum(dim=(0, 2, 3))
        card = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
        dice = (2 * inter + self.eps) / (card + self.eps)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, ce_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index)
        self.ce_weight = ce_weight

    def forward(self, logits, target):
        return (self.ce_weight * self.ce(logits, target)
                + (1.0 - self.ce_weight) * self.dice(logits, target))


def consistency_loss(student_logits, teacher_probs, uncertainty):
    """MSE entre student e teacher, ponderado por (1 - incerteza)."""
    p_s = torch.softmax(student_logits, 1)
    mse = ((p_s - teacher_probs) ** 2).sum(1)
    w = (1.0 - uncertainty).clamp(0.0, 1.0)
    return (w * mse).mean()


def pseudo_label_loss(student_logits, teacher_probs, uncertainty,
                      tau=None, conf_thr=0.95):
    """CE contra o argmax do teacher, só nos pixels confiáveis.

    tau=None  -> modo warm-up: limiar fixo de confiança (FixMatch)
    tau=float -> modo incerteza: entropia normalizada < tau
    """
    conf, pseudo = teacher_probs.max(1)
    keep = (conf >= conf_thr).float() if tau is None else (uncertainty < tau).float()
    ce = F.cross_entropy(student_logits, pseudo, reduction="none")
    loss = (ce * keep).sum() / keep.sum().clamp_min(1.0)
    return loss, keep.mean()