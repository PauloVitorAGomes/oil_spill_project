"""Matriz de confusão e métricas por classe (IoU, F1, taxa de falso positivo)."""
import numpy as np


class SegMetrics:
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, target):
        pred = np.asarray(pred).ravel().astype(np.int64)
        target = np.asarray(target).ravel().astype(np.int64)
        valid = target != self.ignore_index
        pred, target = pred[valid], target[valid]
        if pred.size == 0:
            return
        idx = target * self.num_classes + pred
        self.cm += np.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def iou_per_class(self):
        inter = np.diag(self.cm)
        union = self.cm.sum(0) + self.cm.sum(1) - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, inter / union, np.nan)

    def f1_per_class(self):
        tp = np.diag(self.cm)
        fp = self.cm.sum(0) - tp
        fn = self.cm.sum(1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((2 * tp + fp + fn) > 0,
                            2 * tp / (2 * tp + fp + fn), np.nan)

    def miou(self):
        return float(np.nanmean(self.iou_per_class()))

    def false_positive_rate(self, class_idx):
        pred_pos = self.cm[:, class_idx].sum()
        fp = pred_pos - self.cm[class_idx, class_idx]
        negatives = self.cm.sum() - self.cm[class_idx, :].sum()
        return float(fp / negatives) if negatives > 0 else float("nan")

    def report(self, class_names):
        iou = self.iou_per_class()
        f1 = self.f1_per_class()
        out = {"mIoU": self.miou(), "per_class": {}}
        for i, name in enumerate(class_names):
            out["per_class"][name] = {
                "iou": None if np.isnan(iou[i]) else float(iou[i]),
                "f1": None if np.isnan(f1[i]) else float(f1[i]),
                "pixels": int(self.cm[i, :].sum()),
            }
        return out