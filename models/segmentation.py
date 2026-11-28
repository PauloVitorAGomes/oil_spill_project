"""Segmentador SAR com backbone intercambiável.

A troca do VMamba pelo SegFormer-B2 acontece apenas no parâmetro `encoder`.
Nada mais no projeto depende da arquitetura interna.
"""

import contextlib

import torch.nn as nn
import segmentation_models_pytorch as smp

DROPOUT_TYPES = (nn.Dropout, nn.Dropout2d, nn.Dropout3d)


DECODERS = {
    "unet":          smp.Unet,
    "unetplusplus":  smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "manet":         smp.MAnet,
    "fpn":           smp.FPN,
}


class SarSegmenter(nn.Module):
    def __init__(self, encoder="mit_b2", decoder="unet", num_classes=2,
                 in_channels=2, dropout=0.15, weights="imagenet"):
        super().__init__()
        self.net = DECODERS[decoder](
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.net(x))


def build_model(cfg, weights=None):
    m = cfg["model"]
    return SarSegmenter(
        encoder=m["encoder"],
        decoder=m.get("decoder", "unet"),
        num_classes=cfg["data"]["num_classes"],
        in_channels=m["in_channels"],
        dropout=m["dropout"],
        weights=m["encoder_weights"] if weights is None else weights,
    )


@contextlib.contextmanager
def mc_dropout(model):
    was_training = model.training
    model.eval()
    states = {}
    for mod in model.modules():
        if isinstance(mod, DROPOUT_TYPES):
            states[mod] = mod.training
            mod.train()
    try:
        yield
    finally:
        for mod, prev in states.items():
            mod.train(prev)
        model.train(was_training)