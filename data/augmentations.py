"""Transformações e normalização radiométrica para SAR Sentinel-1."""
import numpy as np
import albumentations as A


def sar_to_unit(x, db_min=-45.0, db_max=10.0, input_scale="db"):
    """Converte backscatter para [0,1] usando clip fixo em dB.

    input_scale: "db"     -> dado já em decibel (padrão; não converte)
                 "linear" -> dado em amplitude linear (converte para dB)
                 "auto"   -> heurística por faixa (evite em produção)
    """
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=db_min, posinf=db_max, neginf=db_min)

    if input_scale == "linear":
        x = 10.0 * np.log10(np.clip(x, 1e-6, None))
    elif input_scale == "auto":
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        if lo >= 0.0 and hi <= 1.5:
            x = 10.0 * np.log10(np.clip(x, 1e-6, None))

    x = np.clip(x, db_min, db_max)
    return ((x - db_min) / (db_max - db_min)).astype(np.float32)


def get_labeled_transforms(patch_size=256, train=True):
    if train:
        ops = [
            A.RandomResizedCrop(size=(patch_size, patch_size), scale=(0.85, 1.0),
                    ratio=(0.75, 1.33), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=1.0),
        ]
    else:
        ops = [A.CenterCrop(height=patch_size, width=patch_size,
                    pad_if_needed=True, p=1.0)]
    return A.Compose(ops)


def get_unlabeled_transforms(patch_size=256):
    return A.Compose([
        A.RandomCrop(height=patch_size, width=patch_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ])


def add_speckle(x, looks=4.0, rng=None):
    """Speckle multiplicativo (gamma com L looks, média 1).

    Perturbação fisicamente motivada do SAR — usada como input do student,
    enquanto o teacher recebe a versão limpa.
    """
    rng = rng if rng is not None else np.random.default_rng()
    noise = rng.gamma(shape=looks, scale=1.0 / looks, size=x.shape).astype(np.float32)
    return np.clip(x * noise, 0.0, 1.0)