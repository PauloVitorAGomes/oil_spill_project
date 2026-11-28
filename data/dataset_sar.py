"""Dataset SAR Sentinel-1 para segmentação binária de manchas de óleo."""
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .augmentations import sar_to_unit, get_labeled_transforms

IMAGE_DIR_NAMES = {"image", "images", "imgs", "img"}
MASK_DIR_NAMES = {"mask", "masks", "labels", "label", "gt", "annotations"}


def _is_tif(p: Path) -> bool:
    return p.suffix.lower() in {".tif", ".tiff"}


def discover_pairs(root):
    """Encontra pares (imagem, máscara) independente do layout do dataset."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Raiz do dataset não encontrada: {root}")

    pairs = []

    img_dirs = [d for d in root.rglob("*") if d.is_dir() and d.name.lower() in IMAGE_DIR_NAMES]
    msk_dirs = [d for d in root.rglob("*") if d.is_dir() and d.name.lower() in MASK_DIR_NAMES]

    for idd in img_dirs:
        for mdd in msk_dirs:
            masks = {p.stem: p for p in mdd.iterdir() if _is_tif(p)}
            for img in idd.iterdir():
                if not _is_tif(img):
                    continue
                cand = masks.get(img.stem) or masks.get(img.stem.replace("image", "mask"))
                if cand is not None:
                    pairs.append((img, cand))

    if not pairs:  # padrão <id>_image.tif / <id>_mask.tif
        files = [p for p in root.rglob("*") if _is_tif(p)]
        by_stem = {p.stem: p for p in files}
        for p in files:
            if p.stem.endswith("_image"):
                alt = by_stem.get(p.stem[: -len("_image")] + "_mask")
                if alt is not None:
                    pairs.append((p, alt))

    pairs = sorted(set(pairs), key=lambda t: str(t[0]))
    if not pairs:
        raise RuntimeError(
            f"Nenhum par imagem/máscara encontrado em {root}. "
            "Confira se existem pastas 'images' e 'masks' ou sufixos _image/_mask."
        )
    return pairs


def scene_key(path):
    """Chave de agrupamento por cena — evita vazamento entre treino e validação."""
    stem = Path(path).stem
    stem = stem.replace("_image", "").replace("_mask", "")
    digits = "".join(ch if ch.isdigit() else " " for ch in stem).split()
    return digits[0] if digits else stem


def split_by_image(pairs, val_fraction=0.2, seed=42):
    keys = sorted({scene_key(p[0]) for p in pairs})
    if len(keys) < 2:
        return pairs, []
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_val = min(max(1, int(round(len(keys) * val_fraction))), len(keys) - 1)
    val_keys = set(keys[:n_val])
    train = [p for p in pairs if scene_key(p[0]) not in val_keys]
    val = [p for p in pairs if scene_key(p[0]) in val_keys]
    return train, val


class SARDataset(Dataset):
    def __init__(self, pairs, cfg, train=True):
        self.pairs = pairs
        d = cfg["data"]
        self.patch = d["patch_size"]
        self.db_min = d["db_min"]
        self.db_max = d["db_max"]
        self.ignore = d["ignore_index"]
        self.num_classes = d["num_classes"]
        self.mask_mode = d.get("mask_mode", "auto")
        self.bands = list(d.get("bands", [1]))
        self.tf = get_labeled_transforms(self.patch, train)
        self._palette = None
        self.scale = d.get("input_scale", "db")

    def __len__(self):
        return len(self.pairs)

    def _build_palette(self, max_files=200):
        found = set()
        for _, mp in self.pairs[:max_files]:
            with rasterio.open(mp) as src:
                if src.count < 3:
                    return None
                arr = src.read([1, 2, 3]).transpose(1, 2, 0).reshape(-1, 3)
            for c in np.unique(arr, axis=0):
                found.add(tuple(int(v) for v in c))
        return sorted(found)

    def _to_index(self, msk):
        if msk.ndim == 2 or msk.shape[0] == 1:
            out = msk.reshape(msk.shape[-2:]).astype(np.int64)
            out[(out < 0) | (out >= self.num_classes)] = self.ignore
            return out

        if self._palette is None and self.mask_mode != "index":
            self._palette = self._build_palette()
        if self._palette is None:
            raise RuntimeError(
                "Máscara RGB encontrada, mas não foi possível montar a paleta. "
                "Use máscaras de índice único ou ajuste config.data.mask_mode."
            )
        rgb = msk[:3].transpose(1, 2, 0)
        out = np.full(rgb.shape[:2], self.ignore, dtype=np.int64)
        for idx, color in enumerate(self._palette[: self.num_classes]):
            out[np.all(rgb == np.array(color, dtype=rgb.dtype), axis=-1)] = idx
        return out

    def _to_chw(self, arr):
        if torch.is_tensor(arr):
            return arr.float()
        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[..., None]
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        with rasterio.open(ip) as src:
            raw = src.read(self.bands).astype(np.float32)
        with rasterio.open(mp) as src:
            msk = src.read()

        canais = [sar_to_unit(b, self.db_min, self.db_max, self.scale) for b in raw]
        img = np.stack(canais, axis=-1)
        mask = self._to_index(msk).astype(np.uint8)

        out = self.tf(image=img, mask=mask)
        return self._to_chw(out["image"]), torch.from_numpy(
            np.ascontiguousarray(out["mask"]).astype(np.int64)
        )