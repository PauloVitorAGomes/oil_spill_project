"""Amostragem de patches com vies controlado para a classe positiva.

Motivo: em 88 de 150 imagens o recorte central de 128x128 nao contem oleo.
Se o treino amostra essa regiao, 59% dos exemplos sao fundo puro e o regime
de oleo esparso nunca aparece.

Interface identica ao SARDataset:
  __len__ -> int
  __getitem__(i) -> (x, y), x float32 (C, H, W), y int64 (H, W)
"""
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from data.augmentations import sar_to_unit


class PatchDataset(Dataset):
    def __init__(self, pairs, cfg, train=True, p_positiva=0.5,
                 min_frac=0.02, tentativas=12):
        self.pairs = list(pairs)
        self.cfg = cfg
        self.train = train
        self.p_positiva = float(p_positiva)
        self.min_frac = float(min_frac)
        self.tentativas = int(tentativas)
        d = cfg["data"]
        self.bands = list(d.get("bands", [1]))
        self.patch = int(d["patch_size"])
        self.db_min = float(d["db_min"])
        self.db_max = float(d["db_max"])
        self.scale = d.get("input_scale", "db")

    def __len__(self):
        return len(self.pairs)

    def _ler(self, i):
        ip, mp = self.pairs[i]
        with rasterio.open(str(ip)) as s:
            raw = s.read(self.bands).astype(np.float32)
        with rasterio.open(str(mp)) as s:
            msk = s.read(1)
        img = np.stack([sar_to_unit(b, self.db_min, self.db_max, self.scale)
                        for b in raw], axis=0).astype(np.float32)
        return img, msk

    def _sorteia(self, img, msk):
        _, h, w = img.shape
        p = self.patch
        max_y, max_x = h - p, w - p
        if max_y < 0 or max_x < 0:
            raise RuntimeError(f"cena {img.shape} menor que o patch {p}")
        pede_positivo = (self.train and self.p_positiva > 0
                         and np.random.rand() < self.p_positiva)
        if not pede_positivo:
            return np.random.randint(0, max_y + 1), np.random.randint(0, max_x + 1)
        melhor = None
        for _ in range(self.tentativas):
            y = np.random.randint(0, max_y + 1)
            x = np.random.randint(0, max_x + 1)
            frac = float((msk[y:y + p, x:x + p] == 1).mean())
            if frac > 0 and (melhor is None or frac > melhor[0]):
                melhor = (frac, y, x)
            if frac >= self.min_frac:
                return y, x
        if melhor is not None:
            return melhor[1], melhor[2]
        return np.random.randint(0, max_y + 1), np.random.randint(0, max_x + 1)

    def _augmenta(self, x, y):
        if not self.train:
            return x, y
        if np.random.rand() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if np.random.rand() < 0.5:
            x, y = x[:, ::-1, :], y[::-1, :]
        k = np.random.randint(0, 4)
        if k:
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(0, 1))
        return np.ascontiguousarray(x), np.ascontiguousarray(y)

    def __getitem__(self, i):
        img, msk = self._ler(i)
        y0, x0 = self._sorteia(img, msk)
        p = self.patch
        x = img[:, y0:y0 + p, x0:x0 + p]
        y = msk[y0:y0 + p, x0:x0 + p].astype(np.int64)
        x, y = self._augmenta(x, y)
        return torch.from_numpy(x).float(), torch.from_numpy(y).long()


def fracao_central(pairs, patch=128):
    """Fracao de oleo no recorte central, por imagem. Sem carregar modelo."""
    out = []
    for _, mp in pairs:
        with rasterio.open(str(mp)) as s:
            m = s.read(1)
        lado = min(m.shape)
        off = max(0, (lado - patch) // 2)
        out.append(float((m[off:off + patch, off:off + patch] == 1).mean()))
    return np.array(out)
