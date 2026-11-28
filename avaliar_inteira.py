"""Compara avaliacao por CenterCrop (protocolo atual) com imagem inteira."""
import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch

from data import SARDataset, discover_pairs, split_by_image
from data.augmentations import sar_to_unit
from models import build_model
from utils.common import get_device, load_config


def carregar(run_dir, device):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["cfg"]


@torch.no_grad()
def predizer_inteira(model, img, device, patch=128, lote=8):
    """Janela deslizante sem sobreposicao sobre a imagem completa."""
    _, h, w = img.shape
    soma = np.zeros((2, h, w), dtype=np.float32)
    ys = list(range(0, h - patch + 1, patch))
    xs = list(range(0, w - patch + 1, patch))
    if ys[-1] != h - patch:
        ys.append(h - patch)
    if xs[-1] != w - patch:
        xs.append(w - patch)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), lote):
        bloco = coords[i:i + lote]
        batch = np.stack([img[:, y:y + patch, x:x + patch] for y, x in bloco])
        logits = model(torch.from_numpy(batch).to(device))
        prob = torch.softmax(logits.float(), 1).cpu().numpy()
        for (y, x), p in zip(bloco, prob):
            soma[:, y:y + patch, x:x + patch] += p
    return soma.argmax(0).astype(np.uint8)


def iou_oleo(pred, ref):
    inter = int(np.logical_and(ref == 1, pred == 1).sum())
    uniao = int(np.logical_or(ref == 1, pred == 1).sum())
    return (inter / uniao if uniao else float("nan")), inter, uniao


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--limite", type=int, default=None)
    args = ap.parse_args()

    device = get_device()
    model, cfg = carregar(args.run, device)
    d = cfg["data"]
    bands = list(d.get("bands", [1]))
    scale = d.get("input_scale", "db")
    patch = d["patch_size"]

    pares = discover_pairs(cfg["paths"]["sar_root"])
    split_seed = int(d.get("split_seed", 42))
    _, val = split_by_image(pares, d["val_fraction"], split_seed)
    print(f"split_seed {split_seed} | {len(val)} imagens de validacao")
    if args.limite:
        val = val[:args.limite]

    ds = SARDataset(val, cfg, train=False)

    inter_f = uniao_f = 0
    inter_c = uniao_c = 0

    print(f"run: {Path(args.run).name} | imagens: {len(val)} | patch {patch}")
    print(f"{'img':>3} | {'oleo full':>9} | {'oleo cent':>9} | "
          f"{'IoU full':>8} | {'IoU cent':>8}")

    for i, (ip, mp) in enumerate(val):
        with rasterio.open(ip) as s:
            raw = s.read(bands).astype("float32")
        with rasterio.open(mp) as s:
            msk = s.read()

        img = np.stack([sar_to_unit(b, d["db_min"], d["db_max"], scale)
                        for b in raw], 0).astype(np.float32)
        ref_full = (msk == 1).astype(np.uint8)

        pred_full = predizer_inteira(model, img, device, patch)
        iou_f, it_f, un_f = iou_oleo(pred_full, ref_full)
        inter_f += it_f
        uniao_f += un_f

        x_c, y_c = ds[i]
        logits_c = model(x_c.unsqueeze(0).to(device))
        pred_c = logits_c.argmax(1)[0].cpu().numpy().astype(np.uint8)
        ref_c = y_c.numpy().astype(np.uint8)
        iou_c, it_c, un_c = iou_oleo(pred_c, ref_c)
        inter_c += it_c
        uniao_c += un_c

        print(f"{i:3d} | {(ref_full == 1).mean() * 100:8.1f}% | "
              f"{(ref_c == 1).mean() * 100:8.1f}% | "
              f"{iou_f:8.4f} | {iou_c:8.4f}")

    print()
    print(f"AGREGADO imagem inteira  -> IoU oleo "
          f"{inter_f / uniao_f if uniao_f else float('nan'):.4f}")
    print(f"AGREGADO recorte central -> IoU oleo "
          f"{inter_c / uniao_c if uniao_c else float('nan'):.4f}")


if __name__ == "__main__":
    main()