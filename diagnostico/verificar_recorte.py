"""Diagnostico de geometria do recorte central.

Compara, para cada imagem, tres coisas:
  1. predicao do recorte central lido direto da cena (o que o dataset ve)
  2. predicao do bloco central extraido da inferencia em imagem inteira
  3. referencia do dataset de validacao

Se 1 e 2 divergirem, a coluna 'IoU cent' do avaliar_inteira.py mede outro
recorte, ou um recorte com contexto diferente. Se coincidirem, a diferenca
numerica esta no calculo da metrica, nao na geometria.

Uso:
  python verificar_recorte.py --run runs\\A3U_mit_ssl_s2 --limit 3
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch

from data import SARDataset, discover_pairs, split_by_image
from data.augmentations import sar_to_unit
from models import build_model
from utils.common import get_device, load_config


def carregar_modelo(run_dir, cfg, dev):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=dev, weights_only=False)
    m = build_model(cfg).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck.get("epoch"), ck.get("miou")


def ler_cena(path, cfg):
    """Le a cena completa em HWC, no mesmo intervalo do dataset."""
    d = cfg["data"]
    with rasterio.open(path) as src:
        raw = src.read(list(d.get("bands", [1]))).astype(np.float32)
    return np.stack([sar_to_unit(b, d["db_min"], d["db_max"]) for b in raw], axis=-1)


def prob_bloco(model, bloco_hwc, dev):
    x = torch.from_numpy(
        np.ascontiguousarray(np.transpose(bloco_hwc, (2, 0, 1)))
    ).float()[None].to(dev)
    with torch.no_grad():
        return torch.softmax(model(x).float(), 1)[0].cpu().numpy()


def prob_imagem_inteira(model, img_hwc, cfg, dev, patch):
    h, w, _ = img_hwc.shape
    nc = int(cfg["data"]["num_classes"])
    prob = np.zeros((nc, h, w), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, h - patch + 1, patch):
            for j in range(0, w - patch + 1, patch):
                prob[:, i:i + patch, j:j + patch] = prob_bloco(
                    model, img_hwc[i:i + patch, j:j + patch, :], dev
                )
    return prob


def iou_oleo(pred, ref, cls=1):
    p, r = pred == cls, ref == cls
    u = int(np.logical_or(p, r).sum())
    if u == 0:
        return float("nan")
    return float(np.logical_and(p, r).sum() / u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--offset", type=int, default=-1,
                    help="-1 usa (lado - patch) // 2, o centro geometrico")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dev = get_device()
    patch = int(cfg["data"]["patch_size"])
    split_seed = int(cfg["data"].get("split_seed", cfg["seed"]))

    pairs = discover_pairs(cfg["paths"]["sar_root"])
    _, val_pairs = split_by_image(pairs, cfg["data"]["val_fraction"], split_seed)
    ds = SARDataset(val_pairs, cfg, train=False)

    model, epoca, miou = carregar_modelo(args.run, cfg, dev)
    print(f"run {args.run} | epoca {epoca} | miou registrado {miou}")
    print(f"patch {patch} | val {len(val_pairs)} | imagens {args.limit}")

    for i in range(min(args.limit, len(ds))):
        img = ler_cena(val_pairs[i][0], cfg)
        lado = img.shape[0]
        off = args.offset if args.offset >= 0 else (lado - patch) // 2

        x_ds, y_ds = ds[i]
        ref = y_ds.numpy()

        bloco = img[off:off + patch, off:off + patch, :]
        # Confere que a leitura manual reproduz exatamente o tensor do dataset.
        dif_entrada = float(np.abs(
            x_ds.numpy() - np.transpose(bloco, (2, 0, 1))
        ).max())

        p_direto = prob_bloco(model, bloco, dev)
        p_inteira = prob_imagem_inteira(model, img, cfg, dev, patch)
        p_bloco = p_inteira[:, off:off + patch, off:off + patch]

        pred_direto = p_direto.argmax(0)
        pred_bloco = p_bloco.argmax(0)

        print()
        print(f"img {i:02d} | lado {lado} | offset {off} | "
              f"oleo na ref central {(ref == 1).mean() * 100:.1f}%")
        print(f"  entrada manual vs dataset: max |dx| {dif_entrada:.6f}")
        print(f"  pixels divergentes direto vs bloco-da-inteira: "
              f"{int((pred_direto != pred_bloco).sum())} | "
              f"max |dp| {float(np.abs(p_direto - p_bloco).max()):.6f}")
        print(f"  IoU oleo direto {iou_oleo(pred_direto, ref):.4f} | "
              f"bloco-da-inteira {iou_oleo(pred_bloco, ref):.4f}")


if __name__ == "__main__":
    main()