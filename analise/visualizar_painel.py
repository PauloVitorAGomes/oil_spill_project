"""Painel de tres vias: referencia, supervisionado e semissupervisionado.

"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from data import discover_pairs, split_by_image
from models import build_model
from utils.common import get_device, load_config


def codigo(nome):
    nums = re.findall(r"\d+", Path(str(nome)).stem)
    return str(int(nums[-1])) if nums else Path(str(nome)).stem.lower()


def unidade(raw, cfg):
    d = cfg["data"]
    lo, hi = float(d["db_min"]), float(d["db_max"])
    x = np.nan_to_num(raw.astype(np.float32), nan=lo, posinf=hi, neginf=lo)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def carrega(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


@torch.no_grad()
def probabilidade(model, img, device, lado):
    x = torch.from_numpy(img).float().unsqueeze(0).to(device)
    if x.shape[-1] != lado:
        x = F.interpolate(x, size=(lado, lado), mode="bilinear", align_corners=False)
    logits = model(x)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    return torch.softmax(logits.float(), dim=1)[:, 1].squeeze(0).cpu().numpy()


def sobrepoe(ax, cinza, mascara, titulo):
    ax.imshow(cinza, cmap="gray", vmin=0, vmax=1)
    ax.imshow(mascara, cmap="Reds", vmin=0, vmax=1, alpha=0.45)
    ax.set_title(titulo, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", type=int)
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--sup", default="runs/A1b_bal/best.pt")
    ap.add_argument("--ssl", default="runs/A3Uv3_s42/best.pt")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--lado", type=int, default=768)
    ap.add_argument("--saida", default="figuras")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["data"].get("split_seed", cfg.get("seed", 42)))
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], seed)

    frac = {}
    for _, mp in val:
        with rasterio.open(str(mp)) as s:
            m = s.read(1)
        frac[codigo(mp)] = 100.0 * float((m > 0).mean())

    if args.listar or not args.ids:
        print(f"{len(val)} imagens de validacao. Indice usado no relatorio:")
        for i, (ip, mp) in enumerate(val):
            print(f"  [{i:2d}] {Path(str(mp)).stem:10s} codigo {codigo(mp):>5s}"
                  f"  {frac[codigo(mp)]:5.1f}% de oleo")
        print("\nRode: python visualizar_painel.py --ids 14 18")
        return

    por_indice = {i: (ip, mp) for i, (ip, mp) in enumerate(val)}
    por_codigo = {codigo(mp): (ip, mp) for ip, mp in val}

    device = get_device()
    m_sup = carrega(args.sup, device)
    m_ssl = carrega(args.ssl, device)
    Path(args.saida).mkdir(parents=True, exist_ok=True)
    bandas = list(cfg["data"].get("bands", [1]))

    for pedido in args.ids:
        alvo = por_indice.get(pedido) or por_codigo.get(str(pedido))
        if alvo is None:
            print(f"id {pedido}: nao encontrado. Rode com --listar")
            continue
        ip, mp = alvo

        with rasterio.open(str(ip)) as s:
            raw = s.read(bandas)
        with rasterio.open(str(mp)) as s:
            ref = s.read(1)

        img = np.stack([unidade(b, cfg) for b in raw], axis=0)
        cinza = img[0]

        p_sup = probabilidade(m_sup, img, device, args.lado)
        p_ssl = probabilidade(m_ssl, img, device, args.lado)

        fig, eixos = plt.subplots(1, 3, figsize=(12, 4.4))
        sobrepoe(eixos[0], cinza, (ref > 0).astype(np.float32), "Referência")
        sobrepoe(eixos[1], cinza, p_sup, "Supervisionado")
        sobrepoe(eixos[2], cinza, p_ssl, "Semissupervisionado")

        f = frac[codigo(mp)]
        fig.suptitle(
            f"Cena {Path(str(mp)).stem} | {f:.1f}% de óleo na cena | "
            f"intensidade da classe óleo",
            fontsize=10,
        )
        fig.tight_layout()
        destino = Path(args.saida) / f"painel_{Path(str(mp)).stem}.png"
        fig.savefig(destino, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"{Path(str(mp)).stem}: {destino} | {f:.1f}% de oleo na cena")


if __name__ == "__main__":
    main()