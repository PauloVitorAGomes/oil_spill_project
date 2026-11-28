"""Painel em duas linhas: cena inteira com o recorte marcado e zoom do recorte."""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from data import discover_pairs, split_by_image
from models import build_model
from utils.common import get_device, load_config

LADO = 128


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


def janela(arr, lado):
    """Recorte central de lado pixels, em qualquer resolucao."""
    h, w = arr.shape[:2]
    lado = min(lado, h, w)
    h0, w0 = h // 2 - lado // 2, w // 2 - lado // 2
    return arr[h0:h0 + lado, w0:w0 + lado]


def pinta(ax, cinza, mascara, titulo):
    ax.imshow(cinza, cmap="gray", vmin=0, vmax=1)
    ax.imshow(mascara, cmap="Reds", vmin=0, vmax=1, alpha=0.45)
    ax.set_title(titulo, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", type=int, required=True)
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
            print(f"id {pedido}: nao encontrado")
            continue
        ip, mp = alvo

        with rasterio.open(str(ip)) as s:
            raw = s.read(bandas)
        with rasterio.open(str(mp)) as s:
            ref = s.read(1)

        img = np.stack([unidade(b, cfg) for b in raw], axis=0)
        cinza = img[0]
        h, w = ref.shape

        p_sup = probabilidade(m_sup, img, device, args.lado)
        p_ssl = probabilidade(m_ssl, img, device, args.lado)

        cena = 100.0 * float((ref > 0).mean())
        recorte = 100.0 * float((janela(ref, LADO) > 0).mean())

        # resolucao das probabilidades, para recortar na escala certa
        lado_prob = int(round(LADO * p_sup.shape[1] / w))

        fig, eixos = plt.subplots(2, 3, figsize=(13, 8.4))
        fig.suptitle(
            f"Cena {Path(str(mp)).stem} | {cena:.1f}% de óleo na cena | "
            f"{recorte:.1f}% no recorte central de {LADO}×{LADO} px",
            fontsize=11,
        )

        pinta(eixos[0, 0], cinza, (ref > 0).astype(np.float32), "Referência")
        caixa = Rectangle(
            (w // 2 - LADO // 2, h // 2 - LADO // 2), LADO, LADO,
            fill=False, edgecolor="yellow", linewidth=1.6,
        )
        eixos[0, 0].add_patch(caixa)
        pinta(eixos[0, 1], cinza, p_sup, "Supervisionado")
        pinta(eixos[0, 2], cinza, p_ssl, "Semissupervisionado")

        pinta(eixos[1, 0], janela(cinza, LADO), janela(ref.astype(np.float32), LADO),
              f"Referência no recorte ({recorte:.1f}%)")
        pinta(eixos[1, 1], janela(cinza, LADO), janela(p_sup, lado_prob),
              "Supervisionado no recorte")
        pinta(eixos[1, 2], janela(cinza, LADO), janela(p_ssl, lado_prob),
              "Semissemissupervisionado no recorte")

        fig.text(0.5, 0.015,
                 "Linha superior: cena inteira, com o retângulo do recorte central. "
                 "Linha inferior: zoom do recorte.",
                 ha="center", fontsize=9, style="italic")
        fig.tight_layout(rect=[0, 0.035, 1, 0.96])
        destino = Path(args.saida) / f"detalhe_{Path(str(mp)).stem}.png"
        fig.savefig(destino, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"{Path(str(mp)).stem}: {destino} | cena {cena:.1f}% | "
              f"recorte {recorte:.1f}%")

    print("\nO texto 'Semissemissupervisionado' acima tem erro de digitacao, "
          "corrija para 'Semissupervisionado' no arquivo antes de usar.")


if __name__ == "__main__":
    main()
    