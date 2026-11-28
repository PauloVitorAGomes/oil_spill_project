"""Gera paineis VV, VH, mascara, predicao (TP/FP/FN/TN) e incerteza por MC dropout.

Estratifica por fracao de oleo: exibe cenas de cobertura alta, mediana e baixa.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch

from data import SARDataset, discover_pairs, split_by_image
from models import build_model
from utils.common import get_device, load_config
from utils.uncertainty import mc_forward_probs


def carregar(run_dir, device):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck.get("miou", -1)


def mapa_confusao(yn, pn):
    """RGB com TN cinza, TP verde, FP vermelho, FN azul."""
    m = np.zeros((*yn.shape, 3), dtype=np.float32)
    m[(yn == 0) & (pn == 0)] = [0.85, 0.85, 0.85]
    m[(yn == 1) & (pn == 1)] = [0.10, 0.60, 0.30]
    m[(yn == 0) & (pn == 1)] = [0.85, 0.15, 0.15]
    m[(yn == 1) & (pn == 0)] = [0.15, 0.35, 0.85]
    return m


def iou_binario(yn, pn):
    inter = np.logical_and(yn == 1, pn == 1).sum()
    uniao = np.logical_or(yn == 1, pn == 1).sum()
    return float(inter / uniao) if uniao else float("nan")


def painel(fig, ax, x, y, pred, ent, titulo):
    vv, vh = x[0].numpy(), x[1].numpy()
    yn, pn = y.numpy(), pred.numpy()

    for a, img, t, cm in ((ax[0], vv, "VV (dB)", "gray"),
                          (ax[1], vh, "VH (dB)", "gray"),
                          (ax[2], yn, "Mascara", "gray")):
        a.imshow(img, cmap=cm)
        a.set_title(t, fontsize=9)
        a.axis("off")

    ax[3].imshow(mapa_confusao(yn, pn))
    ax[3].set_title("TP verde | FP vermelho | FN azul", fontsize=8)
    ax[3].axis("off")

    im = ax[4].imshow(ent, cmap="inferno")
    ax[4].set_title("Entropia (bits)", fontsize=9)
    ax[4].axis("off")
    fig.colorbar(im, ax=ax[4], fraction=0.046)

    fig.suptitle(titulo, fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="diretorio do run, ex: runs\\A2b_dlv3p_mit_v2")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--n", type=int, default=6, help="total de amostras; divididas em 3 estratos")
    ap.add_argument("--T", type=int, default=20, help="passagens de MC dropout")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = get_device()
    model, miou = carregar(args.run, device)
    nome_run = Path(args.run).name
    out = Path(args.out or f"figuras_{nome_run}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])
    ds = SARDataset(val, cfg, train=False)

    # --- varredura: fracao de oleo e validade da entrada ---
    frac, invalidos = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        frac.append(float((y == 1).float().mean()))
        if float(x.std()) < 1e-8:
            invalidos.append(i)
    frac = np.array(frac)

    print(f"run: {nome_run} | melhor IoU oleo: {miou:.4f}")
    print(f"validacao: {len(ds)} amostras | degeneradas: {len(invalidos)} {invalidos}")
    print(f"oleo: min {frac.min()*100:.1f}% | mediana {np.median(frac)*100:.1f}% "
          f"| max {frac.max()*100:.1f}%")

    # --- estratificacao por fracao de oleo (sem reordenar por indice) ---
    validos = np.array([i for i in range(len(ds)) if i not in invalidos])
    if len(validos) == 0:
        raise SystemExit("Nenhuma amostra valida na validacao.")

    ordem = validos[np.argsort(frac[validos])]     # ascendente por oleo
    por_estrato = max(1, args.n // 3)

    alta = ordem[-por_estrato:].tolist()
    baixa = ordem[:por_estrato].tolist()
    meio_i = len(ordem) // 2
    meio = ordem[max(0, meio_i - por_estrato // 2):
                 meio_i + (por_estrato - por_estrato // 2)].tolist()

    escolha, vistos = [], set()
    for i in alta + meio + baixa:                   # maior -> mediana -> menor
        i = int(i)
        if i not in vistos:
            vistos.add(i)
            escolha.append(i)

    print(f"amostras escolhidas: {escolha}\n")

    # --- figuras ---
    for i in escolha:
        x, y = ds[i]
        probs, ent = mc_forward_probs(model, x.unsqueeze(0).to(device),
                                      T=args.T, use_amp=False)
        pred = probs.argmax(1)[0].cpu()
        ent = ent[0].cpu() if ent.dim() == 3 else ent.reshape(1, *pred.shape).cpu()

        yn, pn = y.numpy(), pred.numpy()
        tp = int(((yn == 1) & (pn == 1)).sum())
        fp = int(((yn == 0) & (pn == 1)).sum())
        fn = int(((yn == 1) & (pn == 0)).sum())
        iou_img = iou_binario(yn, pn)

        fig, ax = plt.subplots(1, 5, figsize=(19, 4.2))
        painel(fig, ax, x, y, pred, ent,
               f"{nome_run} | img {i} | oleo real {frac[i]*100:.1f}% | "
               f"IoU {iou_img:.3f} | TP {tp} FP {fp} FN {fn}")
        fig.tight_layout()
        fig.savefig(out / f"{nome_run}_img{i:03d}.png", dpi=130)
        plt.close(fig)

        print(f"  img{i:03d} | oleo {frac[i]*100:5.1f}% | IoU {iou_img:.3f} | "
              f"TP {tp:6d} | FP {fp:6d} | FN {fn:6d}")

    print(f"\nFiguras em {out.resolve()}")


if __name__ == "__main__":
    main()