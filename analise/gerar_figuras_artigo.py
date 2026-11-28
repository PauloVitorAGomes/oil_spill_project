"""
  1. fig1_dataset_diagnostico.png : patch central vazio vs. denso + histograma de cobertura (150 cenas)
  2. fig2_glcm_canais.png         : [Sigma0_VV, GLCM Homogeneity, GLCM Variance] + máscara (recorte 512x512)
  3. fig5_qualitativo.png         : comparação qualitativa 3x4 (Referência | SegFormer-B2 (sup.) | SegFormer-B2 + GLCM | Mean Teacher + SimMIM)
                                    em cena densa (00800.tif), esparsa recuperada (01184.tif) e esparsa com FP (00019.tif).

Uso:
  python -m analise.gerar_figuras_artigo
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import rasterio
import torch

from avaliar_extensao_a2b import ler_cena_extensao, prob_cena_batched
from avaliar_pareado import carregar, ler_ref
from baselines.threshold_baseline import ler_vv_db, remove_small_objects
import cv2
from data import discover_pairs, split_by_image
from data.augmentations import sar_to_unit
from utils.common import get_device, load_config

OUT_DIR = Path("latex/Figuras")


def fmt_comma(x, decimals=1):
    return f"{x:.{decimals}f}".replace(".", ",")


def ler_vv_unit(tif_path, cfg):
    d = cfg["data"]
    with rasterio.open(str(tif_path)) as s:
        b = min(2, s.count)
        raw = s.read(b).astype(np.float32)
    return sar_to_unit(raw, d["db_min"], d["db_max"], d.get("input_scale", "db"))


def gerar_fig1(cfg, val_pairs, all_pairs):
    """Figura 1 (1x3): patch central vazio (01305.tif), patch denso (00800.tif) e histograma das 150 máscaras."""
    by_name = {Path(ip).name: (ip, mp) for ip, mp in val_pairs}
    p_vazio = by_name["01305.tif"]
    p_denso = by_name["00800.tif"]

    # Calcula frações reais das 150 máscaras
    fracs = []
    for _, mp in all_pairs:
        m = ler_ref(mp)
        fracs.append(float((m == 1).mean() * 100.0))
    fracs = np.array(fracs)
    mediana = float(np.median(fracs))
    n_lt5 = int((fracs < 5.0).sum())

    fig = plt.figure(figsize=(11.4, 3.45))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.0, 0.06, 1.0, 0.28, 1.25], wspace=0.0)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[0, 4])

    for ax, (ip, mp), label in [
        (ax0, p_vazio, "(a) 01305.tif"),
        (ax1, p_denso, "(b) 00800.tif"),
    ]:
        vv = ler_vv_unit(ip, cfg)
        msk = (ler_ref(mp) == 1).astype(np.float32)
        h, w = msk.shape
        patch = 128
        y0, x0 = (h - patch) // 2, (w - patch) // 2
        f_full = float(msk.mean() * 100.0)
        f_cent = float(msk[y0 : y0 + patch, x0 : x0 + patch].mean() * 100.0)

        # Downsample 4x para renderização nítida sem aliasing
        ax.imshow(vv[::4, ::4], cmap="gray", vmin=0.1, vmax=0.75)
        ax.imshow(msk[::4, ::4], cmap="Reds", vmin=0, vmax=1, alpha=0.45)
        rect = Rectangle(
            (x0 / 4.0, y0 / 4.0), patch / 4.0, patch / 4.0,
            fill=False, edgecolor="#FFD700", linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.set_title(
            f"{label}\ncena: {fmt_comma(f_full)}% | patch central: {fmt_comma(f_cent)}%",
            fontsize=9.5, pad=6,
        )
        ax.set_box_aspect(1.0)
        ax.set_xticks([])
        ax.set_yticks([])

    bins = np.linspace(0, min(35, float(fracs.max()) + 1.0), 28)
    ax_h.hist(fracs, bins=bins, color="#1F3864", edgecolor="white", alpha=0.88)
    ax_h.axvline(2.0, color="#C55A11", linestyle="--", linewidth=1.6, label="Corte inferior (2,00%)")
    ax_h.axvline(mediana, color="#375623", linestyle="-.", linewidth=1.8, label=f"Mediana ({fmt_comma(mediana, 2)}%)")
    ax_h.set_title(f"(c) Distribuição nas 150 máscaras\n{n_lt5}/150 cenas < 5% de óleo", fontsize=9.5, pad=6)
    ax_h.set_xlabel("Cobertura de óleo na cena (%)", fontsize=9)
    ax_h.set_ylabel("Número de cenas", fontsize=9)
    ax_h.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_comma(v, 0)))
    ax_h.grid(axis="y", alpha=0.25)
    ax_h.legend(fontsize=8, frameon=True, loc="upper right")
    ax_h.set_box_aspect(1.0 / 1.25)

    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.17, top=0.83)
    destino = OUT_DIR / "fig1_dataset_diagnostico.png"
    fig.savefig(destino, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Salvo: {destino}")


def gerar_fig2(cfg, val_pairs):
    """Figura 2 (1x4): recorte 512x512 da cena 00800.tif mostrando Máscara, VV, GLCM Homogeneity e Variance."""
    by_name = {Path(ip).name: (ip, mp) for ip, mp in val_pairs}
    ip, mp = by_name["00800.tif"]
    msk = (ler_ref(mp) == 1).astype(np.float32)

    glcm_dir = Path(cfg.get("paths", {}).get("glcm_root", "data/processed_glcm"))
    arr = np.load(glcm_dir / "00800.npy", mmap_mode="r")
    vv = np.array(arr[0], dtype=np.float32)
    hom = np.array(arr[1], dtype=np.float32)
    var = np.array(arr[2], dtype=np.float32)

    # Centraliza o recorte 512x512 ao redor do centro de massa da mancha
    ys, xs = np.where(msk > 0)
    cy = int(np.clip(np.median(ys), 256, msk.shape[0] - 256))
    cx = int(np.clip(np.median(xs), 256, msk.shape[1] - 256))
    sl_y, sl_x = slice(cy - 256, cy + 256), slice(cx - 256, cx + 256)

    fig = plt.figure(figsize=(11.8, 2.80))
    gs = GridSpec(
        1, 11, figure=fig,
        width_ratios=[1.0, 0.09, 1.0, 0.09, 1.0, 0.03, 0.055, 0.27, 1.0, 0.03, 0.055],
        wspace=0.0,
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])
    cax2 = fig.add_subplot(gs[0, 6])
    ax3 = fig.add_subplot(gs[0, 8])
    cax3 = fig.add_subplot(gs[0, 10])

    ax0.imshow(vv[sl_y, sl_x], cmap="gray", vmin=0.1, vmax=0.75)
    ax0.imshow(msk[sl_y, sl_x], cmap="Reds", vmin=0, vmax=1, alpha=0.48)
    ax0.set_title("(a) Referência (VV + máscara)", fontsize=9.5, pad=6)

    ax1.imshow(vv[sl_y, sl_x], cmap="gray", vmin=0.1, vmax=0.75)
    ax1.set_title("(b) Canal 1: Sigma0_VV", fontsize=9.5, pad=6)

    im2 = ax2.imshow(hom[sl_y, sl_x], cmap="viridis", vmin=0.45, vmax=0.95)
    ax2.set_title("(c) Canal 2: GLCM Homogeneity", fontsize=9.5, pad=6)
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.ax.tick_params(labelsize=7.5)
    cb2.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_comma(v, 2)))

    im3 = ax3.imshow(var[sl_y, sl_x], cmap="inferno", vmin=0.0, vmax=0.15)
    ax3.set_title("(d) Canal 3: GLCM Variance", fontsize=9.5, pad=6)
    cb3 = fig.colorbar(im3, cax=cax3)
    cb3.ax.tick_params(labelsize=7.5)
    cb3.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_comma(v, 2)))

    for ax in (ax0, ax1, ax2, ax3):
        ax.set_box_aspect(1.0)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.subplots_adjust(left=0.01, right=0.955, bottom=0.04, top=0.87)
    fig.canvas.draw()
    for ax_img, cax in [(ax2, cax2), (ax3, cax3)]:
        p = ax_img.get_position()
        cp = cax.get_position()
        cax.set_position([p.x1 + 0.006, p.y0, cp.width, p.height])

    destino = OUT_DIR / "fig2_glcm_canais.png"
    fig.savefig(destino, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Salvo: {destino}")


def gerar_fig5(cfg, val_pairs):
    """Figura 5 (3x5): Comparação qualitativa em cena completa (seed 42) entre Referência, Limiar global, SegFormer-B2 (sup.), SegFormer-B2 + GLCM e Mean Teacher + SimMIM."""
    dev = get_device()
    by_name = {Path(ip).name: (ip, mp) for ip, mp in val_pairs}
    cenas = [
        ("00800.tif", "00800.tif (densa, 3,8%)"),
        ("01184.tif", "01184.tif (esparsa, 2,6%)"),
        ("00019.tif", "00019.tif (esparsa, 2,1%)"),
    ]
    col_headers = ["Referência", "Limiar global", "SegFormer-B2 (sup.)", "SegFormer-B2 + GLCM", "Mean Teacher + SimMIM"]
    modelos_cfg = [
        ("SegFormer-B2 (sup.)", "runs/A2b_bal_s42"),
        ("SegFormer-B2 + GLCM", "runs/A2b_bal_glcm_s42"),
        ("Mean Teacher + SimMIM", "runs/A3Uv3_mim_s42"),
    ]
    modelos = [(nome, *carregar(rdir, cfg, dev)[:2]) for nome, rdir in modelos_cfg]

    fig, axes = plt.subplots(
        3, 5, figsize=(12.4, 7.1),
        gridspec_kw={"wspace": 0.06, "hspace": 0.16},
    )

    for col_idx, col_title in enumerate(col_headers):
        axes[0, col_idx].text(
            0.5, 1.15, col_title,
            transform=axes[0, col_idx].transAxes,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        )

    for row_idx, (fname, row_label) in enumerate(cenas):
        ip, mp = by_name[fname]
        vv = ler_vv_unit(ip, cfg)
        ref = ler_ref(mp) == 1

        ax_ref = axes[row_idx, 0]
        ax_ref.imshow(vv[::4, ::4], cmap="gray", vmin=0.1, vmax=0.75)
        ax_ref.imshow(ref[::4, ::4].astype(np.float32), cmap="Reds", vmin=0, vmax=1, alpha=0.50)
        ax_ref.set_ylabel(row_label, fontsize=9, fontweight="bold")
        ax_ref.set_title("Máscara real", fontsize=9, pad=4)

        # Coluna 1: Limiar global + limpeza (t = -25,0 dB, sigma = 1,5, min_area = 512 px)
        vv_db = ler_vv_db(ip)
        vv_blur = cv2.GaussianBlur(vv_db, (0, 0), sigmaX=1.5, borderType=cv2.BORDER_REFLECT_101)
        pred_gc = remove_small_objects(vv_blur < -25.0, 512)
        inter_gc = int(np.logical_and(pred_gc, ref).sum())
        uniao_gc = int(np.logical_or(pred_gc, ref).sum())
        iou_gc = inter_gc / uniao_gc if uniao_gc else 0.0

        ax_gc = axes[row_idx, 1]
        ax_gc.imshow(vv[::4, ::4], cmap="gray", vmin=0.1, vmax=0.75)
        ax_gc.imshow(pred_gc[::4, ::4].astype(np.float32), cmap="Reds", vmin=0, vmax=1, alpha=0.52)
        ax_gc.set_title(f"IoU = {fmt_comma(iou_gc, 3)}", fontsize=9, pad=4)

        for col_idx, (nome, model, cfg_run) in enumerate(modelos, start=2):
            img_hwc = ler_cena_extensao(ip, cfg_run)
            prob = prob_cena_batched(model, img_hwc, cfg_run, dev, patch=128, batch_size=32)
            pred = prob.argmax(0) == 1
            inter = int(np.logical_and(pred, ref).sum())
            uniao = int(np.logical_or(pred, ref).sum())
            iou = inter / uniao if uniao else 0.0

            ax = axes[row_idx, col_idx]
            ax.imshow(vv[::4, ::4], cmap="gray", vmin=0.1, vmax=0.75)
            ax.imshow(prob[1, ::4, ::4], cmap="Reds", vmin=0, vmax=1, alpha=0.52)
            ax.set_title(f"IoU = {fmt_comma(iou, 3)}", fontsize=9, pad=4)

    for ax in axes.ravel():
        ax.set_box_aspect(1.0)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.02, top=0.91)
    destino = OUT_DIR / "fig5_qualitativo.png"
    fig.savefig(destino, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Salvo: {destino}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("config/ssl_v3.yaml")
    all_pairs = discover_pairs(cfg["paths"]["sar_root"])
    _, val_pairs = split_by_image(all_pairs, cfg["data"]["val_fraction"], seed=42)

    gerar_fig1(cfg, val_pairs, all_pairs)
    gerar_fig2(cfg, val_pairs)
    gerar_fig5(cfg, val_pairs)


if __name__ == "__main__":
    main()
