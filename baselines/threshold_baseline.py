"""Baselines clássicos de limiarização em Sigma0_VV (sem aprendizado neural).

Variantes implementadas (todas sobre a Banda 2 Sigma0_VV em dB, faixa [-45, 10]):
  A. Otsu (unsupervised, zero rótulos):
     - otsu_raw   : Otsu por cena (256 níveis), zero parâmetros ajustados.
     - otsu_clean : GaussianBlur(sigma=1.5) + Otsu por cena + remoção de objetos pequenos
                    (min_area escolhido estritamente nas 120 cenas de treino).
  B. Limiar global calibrado no treino:
     - global_raw   : varredura de t em [-35, -10] dB nas 120 cenas de treino.
     - global_clean : GaussianBlur(sigma=1.5) + varredura (t, min_area) no treino.
  C. Limiar adaptativo local calibrado no treino (janela fixa 101x101 px):
     - adaptive_raw   : vv < media_local - k * desvio_local (k varrido no treino).
     - adaptive_clean : GaussianBlur(sigma=1.5) + janela 101x101 + varredura (k, min_area) no treino.

Avaliação idêntica aos modelos neurais: 30 cenas de validação em 2048x2048 (hash 814b38785946),
mesma métrica de IoU, mesma estratificação (esparsas/densas) e mesmo bootstrap pareado (10.000
reamostragens, semente 42) contra a média das 3 seeds de A1b_bal, A2b_bal e A3Uv3 + MIM.

Uso:
  python baselines/threshold_baseline.py
"""
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avaliar_extensao_a2b import carregar_grupo_per_image
from avaliar_pareado import bootstrap_pareado, ler_ref, t_pareado
from data import discover_pairs, split_by_image
from prepare_dataset import split_fingerprint_crossplatform
from utils.common import load_config


DB_MIN = -45.0
DB_MAX = 10.0
GAUSS_SIGMA = 1.5
ADAPT_WIN = 101
MIN_AREAS = [256, 512, 1024, 2500]


def iou_oleo(pred_bool: np.ndarray, ref: np.ndarray) -> float:
    """Mesma fórmula de IoU da classe óleo de avaliar_pareado.py e avaliar_extensao_a2b.py."""
    p = np.asarray(pred_bool, dtype=bool)
    r = np.asarray(ref) == 1
    uniao = int(np.logical_or(p, r).sum())
    if uniao == 0:
        return float("nan")
    inter = int(np.logical_and(p, r).sum())
    return float(inter / uniao)


def ler_vv_db(img_path) -> np.ndarray:
    """Lê a Banda 2 (Sigma0_VV em dB) e aplica exatamente o mesmo recorte radiométrico [-45, 10] dB."""
    with rasterio.open(str(img_path)) as src:
        band_idx = min(2, src.count)
        raw = src.read(band_idx).astype(np.float32)
    raw = np.nan_to_num(raw, nan=DB_MIN, posinf=DB_MAX, neginf=DB_MIN)
    return np.clip(raw, DB_MIN, DB_MAX)


def to_uint8_db(vv_db: np.ndarray) -> np.ndarray:
    norm = (vv_db - DB_MIN) / (DB_MAX - DB_MIN)
    return np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)


def remove_small_objects(mask_bool: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask_bool
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(mask_bool, dtype=bool)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = areas[1:] >= min_area
    return keep[labels]


def otsu_predict(vv_db: np.ndarray):
    u8 = to_uint8_db(vv_db)
    t_u8, bin_img = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t_db = DB_MIN + (float(t_u8) / 255.0) * (DB_MAX - DB_MIN)
    return bin_img > 0, t_db


def local_mean_std(vv_db: np.ndarray, win: int = ADAPT_WIN):
    mean = cv2.boxFilter(vv_db, ddepth=cv2.CV_32F, ksize=(win, win), borderType=cv2.BORDER_REFLECT_101)
    mean_sq = cv2.boxFilter(vv_db * vv_db, ddepth=cv2.CV_32F, ksize=(win, win), borderType=cv2.BORDER_REFLECT_101)
    var = np.maximum(mean_sq - mean * mean, 1e-8)
    std = np.sqrt(var)
    return mean, std


def sweep_ious_by_hist(scores: np.ndarray, ref_bool: np.ndarray, thresholds: np.ndarray, less_than: bool = True):
    """Calcula IoU exato para todos os limiares em O(N_px) via histograma cumulativo."""
    if less_than:
        edges = np.concatenate(([-np.inf], thresholds, [np.inf]))
        h_pos, _ = np.histogram(scores[ref_bool], bins=edges)
        h_neg, _ = np.histogram(scores[~ref_bool], bins=edges)
        tp = np.cumsum(h_pos[:-1], dtype=np.int64)
        fp = np.cumsum(h_neg[:-1], dtype=np.int64)
    else:
        edges = np.concatenate(([-np.inf], thresholds, [np.inf]))
        h_pos, _ = np.histogram(scores[ref_bool], bins=edges)
        h_neg, _ = np.histogram(scores[~ref_bool], bins=edges)
        tp = np.cumsum(h_pos[::-1], dtype=np.int64)[::-1][1:]
        fp = np.cumsum(h_neg[::-1], dtype=np.int64)[::-1][1:]
    ref_area = int(ref_bool.sum())
    union = ref_area + fp
    ious = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return ious


def ious_for_min_areas(bin_mask: np.ndarray, ref_bool: np.ndarray, min_areas: list[int]) -> list[float]:
    ref_area = int(ref_bool.sum())
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        val = float("nan") if ref_area == 0 else 0.0
        return [val for _ in min_areas]
    areas = stats[1:, cv2.CC_STAT_AREA]
    tp_per_c = np.bincount(labels[ref_bool], minlength=num_labels)[1:]
    out = []
    for m_a in min_areas:
        keep = areas >= m_a
        inter = int(tp_per_c[keep].sum())
        pred_area = int(areas[keep].sum())
        union = pred_area + ref_area - inter
        out.append(float("nan") if union == 0 else float(inter / union))
    return out


def inspecionar_escala_e_terra(all_pairs):
    """Confirma escala dB nos .tif/.npy e verifica presença de terra ou nodata nas 150 cenas."""
    mask_vals = set()
    b1_min, b1_max = float("inf"), float("-inf")
    b2_min, b2_max = float("inf"), float("-inf")
    nodata_zero_scenes = []
    bright_land_scenes = []
    for ip, mp in all_pairs:
        with rasterio.open(str(ip)) as s:
            b1 = s.read(1)
            b2 = s.read(2)
            b1_min = min(b1_min, float(np.nanmin(b1)))
            b1_max = max(b1_max, float(np.nanmax(b1)))
            b2_min = min(b2_min, float(np.nanmin(b2)))
            b2_max = max(b2_max, float(np.nanmax(b2)))
            zfrac = float(((b2 == 0) | np.isnan(b2) | (b2 < -45.0)).mean())
            if zfrac > 0.01:
                nodata_zero_scenes.append((Path(ip).name, round(zfrac * 100.0, 2)))
            hfrac = float(((b2 > -5.0) & (b2 != 0)).mean())
            if hfrac > 0.01:
                bright_land_scenes.append((Path(ip).name, round(hfrac * 100.0, 2)))
        with rasterio.open(str(mp)) as ms:
            mask_vals.update(np.unique(ms.read(1)).tolist())

    npy_info = None
    npy_sample = Path("data/processed_glcm/00800.npy")
    if npy_sample.exists():
        arr = np.load(npy_sample, mmap_mode="r")
        npy_info = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "vv_unit_range": [round(float(arr[0].min()), 4), round(float(arr[0].max()), 4)],
        }
    return {
        "tif_band1_vh_db_range": [round(b1_min, 2), round(b1_max, 2)],
        "tif_band2_vv_db_range": [round(b2_min, 2), round(b2_max, 2)],
        "mask_unique_values": sorted(mask_vals),
        "land_mask_present": False,
        "scenes_gt1pct_bright_gt_neg5db": bright_land_scenes,
        "scenes_gt1pct_nodata_or_zero_count": len(nodata_zero_scenes),
        "scenes_gt1pct_nodata_or_zero_examples": nodata_zero_scenes,
        "npy_glcm_info": npy_info,
    }


def gerar_figura_otsu(val_pairs, cfg, cena_nome="00800.tif", destino="latex/Figuras/fig_otsu_baseline.png"):
    by_name = {Path(ip).name: (ip, mp) for ip, mp in val_pairs}
    ip, mp = by_name[cena_nome]
    vv_db = ler_vv_db(ip)
    ref = ler_ref(mp) == 1
    pred_otsu, t_db = otsu_predict(vv_db)
    iou_val = iou_oleo(pred_otsu, ref)
    oil_pct = float(ref.mean() * 100.0)

    p2, p98 = np.percentile(vv_db, [2, 98])
    vv_vis = np.clip((vv_db - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)

    def fmt_comma(v, dec=1):
        return f"{v:.{dec}f}".replace(".", ",")

    fig = plt.figure(figsize=(12.0, 3.0))
    gs = GridSpec(1, 7, figure=fig, width_ratios=[1.0, 0.25, 1.15, 0.14, 1.0, 0.07, 1.0], wspace=0.0)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])
    ax3 = fig.add_subplot(gs[0, 6])

    ax0.imshow(vv_vis[::4, ::4], cmap="gray", vmin=0.0, vmax=1.0)
    ax0.set_title(rf"(a) {cena_nome} ($\sigma^0_{{VV}}$)" + f"\ncontraste 2%--98% ([{fmt_comma(p2)}; {fmt_comma(p98)}] dB)", fontsize=9, pad=6)
    ax0.set_box_aspect(1.0)
    ax0.set_xticks([])
    ax0.set_yticks([])

    vals = vv_db[::2, ::2].ravel()
    lo_h, hi_h = float(np.percentile(vals, 0.2)), float(np.percentile(vals, 99.8))
    ax1.hist(vals, bins=60, range=(lo_h, hi_h), color="#1F3864", alpha=0.85, density=True)
    ax1.axvline(t_db, color="#C55A11", linestyle="--", linewidth=1.8, label=f"Otsu ({fmt_comma(t_db, 2)} dB)")
    ax1.set_title(r"(b) Histograma de $\sigma^0_{VV}$" + f"\ncorte Otsu = {fmt_comma(t_db, 2)} dB", fontsize=9, pad=6)
    ax1.set_xlabel("Retroespalhamento (dB)", fontsize=8.5)
    ax1.set_ylabel("Densidade", fontsize=8.5)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_comma(v, 0)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_comma(v, 2)))
    ax1.tick_params(labelsize=7.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax1.set_box_aspect(1.0 / 1.15)

    ax2.imshow(vv_vis[::4, ::4], cmap="gray", vmin=0.0, vmax=1.0)
    ax2.imshow(pred_otsu[::4, ::4].astype(np.float32), cmap="Reds", vmin=0, vmax=1, alpha=0.50)
    ax2.set_title(f"(c) Predição Otsu (0 rótulos)\nIoU = {fmt_comma(iou_val, 3)}", fontsize=9, pad=6)
    ax2.set_box_aspect(1.0)
    ax2.set_xticks([])
    ax2.set_yticks([])

    ax3.imshow(vv_vis[::4, ::4], cmap="gray", vmin=0.0, vmax=1.0)
    ax3.imshow(ref[::4, ::4].astype(np.float32), cmap="Reds", vmin=0, vmax=1, alpha=0.50)
    ax3.set_title(f"(d) Máscara de referência\ncobertura real = {fmt_comma(oil_pct, 1)}%", fontsize=9, pad=6)
    ax3.set_box_aspect(1.0)
    ax3.set_xticks([])
    ax3.set_yticks([])

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.18, top=0.82)
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Figura Otsu salva em: {destino} (cena={cena_nome}, t_otsu={t_db:.2f} dB, IoU={iou_val:.4f})")
    return {"cena": cena_nome, "t_otsu_db": round(t_db, 4), "iou_otsu_raw": round(iou_val, 4), "oil_pct": round(oil_pct, 2)}


def main():
    t_start = time.perf_counter()
    cfg = load_config("config/ssl_v3.yaml")
    all_pairs = discover_pairs(cfg["paths"]["sar_root"])
    train_pairs, val_pairs = split_by_image(all_pairs, cfg["data"]["val_fraction"], seed=42)
    fp = split_fingerprint_crossplatform(val_pairs)
    assert fp == "814b38785946", f"Hash inválido: {fp}"
    print(f"Partição confirmada | hash={fp} | treino={len(train_pairs)} | val={len(val_pairs)}")

    # Verificação de vazamento estrita
    train_set = {Path(ip).name for ip, _ in train_pairs}
    val_set = {Path(ip).name for ip, _ in val_pairs}
    assert len(train_set & val_set) == 0, "Vazamento detectado entre treino e validação!"

    print("Verificando escala dB e máscaras nas 150 cenas...")
    escala_info = inspecionar_escala_e_terra(all_pairs)
    print("Escala/terra:", json.dumps(escala_info, indent=2, ensure_ascii=False))

    # ==========================================================
    # FASE 1: Calibração ESTRITAMENTE nas 120 cenas de treino
    # ==========================================================
    t_grid = np.round(np.linspace(-35.0, -10.0, 101), 4)
    k_grid = np.round(np.linspace(0.5, 3.5, 61), 4)

    otsu_clean_ious = np.zeros((len(train_pairs), len(MIN_AREAS)), dtype=np.float64)
    glob_raw_ious = np.zeros((len(train_pairs), len(t_grid)), dtype=np.float64)
    adapt_raw_ious = np.zeros((len(train_pairs), len(k_grid)), dtype=np.float64)
    otsu_raw_train = []

    print("\n[Treino 120 cenas] Passagem 1: Otsu, global_raw e adaptive_raw...")
    for idx, (ip, mp) in enumerate(train_pairs):
        vv = ler_vv_db(ip)
        ref_bool = ler_ref(mp) == 1

        pred_or, _ = otsu_predict(vv)
        otsu_raw_train.append(iou_oleo(pred_or, ref_bool))

        vv_blur = cv2.GaussianBlur(vv, (0, 0), sigmaX=GAUSS_SIGMA, borderType=cv2.BORDER_REFLECT_101)
        pred_oc, _ = otsu_predict(vv_blur)
        otsu_clean_ious[idx] = ious_for_min_areas(pred_oc, ref_bool, MIN_AREAS)

        glob_raw_ious[idx] = sweep_ious_by_hist(vv, ref_bool, t_grid, less_than=True)

        mean_l, std_l = local_mean_std(vv, ADAPT_WIN)
        z_score = (mean_l - vv) / std_l
        adapt_raw_ious[idx] = sweep_ious_by_hist(z_score, ref_bool, k_grid, less_than=False)

    otsu_clean_means = np.nanmean(otsu_clean_ious, axis=0)
    best_otsu_min_area = MIN_AREAS[int(np.argmax(otsu_clean_means))]

    glob_raw_means = np.nanmean(glob_raw_ious, axis=0)
    t_raw_best = float(t_grid[int(np.argmax(glob_raw_means))])

    adapt_raw_means = np.nanmean(adapt_raw_ious, axis=0)
    k_raw_best = float(k_grid[int(np.argmax(adapt_raw_means))])

    print(f"  otsu_raw (treino, ref): {np.nanmean(otsu_raw_train):.4f}")
    print(f"  otsu_clean melhor min_area={best_otsu_min_area} (treino={np.max(otsu_clean_means):.4f})")
    print(f"  global_raw melhor t={t_raw_best:.2f} dB (treino={np.max(glob_raw_means):.4f})")
    print(f"  adaptive_raw melhor k={k_raw_best:.2f} (treino={np.max(adapt_raw_means):.4f})")

    # Passagem 2 no treino: varrer limiares com limpeza morfológica em torno dos ótimos brutos
    t_clean_grid = np.round(np.arange(t_raw_best - 3.0, t_raw_best + 3.01, 0.5), 4)
    k_clean_grid = np.round(np.arange(max(0.25, k_raw_best - 0.75), k_raw_best + 0.76, 0.25), 4)

    glob_clean_ious = np.zeros((len(train_pairs), len(t_clean_grid), len(MIN_AREAS)), dtype=np.float64)
    adapt_clean_ious = np.zeros((len(train_pairs), len(k_clean_grid), len(MIN_AREAS)), dtype=np.float64)

    print("[Treino 120 cenas] Passagem 2: global_clean e adaptive_clean...")
    for idx, (ip, mp) in enumerate(train_pairs):
        vv = ler_vv_db(ip)
        ref_bool = ler_ref(mp) == 1
        vv_blur = cv2.GaussianBlur(vv, (0, 0), sigmaX=GAUSS_SIGMA, borderType=cv2.BORDER_REFLECT_101)

        for ti, t_val in enumerate(t_clean_grid):
            glob_clean_ious[idx, ti] = ious_for_min_areas(vv_blur < t_val, ref_bool, MIN_AREAS)

        mean_b, std_b = local_mean_std(vv_blur, ADAPT_WIN)
        z_blur = (mean_b - vv_blur) / std_b
        for ki, k_val in enumerate(k_clean_grid):
            adapt_clean_ious[idx, ki] = ious_for_min_areas(z_blur > k_val, ref_bool, MIN_AREAS)

    gc_means = np.nanmean(glob_clean_ious, axis=0)
    gc_ti, gc_ai = np.unravel_index(int(np.argmax(gc_means)), gc_means.shape)
    t_clean_best = float(t_clean_grid[gc_ti])
    t_clean_min_area = int(MIN_AREAS[gc_ai])

    ac_means = np.nanmean(adapt_clean_ious, axis=0)
    ac_ki, ac_ai = np.unravel_index(int(np.argmax(ac_means)), ac_means.shape)
    k_clean_best = float(k_clean_grid[ac_ki])
    k_clean_min_area = int(MIN_AREAS[ac_ai])

    train_scores = {
        "otsu_raw": float(np.nanmean(otsu_raw_train)),
        "otsu_clean": float(np.max(otsu_clean_means)),
        "global_raw": float(np.max(glob_raw_means)),
        "global_clean": float(gc_means[gc_ti, gc_ai]),
        "adaptive_raw": float(np.max(adapt_raw_means)),
        "adaptive_clean": float(ac_means[ac_ki, ac_ai]),
    }
    calibrated_candidates = ["global_raw", "global_clean", "adaptive_raw", "adaptive_clean"]
    best_calibrated_name = max(calibrated_candidates, key=lambda name: train_scores[name])

    print(f"  global_clean melhor t={t_clean_best:.2f} dB, min_area={t_clean_min_area} (treino={train_scores['global_clean']:.4f})")
    print(f"  adaptive_clean melhor k={k_clean_best:.2f}, min_area={k_clean_min_area} (treino={train_scores['adaptive_clean']:.4f})")
    print(f"  -> Melhor variante calibrada no treino: {best_calibrated_name} (treino={train_scores[best_calibrated_name]:.4f})")

    # ==========================================================
    # FASE 2: Avaliação congelada nas 30 cenas de validação
    # ==========================================================
    print("\n[Validação 30 cenas] Avaliando todas as 6 variantes sem reajuste...")
    variants = ["otsu_raw", "otsu_clean", "global_raw", "global_clean", "adaptive_raw", "adaptive_clean"]
    val_ious = {v: [] for v in variants}
    oil_pcts = []
    scene_names = []

    for ip, mp in val_pairs:
        scene_names.append(Path(ip).name)
        vv = ler_vv_db(ip)
        ref_bool = ler_ref(mp) == 1
        oil_pcts.append(float(ref_bool.mean() * 100.0))

        vv_blur = cv2.GaussianBlur(vv, (0, 0), sigmaX=GAUSS_SIGMA, borderType=cv2.BORDER_REFLECT_101)
        mean_raw, std_raw = local_mean_std(vv, ADAPT_WIN)
        mean_blur, std_blur = local_mean_std(vv_blur, ADAPT_WIN)

        pred_or, _ = otsu_predict(vv)
        pred_oc_raw, _ = otsu_predict(vv_blur)
        pred_oc = remove_small_objects(pred_oc_raw, best_otsu_min_area)

        pred_gr = vv < t_raw_best
        pred_gc = remove_small_objects(vv_blur < t_clean_best, t_clean_min_area)

        pred_ar = (mean_raw - vv) / std_raw > k_raw_best
        pred_ac = remove_small_objects(((mean_blur - vv_blur) / std_blur) > k_clean_best, k_clean_min_area)

        val_ious["otsu_raw"].append(iou_oleo(pred_or, ref_bool))
        val_ious["otsu_clean"].append(iou_oleo(pred_oc, ref_bool))
        val_ious["global_raw"].append(iou_oleo(pred_gr, ref_bool))
        val_ious["global_clean"].append(iou_oleo(pred_gc, ref_bool))
        val_ious["adaptive_raw"].append(iou_oleo(pred_ar, ref_bool))
        val_ious["adaptive_clean"].append(iou_oleo(pred_ac, ref_bool))

    oil_pcts_arr = np.array(oil_pcts)
    sparse_n8 = np.round(oil_pcts_arr, 1) <= 2.6  # n=8 (cenas <= 2,6% arredondado a 1 casa, padrão Tabela 3)
    sparse_n7 = oil_pcts_arr <= 2.6001            # n=7 (cenas <= 2,6001% estrito, padrão avaliar_extensao_a2b)

    resumo_val = {}
    print("\n--- Resultados Validação (30 cenas, 2048x2048) ---")
    for v in variants:
        arr = np.array(val_ious[v], dtype=float)
        resumo_val[v] = {
            "train_mean_iou": round(train_scores[v], 6),
            "val_mean_iou": round(float(np.mean(arr)), 6),
            "val_std_scenes": round(float(np.std(arr, ddof=1)), 6),
            "val_sparse_n8": round(float(np.mean(arr[sparse_n8])), 6),
            "val_dense_n22": round(float(np.mean(arr[~sparse_n8])), 6),
            "val_sparse_n7": round(float(np.mean(arr[sparse_n7])), 6),
            "val_dense_n23": round(float(np.mean(arr[~sparse_n7])), 6),
        }
        rv = resumo_val[v]
        print(
            f"  {v:15s} | full={rv['val_mean_iou']:.4f} | "
            f"esp(n=8)={rv['val_sparse_n8']:.4f} | den(n=22)={rv['val_dense_n22']:.4f} | "
            f"[esp(n=7)={rv['val_sparse_n7']:.4f} | den(n=23)={rv['val_dense_n23']:.4f}]"
        )

    # Salvar CSV por cena
    out_dir = Path("per_image")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "threshold_baseline_iou_por_cena.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cena_idx", "arquivo", "oleo_pct", "regime_esparso_n8", "regime_esparso_n7"] + variants)
        for i in range(len(val_pairs)):
            row = [i, scene_names[i], round(oil_pcts[i], 4), bool(sparse_n8[i]), bool(sparse_n7[i])]
            row += [round(float(val_ious[v][i]), 6) for v in variants]
            w.writerow(row)
    print(f"\nCSV salvo em: {csv_path}")

    # Comparação pareada com bootstrap (10.000 reamostragens, semente 42)
    grupos_neurais = ["A1b_bal", "A2b_bal", "A3Uv3_mim"]
    dados_neurais = {g: carregar_grupo_per_image(g) for g in grupos_neurais}
    baselines_comp = ["otsu_raw", "otsu_clean", "global_raw", best_calibrated_name]

    # Destaque específico da cena 00019.tif e 00800.tif
    cenas_destaque = {}
    print("\n--- IoU específico em cenas-chave (00019.tif esparsa vs. 00800.tif densa) ---")
    for nome_c in ["00019.tif", "00800.tif"]:
        if nome_c in scene_names:
            c_idx = scene_names.index(nome_c)
            info_c = {
                "cena_idx": c_idx,
                "oleo_pct": round(float(oil_pcts[c_idx]), 4),
            }
            for v in variants:
                info_c[v] = round(float(val_ious[v][c_idx]), 6)
            for g in grupos_neurais:
                dg = dados_neurais[g]
                info_c[f"{g}_mean3seeds"] = round(float(dg["scene_means_full"][c_idx]), 6)
                for r_name, r_vec in zip(dg["runs"], dg["mat_full"]):
                    if "s42" in r_name or r_name == "A1b_bal":
                        info_c[f"{g}_s42"] = round(float(r_vec[c_idx]), 6)
            cenas_destaque[nome_c] = info_c
            print(
                f"  {nome_c} ({info_c['oleo_pct']:.2f}% óleo): "
                f"otsu_raw={info_c['otsu_raw']:.4f} | otsu_clean={info_c['otsu_clean']:.4f} | "
                f"global_raw={info_c['global_raw']:.4f} | global_clean={info_c['global_clean']:.4f} | "
                f"A2b_bal(s42)={info_c.get('A2b_bal_s42', float('nan')):.4f} (3s={info_c['A2b_bal_mean3seeds']:.4f}) | "
                f"A3Uv3_mim(s42)={info_c.get('A3Uv3_mim_s42', float('nan')):.4f} (3s={info_c['A3Uv3_mim_mean3seeds']:.4f})"
            )

    comparacoes = []
    print("\n--- Comparações Pareadas (Bootstrap 10.000, semente 42) ---")
    for g in grupos_neurais:
        s_neural = dados_neurais[g]["scene_means_full"]
        for b in baselines_comp:
            s_base = np.array(val_ious[b], dtype=float)
            diff = s_neural - s_base
            media, desvio, lo, hi, p_boot, n = bootstrap_pareado(diff, n_boot=10000, semente=42)
            t_par, p_t_par = t_pareado(diff)
            vit_a = int((diff > 1e-9).sum())
            vit_b = int((diff < -1e-9).sum())
            comp = {
                "comparacao": f"{g} vs {b}",
                "grupo_a": g,
                "baseline_b": b,
                "diferenca_media": media,
                "ic95_lo": lo,
                "ic95_hi": hi,
                "p_bootstrap": p_boot,
                "t_pareado": t_par,
                "p_t_pareado": p_t_par,
                "vitorias_a": vit_a,
                "vitorias_b": vit_b,
                "n_cenas": n,
            }
            comparacoes.append(comp)
            print(
                f"  {comp['comparacao']:32s} | diff={media:+.4f} | IC95=[{lo:+.4f}; {hi:+.4f}] | "
                f"p_boot={p_boot:.4f} | t_par={t_par:+.3f} | vit={vit_a}/30"
            )

    # Gerar figura do Otsu na cena 00800.tif e checar também 00019.tif no log
    fig_info_800 = gerar_figura_otsu(val_pairs, cfg, cena_nome="00800.tif", destino="latex/Figuras/fig_otsu_baseline.png")

    payload = {
        "protocolo": {
            "split_hash": fp,
            "n_train": len(train_pairs),
            "n_val": len(val_pairs),
            "n_sparse_n8": int(sparse_n8.sum()),
            "n_dense_n22": int((~sparse_n8).sum()),
            "n_sparse_n7": int(sparse_n7.sum()),
            "n_dense_n23": int((~sparse_n7).sum()),
            "n_bootstrap": 10000,
            "bootstrap_seed": 42,
            "db_clip": [DB_MIN, DB_MAX],
        },
        "verificacao_escala_e_terra": escala_info,
        "parametros_calibrados_no_treino": {
            "otsu_raw": {"zero_parametros": True},
            "otsu_clean": {"sigma": GAUSS_SIGMA, "min_area": best_otsu_min_area},
            "global_raw": {"t_db": t_raw_best},
            "global_clean": {"sigma": GAUSS_SIGMA, "t_db": t_clean_best, "min_area": t_clean_min_area},
            "adaptive_raw": {"window": ADAPT_WIN, "k": k_raw_best},
            "adaptive_clean": {"sigma": GAUSS_SIGMA, "window": ADAPT_WIN, "k": k_clean_best, "min_area": k_clean_min_area},
            "best_calibrated_train": best_calibrated_name,
        },
        "resumo_validacao": resumo_val,
        "cenas_destaque": cenas_destaque,
        "comparacoes_pareadas": comparacoes,
        "figura_otsu": fig_info_800,
    }
    json_path = out_dir / "threshold_baseline_consolidado.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON consolidado salvo em: {json_path} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
