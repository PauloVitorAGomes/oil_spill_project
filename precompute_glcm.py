"""Pré-computa offline de forma 100% vetorizada os canais:
  [VV, Homogeneity, Variance]
via GLCM local (janela 9x9, 32 níveis de cinza) a partir de Sigma0_VV,
salvando tensores .npy (shape: 3, H, W em float16) em:
  data/processed_glcm/ (ou diretório configurado em config.paths.glcm_root / --out).

Preserva intactos os dados e scripts originais.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

from data.augmentations import sar_to_unit
from prepare_dataset import resolve_raw_data_root
from utils.common import load_config


def compute_glcm_channels(vv_unit: np.ndarray, levels: int = 32, window: int = 9) -> np.ndarray:
    """Calcula [VV, Homogeneity, Variance] via GLCM local 9x9 com 32 níveis de cinza."""
    q = np.clip((vv_unit * levels).astype(np.int32), 0, levels - 1).astype(np.float32)

    qp = np.pad(q, 1, mode="reflect")
    c = qp[1:-1, 1:-1]
    d_0 = np.abs(c - qp[1:-1, 2:])
    d_90 = np.abs(c - qp[2:, 1:-1])
    d_45 = np.abs(c - qp[:-2, 2:])
    d_135 = np.abs(c - qp[2:, 2:])

    idm_pair = 0.25 * (
        1.0 / (1.0 + d_0)
        + 1.0 / (1.0 + d_90)
        + 1.0 / (1.0 + d_45)
        + 1.0 / (1.0 + d_135)
    )
    homog = uniform_filter(idm_pair.astype(np.float32), size=window, mode="reflect")
    homog = np.clip(homog, 0.0, 1.0)

    mean_q = uniform_filter(q, size=window, mode="reflect")
    mean_q2 = uniform_filter(q * q, size=window, mode="reflect")
    var_q = np.clip(mean_q2 - mean_q * mean_q, 0.0, None)
    var_norm = np.clip(var_q / 16.0, 0.0, 1.0)

    stacked = np.stack([vv_unit, homog, var_norm], axis=0).astype(np.float16)
    return stacked


def _process_one(args):
    tif_path, out_path, db_min, db_max, band_idx, overwrite = args
    if out_path.exists() and not overwrite:
        return False
    with rasterio.open(str(tif_path)) as src:
        b = min(band_idx, src.count)
        raw = src.read(b).astype(np.float32)
    vv_unit = sar_to_unit(raw, db_min=db_min, db_max=db_max, input_scale="db")
    tensor = compute_glcm_channels(vv_unit, levels=32, window=9)
    np.save(out_path, tensor)
    return True


def discover_source_tifs(src_arg, cfg):
    """Encontra os 1.200 GeoTIFFs a partir de --src, data/ipicyt+data/br_unlabeled ou raw_data_root."""
    if src_arg:
        p = Path(src_arg)
        if p.is_dir():
            return sorted(p.glob("*.tif"))

    # Tenta a partir das pastas já preparadas (data/ipicyt/images + data/br_unlabeled)
    sar_imgs = Path(cfg.get("paths", {}).get("sar_root", "data/ipicyt")) / "images"
    unlab_imgs = Path(cfg.get("paths", {}).get("br_unlabeled_root", "data/br_unlabeled"))
    combined = {}
    if sar_imgs.is_dir():
        for f in sar_imgs.glob("*.tif"):
            combined[f.stem] = f
    if unlab_imgs.is_dir():
        for f in unlab_imgs.glob("*.tif"):
            combined[f.stem] = f
    if len(combined) >= 1200:
        return [combined[k] for k in sorted(combined)]

    # Fallback para pasta extraída do Zenodo
    raw_root = resolve_raw_data_root(None, cfg)
    oil_dir = raw_root / "01_Train_Val_Oil_Spill_images" / "Oil"
    if oil_dir.is_dir():
        return sorted(oil_dir.glob("*.tif"))

    if combined:
        return [combined[k] for k in sorted(combined)]
    raise FileNotFoundError(
        "Nenhum GeoTIFF encontrado. Execute `python prepare_linux_links.py` ou informe `--src /caminho/para/Oil`."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ssl_v3.yaml")
    ap.add_argument("--src", default=None, help="Pasta com os GeoTIFFs originais (opcional)")
    ap.add_argument("--out", default=None, help="Pasta de saída dos .npy (padrão: config.paths.glcm_root ou data/processed_glcm)")
    ap.add_argument("--db-min", type=float, default=-45.0)
    ap.add_argument("--db-max", type=float, default=10.0)
    ap.add_argument("--vv-band", type=int, default=2,
                    help="Índice da banda Sigma0_VV no GeoTIFF do IPICYT (Banda 2 = VV, Banda 1 = VH)")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"paths": {}}
    out_dir = Path(
        args.out
        or os.environ.get("OIL_SPILL_GLCM_DIR")
        or cfg.get("paths", {}).get("glcm_root", "data/processed_glcm")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    tifs = discover_source_tifs(args.src, cfg)
    if args.limite:
        tifs = tifs[: args.limite]

    print("Pré-computando GLCM [VV, Homogeneity, Variance] (9x9, 32 níveis)")
    print(f"Cenas encontradas: {len(tifs)} -> Destino: {out_dir}")
    t0 = time.perf_counter()

    tasks = [
        (p, out_dir / f"{p.stem}.npy", args.db_min, args.db_max, args.vv_band, args.overwrite)
        for p in tifs
    ]

    criados = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, fez in enumerate(ex.map(_process_one, tasks, chunksize=8), 1):
            if fez:
                criados += 1
            if i % 100 == 0 or i == len(tasks):
                dt = time.perf_counter() - t0
                print(f"  [{i:4d}/{len(tasks)}] processados ({criados} novos) em {dt:.1f}s")

    amostras = sorted(out_dir.glob("*.npy"))[:3]
    print(f"\nTotal de arquivos .npy em {out_dir}: {len(list(out_dir.glob('*.npy')))}")
    for a in amostras:
        arr = np.load(a, mmap_mode="r")
        print(
            f"  Check {a.name}: shape={arr.shape}, dtype={arr.dtype} | "
            f"VV mean={float(arr[0].mean()):.4f}, "
            f"Homog mean={float(arr[1].mean()):.4f}, "
            f"Var mean={float(arr[2].mean()):.4f}"
        )


if __name__ == "__main__":
    main()
