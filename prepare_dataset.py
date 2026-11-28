"""Prepara a estrutura local do dataset IPICYT Sentinel-1 SAR Oil Spill (Zenodo: https://zenodo.org/records/8346860).
Compatível com Windows, macOS e Linux.

Monta:
  - data/ipicyt/{images,masks} : 150 cenas rotuladas selecionadas em diagnostico/selected.txt
  - data/br_unlabeled          : 1.050 cenas não rotuladas restantes do Part I

Utiliza hardlinks, symlinks ou cópia automática (fallback no Windows sem privilégio de symlink ou entre discos)
e valida a impressão digital 814b38785946 da partição 120 treino / 30 validação em qualquer sistema operacional.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil

from data.dataset_sar import discover_pairs, split_by_image
from utils.common import load_config

PROJETO = Path(__file__).resolve().parent
LISTA = PROJETO / "diagnostico" / "selected.txt"


def resolve_raw_data_root(cli_root=None, cfg=None) -> Path:
    """Resolve o diretório onde os arquivos do Zenodo (8346860) foram extraídos."""
    candidates = []
    if cli_root:
        candidates.append(Path(cli_root))
    env_root = os.environ.get("OIL_SPILL_DATA_DIR")
    if env_root:
        candidates.append(Path(env_root))
    if cfg and "paths" in cfg and cfg["paths"].get("raw_data_root"):
        candidates.append(Path(cfg["paths"]["raw_data_root"]))
    candidates.extend([
        PROJETO / "data" / "raw",
        PROJETO / "data",
        PROJETO.parent / "oil_spill_data",
    ])
    for cand in candidates:
        if (cand / "01_Train_Val_Oil_Spill_images" / "Oil").is_dir():
            return cand
    return candidates[0]


def link_or_copy(src: Path, dst: Path):
    """Cria hardlink (custo zero no mesmo disco em Windows/macOS/Linux), symlink ou cópia."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def split_fingerprint_crossplatform(pairs):
    """Hash estável da partição de validação idêntico em Windows, macOS e Linux."""
    nomes = sorted(str(p[0]).replace("/", "\\") for p in pairs)
    return hashlib.md5("".join(nomes).encode("utf-8")).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(
        description="Prepara data/ipicyt e data/br_unlabeled a partir do dataset Zenodo 8346860 (Windows/macOS/Linux)."
    )
    ap.add_argument("--config", default="config/ssl_v3.yaml")
    ap.add_argument(
        "--data-root",
        default=None,
        help="Diretório contendo 01_Train_Val_Oil_Spill_images e 01_Train_Val_Oil_Spill_mask "
             "(padrão: OIL_SPILL_DATA_DIR, data/raw ou ../oil_spill_data)",
    )
    ap.add_argument("--sar-root", default=None, help="Destino das 150 cenas rotuladas (padrão: data/ipicyt)")
    ap.add_argument("--unlab-root", default=None, help="Destino das 1.050 cenas sem rótulo (padrão: data/br_unlabeled)")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {"paths": {}}
    raw_root = resolve_raw_data_root(args.data_root, cfg)
    img_origem = raw_root / "01_Train_Val_Oil_Spill_images" / "Oil"
    msk_origem = raw_root / "01_Train_Val_Oil_Spill_mask" / "Mask_oil"

    if not img_origem.is_dir() or not msk_origem.is_dir():
        raise SystemExit(
            f"Diretórios extraídos do Zenodo (https://zenodo.org/records/8346860) não encontrados em: {raw_root}\n"
            f"Esperado:\n"
            f"  - {img_origem}\n"
            f"  - {msk_origem}\n"
            f"Extraia 01_Train_Val_Oil_Spill_images.7z e 01_Train_Val_Oil_Spill_mask.7z em data/raw/ "
            f"ou informe --data-root /caminho/para/dados (ou defina a variável OIL_SPILL_DATA_DIR)."
        )

    if not LISTA.exists():
        raise SystemExit(f"Lista selected.txt não encontrada: {LISTA}")

    dest_ipicyt = Path(args.sar_root or cfg.get("paths", {}).get("sar_root", "data/ipicyt"))
    dest_unlab = Path(args.unlab_root or cfg.get("paths", {}).get("br_unlabeled_root", "data/br_unlabeled"))

    selecionados = {
        Path(l.strip()).stem
        for l in LISTA.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    print(f"selected.txt: {len(selecionados)} cenas rotuladas selecionadas")

    (dest_ipicyt / "images").mkdir(parents=True, exist_ok=True)
    (dest_ipicyt / "masks").mkdir(parents=True, exist_ok=True)
    if dest_unlab.is_symlink() and not dest_unlab.exists():
        dest_unlab.unlink()
    dest_unlab.mkdir(parents=True, exist_ok=True)

    n_lab, n_unlab = 0, 0
    for img_path in sorted(img_origem.glob("*.tif")):
        stem = img_path.stem
        if stem in selecionados:
            msk_path = msk_origem / f"{stem}.tif"
            if not msk_path.exists():
                raise RuntimeError(f"Máscara ausente para {stem}: {msk_path}")
            link_or_copy(img_path, dest_ipicyt / "images" / f"{stem}.tif")
            link_or_copy(msk_path, dest_ipicyt / "masks" / f"{stem}.tif")
            n_lab += 1
        else:
            link_or_copy(img_path, dest_unlab / f"{stem}.tif")
            n_unlab += 1

    pairs = discover_pairs(dest_ipicyt)
    train_pairs, val_pairs = split_by_image(pairs, val_fraction=0.2, seed=42)
    fp = split_fingerprint_crossplatform(val_pairs)

    print(f"Cenas rotuladas montadas em {dest_ipicyt}: {n_lab}")
    print(f"Cenas não rotuladas montadas em {dest_unlab}: {n_unlab}")
    print(f"Partição: treino={len(train_pairs)} | val={len(val_pairs)} | fingerprint={fp}")
    if fp != "814b38785946":
        raise RuntimeError(f"Fingerprint divergente! Esperado 814b38785946, obtido {fp}")
    print("OK: Fingerprint 814b38785946 validado com sucesso!")


if __name__ == "__main__":
    main()
