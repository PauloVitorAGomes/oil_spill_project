"""Avalia um run no conjunto de teste (Part III) com janela deslizante.

Reporta IoU por agregacao de pixel e por media de imagem, com bootstrap,
mais precisao, recall e F1 da classe oleo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch

from data.augmentations import sar_to_unit
from models import build_model
from utils.common import get_device

PADROES_MASCARA = ("mask", "mascara", "ground", "gt", "label", "target")
N_BOOT = 10000


def descobrir_pares(raiz):
    raiz = Path(raiz)
    imgs, msks = {}, {}
    for p in raiz.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".tif", ".tiff"}:
            continue
        if any(pat in str(p).lower() for pat in PADROES_MASCARA):
            msks[p.stem] = p
        else:
            imgs[p.stem] = p
    comuns = sorted(set(imgs) & set(msks))
    return ([(imgs[k], msks[k]) for k in comuns], len(imgs), len(msks),
            sorted(set(imgs) - set(msks)), sorted(set(msks) - set(imgs)))


def binarizar(m):
    m = m.astype(np.uint8)
    if m.max() > 1:
        m = (m > (int(m.max()) // 2)).astype(np.uint8)
    return m


@torch.no_grad()
def predizer(model, img, device, patch, lote):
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
        pr = torch.softmax(model(torch.from_numpy(batch).to(device)).float(), 1)
        pr = pr.cpu().numpy()
        for (y, x), p in zip(bloco, pr):
            soma[:, y:y + patch, x:x + patch] += p
    return soma.argmax(0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--teste", required=True, help="raiz do conjunto de teste extraido")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()

    device = get_device()
    ck = torch.load(Path(args.run) / "best.pt", map_location=device)
    cfg = ck["cfg"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    d = cfg["data"]
    bands = list(d.get("bands", [1]))
    escala = d.get("input_scale", "db")
    patch = d["patch_size"]

    pares, n_img, n_msk, orf_i, orf_m = descobrir_pares(args.teste)
    print(f"run: {Path(args.run).name}")
    print(f"tif de imagem: {n_img} | tif de mascara: {n_msk} | pares: {len(pares)}")
    if orf_i:
        print(f"  imagens sem mascara: {len(orf_i)} (ex: {orf_i[:3]})")
    if orf_m:
        print(f"  mascaras sem imagem: {len(orf_m)} (ex: {orf_m[:3]})")
    if not pares:
        raise SystemExit("nenhum par encontrado, confira --teste e a estrutura extraida")
    if args.limite:
        pares = pares[:args.limite]

    inter_tot = uniao_tot = tp_tot = fp_tot = fn_tot = 0
    ious, fracs = [], []

    print(f"avaliando {len(pares)} imagens | patch {patch} | lote {args.lote}")
    for i, (ip, mp) in enumerate(pares):
        with rasterio.open(ip) as s:
            raw = s.read(bands).astype("float32")
        with rasterio.open(mp) as s:
            ref = binarizar(s.read())

        img = np.stack([sar_to_unit(b, d["db_min"], d["db_max"], escala)
                        for b in raw], 0).astype(np.float32)
        pred = predizer(model, img, device, patch, args.lote)

        tp = int(np.logical_and(ref == 1, pred == 1).sum())
        fp = int(np.logical_and(ref == 0, pred == 1).sum())
        fn = int(np.logical_and(ref == 1, pred == 0).sum())
        inter = int(np.logical_and(ref == 1, pred == 1).sum())
        uniao = int(np.logical_or(ref == 1, pred == 1).sum())

        tp_tot += tp; fp_tot += fp; fn_tot += fn
        inter_tot += inter; uniao_tot += uniao
        ious.append(inter / uniao if uniao else float("nan"))
        fracs.append(float((ref == 1).mean()))

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  {i+1}/{len(pares)} | IoU acumulado "
                  f"{inter_tot / max(uniao_tot, 1):.4f}")

    ious = np.array(ious, dtype=float)
    ok = ious[~np.isnan(ious)]
    rng = np.random.default_rng(20261126)
    boot = ok[rng.integers(0, ok.size, (N_BOOT, ok.size))].mean(axis=1)

    res = {
        "run": Path(args.run).name,
        "n_imagens": int(len(pares)),
        "iou_agregado_pixel": float(inter_tot / max(uniao_tot, 1)),
        "iou_media_imagem": float(ok.mean()),
        "iou_media_ic95": [float(np.percentile(boot, 2.5)),
                           float(np.percentile(boot, 97.5))],
        "iou_mediana_imagem": float(np.median(ok)),
        "precisao": float(tp_tot / max(tp_tot + fp_tot, 1)),
        "recall": float(tp_tot / max(tp_tot + fn_tot, 1)),
        "f1": float(2 * tp_tot / max(2 * tp_tot + fp_tot + fn_tot, 1)),
        "tp": tp_tot, "fp": fp_tot, "fn": fn_tot,
        "fracao_oleo_min": float(np.min(fracs)),
        "fracao_oleo_max": float(np.max(fracs)),
        "fracao_oleo_media": float(np.mean(fracs)),
    }

    print("\n" + "=" * 62)
    print(f"IoU oleo, agregado por pixel : {res['iou_agregado_pixel']:.4f}")
    print(f"IoU oleo, media por imagem   : {res['iou_media_imagem']:.4f} "
          f"IC95 [{res['iou_media_ic95'][0]:.4f}, {res['iou_media_ic95'][1]:.4f}]")
    print(f"precisao {res['precisao']:.4f} | recall {res['recall']:.4f} | "
          f"F1 {res['f1']:.4f}")
    print(f"TP {res['tp']} | FP {res['fp']} | FN {res['fn']}")
    print(f"fracao de oleo por imagem: min {res['fracao_oleo_min']*100:.2f}% "
          f"| max {res['fracao_oleo_max']*100:.2f}% "
          f"| media {res['fracao_oleo_media']*100:.2f}%")
    print("=" * 62)

    saida = Path(args.saida or (Path(args.run) / "teste_metricas.json"))
    saida.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"salvo em {saida}")


if __name__ == "__main__":
    main()