"""Avaliação oficial em cena completa (30 cenas de validação, hash 814b38785946),
análise estatística pareada (Bootstrap 10.000 reamostragens, IC 95%, teste t pareado e independente)
e exportação em CSV/JSON dos 4 novos braços sobre A2b comparados a A1b_bal e A3Uv3.

Segue exatamente o protocolo de avaliar_pareado.py (janela deslizante 128x128 sem sobreposição)
com inferência em lotes de patches para alta velocidade em CPU.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import rasterio
from scipy import stats
import torch

from avaliar_pareado import SAIDA, bootstrap_pareado, carregar, ler_cena, ler_ref, t_pareado
from data import discover_pairs, split_by_image
from prepare_dataset import split_fingerprint_crossplatform
from utils.common import get_device, load_config

DEFAULT_GLCM_DIR = Path("data/processed_glcm")


def ler_cena_extensao(img_path, cfg_run):
    """Lê cena 2048x2048 em HWC: de .npy se use_glcm=True, ou do TIFF original se use_glcm=False."""
    d = cfg_run.get("data", {})
    if d.get("use_glcm", False):
        cand_dir = Path(d.get("glcm_dir", DEFAULT_GLCM_DIR))
        glcm_dir = cand_dir if cand_dir.is_dir() else DEFAULT_GLCM_DIR
        stem = Path(img_path).stem
        arr = np.load(glcm_dir / f"{stem}.npy", mmap_mode="r")  # (3, H, W)
        return np.ascontiguousarray(np.transpose(np.array(arr, dtype=np.float32), (1, 2, 0)))
    return ler_cena(img_path, cfg_run)


@torch.no_grad()
def prob_cena_batched(model, img_hwc, cfg_run, dev, patch=128, batch_size=32):
    """Idêntico matematicamente a avaliar_pareado.prob_cena, mas avalia blocos 128x128 em batch."""
    h, w, c = img_hwc.shape
    nc = int(cfg_run["data"]["num_classes"])
    prob = np.zeros((nc, h, w), dtype=np.float32)

    coords = [
        (i, j)
        for i in range(0, h - patch + 1, patch)
        for j in range(0, w - patch + 1, patch)
    ]
    img_chw = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1)))

    for k in range(0, len(coords), batch_size):
        chunk = coords[k : k + batch_size]
        batch_np = np.stack([img_chw[:, i : i + patch, j : j + patch] for i, j in chunk], axis=0)
        x = torch.from_numpy(batch_np).float().to(dev)
        out = torch.softmax(model(x).float(), dim=1).cpu().numpy()
        for (i, j), p in zip(chunk, out):
            prob[:, i : i + patch, j : j + patch] = p
    return prob


def avaliar_run(run_dir, cfg_base, dev, val_pairs):
    """Calcula IoU, FP rate e métricas por cena completa e no recorte central para um run."""
    model, cfg_run, epoca, miou_treino = carregar(run_dir, cfg_base, dev)
    patch = int(cfg_run["data"]["patch_size"])
    ious_full = []
    ious_center = []
    fprs_full = []

    for img_path, mask_path in val_pairs:
        img = ler_cena_extensao(img_path, cfg_run)
        prob = prob_cena_batched(model, img, cfg_run, dev, patch=patch, batch_size=32)
        ref = ler_ref(mask_path)
        pred = prob.argmax(0)

        p, r = (pred == 1), (ref == 1)
        uniao = int(np.logical_or(p, r).sum())
        inter = int(np.logical_and(p, r).sum())
        iou = float("nan") if uniao == 0 else float(inter / uniao)
        ious_full.append(iou)

        fp = int(np.logical_and(p, ~r).sum())
        neg = int((~r).sum())
        fprs_full.append(float(fp / neg) if neg > 0 else float("nan"))

        # Recorte central 128x128 (apenas para comparação com protocolo antigo)
        h, w = ref.shape
        off_y, off_x = (h - patch) // 2, (w - patch) // 2
        x_c = torch.from_numpy(
            np.ascontiguousarray(np.transpose(img[off_y : off_y + patch, off_x : off_x + patch, :], (2, 0, 1)))
        ).float()[None].to(dev)
        with torch.no_grad():
            pred_c = model(x_c).argmax(1)[0].cpu().numpy() == 1
        ref_c = ref[off_y : off_y + patch, off_x : off_x + patch] == 1
        u_c = int(np.logical_or(pred_c, ref_c).sum())
        i_c = int(np.logical_and(pred_c, ref_c).sum())
        ious_center.append(float("nan") if u_c == 0 else float(i_c / u_c))

    del model
    return ious_full, ious_center, fprs_full, epoca, miou_treino


def avaliar_grupo(cfg, grupo, runs):
    dev = get_device()
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], seed=42)
    fp = split_fingerprint_crossplatform(val)
    assert fp == "814b38785946", f"Fingerprint invalido: {fp}"

    SAIDA.mkdir(exist_ok=True)
    print(f"\n=== Avaliando grupo {grupo} ({len(runs)} runs) | val={len(val)} | hash={fp} ===")
    medias_full, medias_cent = [], []

    for run in runs:
        nome = Path(run).name
        destino = SAIDA / f"{grupo}__{nome}.json"
        if destino.exists():
            dados_exist = json.loads(destino.read_text(encoding="utf-8"))
            media_f = float(np.nanmean(dados_exist["iou_por_imagem"]))
            miou_tr = dados_exist.get("miou_treino")
            media_c = float(miou_tr) if miou_tr is not None else float(np.nanmean(dados_exist.get("iou_centro_por_imagem", [np.nan])))
            medias_full.append(media_f)
            medias_cent.append(media_c)
            print(
                f"  {nome:24s} | epoca {str(dados_exist.get('epoca')):>2s} | patch_central={media_c:.4f} | "
                f"cena_inteira={media_f:.4f} | [CACHED]"
            )
            continue
        t0 = time.perf_counter()
        ious_f, ious_c, fprs_f, epoca, miou_tr = avaliar_run(run, cfg, dev, val)
        media_f = float(np.nanmean(ious_f))
        media_c = float(miou_tr) if miou_tr is not None else float(np.nanmean(ious_c))
        medias_full.append(media_f)
        medias_cent.append(media_c)

        payload = {
            "grupo": grupo,
            "run": nome,
            "epoca": epoca,
            "miou_treino": miou_tr,
            "iou_por_imagem": ious_f,
            "iou_centro_por_imagem": ious_c,
            "fpr_por_imagem": fprs_f,
        }
        destino.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  {nome:24s} | epoca {str(epoca):>2s} | patch_central={media_c:.4f} | "
            f"cena_inteira={media_f:.4f} | {time.perf_counter()-t0:.1f}s"
        )

    if len(medias_full) > 1:
        print(
            f"  -> RESUMO {grupo}: cena_inteira = {np.mean(medias_full):.4f} ± {np.std(medias_full, ddof=1):.4f} | "
            f"patch_central = {np.mean(medias_cent):.4f} ± {np.std(medias_cent, ddof=1):.4f}"
        )


def carregar_grupo_per_image(grupo):
    arqs = sorted(SAIDA.glob(f"{grupo}__*.json"))
    if not arqs:
        raise FileNotFoundError(f"Sem arquivos em per_image para o grupo {grupo}")
    dados = [json.loads(a.read_text(encoding="utf-8")) for a in arqs]
    mat_full = np.array([d["iou_por_imagem"] for d in dados], dtype=float)
    seed_means_full = np.nanmean(mat_full, axis=1)
    scene_means_full = np.nanmean(mat_full, axis=0)
    seed_means_center = np.array([float(d.get("miou_treino", np.nan)) for d in dados], dtype=float)
    return {
        "grupo": grupo,
        "runs": [d["run"] for d in dados],
        "epocas": [d.get("epoca") for d in dados],
        "mat_full": mat_full,
        "seed_means_full": seed_means_full,
        "scene_means_full": scene_means_full,
        "mean_full": float(np.mean(seed_means_full)),
        "std_full": float(np.std(seed_means_full, ddof=1)) if len(seed_means_full) > 1 else 0.0,
        "seed_means_center": seed_means_center,
        "mean_center": float(np.nanmean(seed_means_center)),
        "std_center": float(np.nanstd(seed_means_center, ddof=1)) if len(seed_means_center) > 1 else 0.0,
    }


def comparar_grupos(ga, gb):
    """Compara dois grupos com bootstrap pareado (10.000 reamostragens), t pareado e t independente por seed."""
    da = carregar_grupo_per_image(ga)
    db = carregar_grupo_per_image(gb)
    diff_scene = da["scene_means_full"] - db["scene_means_full"]
    media, desvio, lo, hi, p_boot, n = bootstrap_pareado(diff_scene, n_boot=10000, semente=42)
    t_par, p_t_par = t_pareado(diff_scene)

    # Teste t independente entre as 3 seeds (como na Seção 5/6 do PDF)
    sa, sb = da["seed_means_full"], db["seed_means_full"]
    se_ind = float(np.sqrt(np.var(sa, ddof=1) / len(sa) + np.var(sb, ddof=1) / len(sb)))
    t_ind = float((np.mean(sa) - np.mean(sb)) / se_ind) if se_ind > 0 else float("nan")
    p_ind = float(2 * stats.t.sf(abs(t_ind), df=len(sa) + len(sb) - 2)) if np.isfinite(t_ind) else float("nan")

    vitorias_a = int((diff_scene > 1e-9).sum())
    vitorias_b = int((diff_scene < -1e-9).sum())
    empates = int((np.abs(diff_scene) <= 1e-9).sum())

    return {
        "comparacao": f"{ga} vs {gb}",
        "grupo_a": ga,
        "grupo_b": gb,
        "diferenca_media": media,
        "desvio_entre_imagens": desvio,
        "ic95_lo": lo,
        "ic95_hi": hi,
        "p_bootstrap": p_boot,
        "t_pareado": t_par,
        "p_t_pareado": p_t_par,
        "se_indep_seeds": se_ind,
        "t_indep_seeds": t_ind,
        "p_indep_seeds": p_ind,
        "vitorias_a": vitorias_a,
        "vitorias_b": vitorias_b,
        "empates": empates,
        "n_cenas": n,
    }


def gerar_relatorio_consolidado(cfg):
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], seed=42)

    # Fração de óleo real de cada uma das 30 cenas de validação
    oil_fracs = []
    scene_names = []
    for ip, mp in val:
        scene_names.append(Path(ip).name)
        ref = ler_ref(mp)
        oil_fracs.append(float((ref == 1).mean() * 100.0))
    oil_fracs = np.array(oil_fracs)
    sparse_mask = oil_fracs <= 2.6001  # Cenas esparsas (<= 2,6% de óleo, conforme Seção 6/7 do PDF)
    dense_mask = ~sparse_mask

    grupos_ordem = ["A1b_bal", "A3Uv3", "A2b_bal", "A2b_bal_glcm", "A2b_bal_mim", "A3Uv3_mim"]
    dados_grupos = {}
    for g in grupos_ordem:
        try:
            dados_grupos[g] = carregar_grupo_per_image(g)
        except FileNotFoundError:
            pass

    # 1. Salvar CSV de IoU por cena e por seed
    out_dir = Path("per_image")
    csv_cenas = out_dir / "extensao_a2b_iou_por_cena_e_seed.csv"
    with open(csv_cenas, "w", newline="", encoding="utf-8") as f:
        cols = ["cena_idx", "arquivo", "oleo_pct", "regime_esparso_le_2.6pct"]
        for g, dg in dados_grupos.items():
            for r in dg["runs"]:
                cols.append(f"{g}__{r}")
            cols.append(f"{g}__MEDIA_3SEEDS")
        w = csv.writer(f)
        w.writerow(cols)
        for idx in range(len(val)):
            row = [idx, scene_names[idx], round(oil_fracs[idx], 4), bool(sparse_mask[idx])]
            for g, dg in dados_grupos.items():
                for s_idx in range(len(dg["runs"])):
                    row.append(round(float(dg["mat_full"][s_idx, idx]), 6))
                row.append(round(float(dg["scene_means_full"][idx]), 6))
            w.writerow(row)

    # 2. Tabela resumo por grupo (incluindo recorte esparso <= 2.6% e denso > 2.6%)
    resumo_grupos = {}
    for g, dg in dados_grupos.items():
        sm = dg["scene_means_full"]
        resumo_grupos[g] = {
            "runs": dg["runs"],
            "epocas_best": dg["epocas"],
            "seed_means_full": [round(float(x), 4) for x in dg["seed_means_full"]],
            "mean_full": round(dg["mean_full"], 4),
            "std_full": round(dg["std_full"], 4),
            "seed_means_center": [round(float(x), 4) for x in dg["seed_means_center"]],
            "mean_center": round(dg["mean_center"], 4),
            "std_center": round(dg["std_center"], 4),
            "mean_sparse_le_2.6pct": round(float(np.mean(sm[sparse_mask])), 4),
            "mean_dense_gt_2.6pct": round(float(np.mean(sm[dense_mask])), 4),
            "n_sparse": int(sparse_mask.sum()),
            "n_dense": int(dense_mask.sum()),
        }

    # 3. Comparações pareadas chave
    pares_comp = [
        ("A3Uv3", "A1b_bal"),
        ("A2b_bal", "A1b_bal"),
        ("A3Uv3", "A2b_bal"),
        ("A2b_bal_glcm", "A2b_bal"),
        ("A2b_bal_glcm", "A1b_bal"),
        ("A2b_bal_mim", "A2b_bal_glcm"),
        ("A2b_bal_mim", "A2b_bal"),
        ("A2b_bal_mim", "A1b_bal"),
        ("A3Uv3_mim", "A3Uv3"),
        ("A3Uv3_mim", "A2b_bal_mim"),
        ("A3Uv3_mim", "A2b_bal"),
        ("A3Uv3_mim", "A1b_bal"),
    ]
    comparacoes = []
    for ga, gb in pares_comp:
        if ga in dados_grupos and gb in dados_grupos:
            comparacoes.append(comparar_grupos(ga, gb))

    # Salvar CSV das comparações pareadas
    csv_comp = out_dir / "extensao_a2b_bootstrap_pareado.csv"
    if comparacoes:
        with open(csv_comp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comparacoes[0].keys()))
            w.writeheader()
            for c in comparacoes:
                w.writerow(c)

    # Salvar JSON consolidado completo
    json_consolidado = out_dir / "extensao_a2b_consolidado.json"
    json_consolidado.write_text(
        json.dumps(
            {
                "protocolo": {
                    "val_scenes": len(val),
                    "fingerprint": "814b38785946",
                    "seeds": [42, 2026, 7777],
                    "n_bootstrap": 10000,
                    "bootstrap_seed": 42,
                    "sparse_threshold_pct": 2.6,
                    "n_sparse_scenes": int(sparse_mask.sum()),
                    "n_dense_scenes": int(dense_mask.sum()),
                },
                "resumo_grupos": resumo_grupos,
                "comparacoes_pareadas": comparacoes,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n================ RESUMO DOS GRUPOS (30 CENAS, 3 SEEDS) ================")
    print(f"{'Grupo':15s} | {'Patch Central':18s} | {'Cena Inteira':18s} | {'Esparsas (<=2.6%)':17s} | {'Densas (>2.6%)':15s}")
    for g, rg in resumo_grupos.items():
        print(
            f"{g:15s} | {rg['mean_center']:.4f} ± {rg['std_center']:.4f}   | "
            f"{rg['mean_full']:.4f} ± {rg['std_full']:.4f}   | "
            f"{rg['mean_sparse_le_2.6pct']:17.4f} | {rg['mean_dense_gt_2.6pct']:15.4f}"
        )

    print("\n================ COMPARAÇÕES PAREADAS (BOOTSTRAP 10.000) ================")
    for c in comparacoes:
        print(
            f"{c['comparacao']:26s} | diff={c['diferenca_media']:+.4f} | "
            f"IC95% [{c['ic95_lo']:+.4f}; {c['ic95_hi']:+.4f}] | "
            f"p_boot={c['p_bootstrap']:.4f} | t_par={c['t_pareado']:+.3f} | "
            f"vitorias={c['vitorias_a']}/{c['n_cenas']} | p_indep_seeds={c['p_indep_seeds']:.4f}"
        )
    print(f"\nArquivos salvos em:\n  - {csv_cenas}\n  - {csv_comp}\n  - {json_consolidado}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ssl_v3.yaml")
    ap.add_argument("--grupo", default=None)
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--consolidar", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.grupo and args.runs:
        avaliar_grupo(cfg, args.grupo, args.runs)
    if args.consolidar:
        gerar_relatorio_consolidado(cfg)


if __name__ == "__main__":
    main()
