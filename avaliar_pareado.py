"""Avaliacao por imagem e teste pareado, sem estado reaproveitado.

Motivacao: a coluna de recorte central do avaliar_inteira.py reaproveita estado
entre execucoes da mesma sessao de terminal. Este script constroi todo o estado
dentro da funcao que processa cada run, de modo que nenhuma execucao herda
referencia, caminho ou acumulador da anterior. O defeito e impossivel por
construcao, nao por correcao pontual.

Etapas:
  1. le a particao de validacao com a semente fixa do config;
  2. para cada run, calcula o IoU da classe oleo por imagem na cena completa;
  3. grava o resultado por imagem em per_image/<run>.json;
  4. faz o teste pareado entre dois grupos, com bootstrap sobre as 30 imagens.

"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch

from data import discover_pairs, split_by_image
from data.augmentations import sar_to_unit
from models import build_model
from utils.common import get_device, load_config

SAIDA = Path("per_image")

# Fracoes de referencia do recorte central medidas diretamente nas mascaras.
# Servem de teste de regressao: se a leitura da referencia quebrar, isto falha.
CENTRAIS_ESPERADAS = {
    0: 18.7, 5: 8.9, 6: 41.2, 8: 43.2, 10: 11.7, 12: 0.8, 14: 72.4,
    16: 47.8, 18: 62.5, 20: 2.2, 23: 24.3, 25: 86.7, 26: 45.4, 27: 7.4,
}


def ler_cena(path, cfg):
    """Le a cena completa em HWC, no mesmo intervalo do dataset."""
    d = cfg["data"]
    with rasterio.open(path) as src:
        raw = src.read(list(d.get("bands", [1]))).astype(np.float32)
    return np.stack([sar_to_unit(b, d["db_min"], d["db_max"]) for b in raw], axis=-1)


def ler_ref(path):
    """Le a mascara de referencia da cena completa."""
    with rasterio.open(path) as src:
        ref = src.read(1)
    return ref


def prob_bloco(model, bloco, dev):
    x = torch.from_numpy(np.ascontiguousarray(np.transpose(bloco, (2, 0, 1))))
    x = x.float()[None].to(dev)
    with torch.no_grad():
        return torch.softmax(model(x).float(), 1)[0].cpu().numpy()


def prob_cena(model, img, cfg, dev, patch):
    """Janela deslizante sem sobreposicao. Todas as variaveis sao locais."""
    h, w, _ = img.shape
    nc = int(cfg["data"]["num_classes"])
    prob = np.zeros((nc, h, w), dtype=np.float32)
    for i in range(0, h - patch + 1, patch):
        for j in range(0, w - patch + 1, patch):
            prob[:, i:i + patch, j:j + patch] = prob_bloco(
                model, img[i:i + patch, j:j + patch, :], dev)
    return prob


def carregar(run_dir, cfg_padrao, dev):
    """Carrega o checkpoint e reconstroi o modelo com o config gravado nele.

    Usar o config do checkpoint evita depender de --encoder e --decoder na linha
    de comando: cada run sabe qual arquitetura tem.
    """
    ck = torch.load(Path(run_dir) / "best.pt", map_location=dev, weights_only=False)
    cfg_run = ck.get("cfg", cfg_padrao)
    model = build_model(cfg_run).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg_run, ck.get("epoch"), ck.get("miou")


def iou_por_imagem(run_dir, cfg_base, dev, val_pairs):
    """Devolve (lista de IoU por imagem, epoca, miou de treinamento)."""
    model, cfg_run, epoca, miou_treino = carregar(run_dir, cfg_base, dev)
    patch = int(cfg_run["data"]["patch_size"])
    valores = []
    for img_path, mask_path in val_pairs:
        img = ler_cena(img_path, cfg_run)
        prob = prob_cena(model, img, cfg_run, dev, patch)
        ref = ler_ref(mask_path)
        pred = prob.argmax(0)
        p, r = pred == 1, ref == 1
        uniao = int(np.logical_or(p, r).sum())
        valores.append(float("nan") if uniao == 0
                       else float(np.logical_and(p, r).sum() / uniao))
    del model
    return valores, epoca, miou_treino


def bootstrap_pareado(d, n_boot=10000, semente=42):
    """Intervalo de confianca por percentis e p-valor bicaudal do bootstrap."""
    rng = np.random.default_rng(semente)
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    medias = np.empty(n_boot)
    for b in range(n_boot):
        medias[b] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(medias, [2.5, 97.5])
    p = 2.0 * min((medias <= 0).mean(), (medias >= 0).mean())
    return float(d.mean()), float(d.std(ddof=1)), float(lo), float(hi), float(p), n


def t_pareado(d):
    """t de Student para amostras pareadas. Usa scipy se existir."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return None, None
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), n - 1))
    except Exception:
        p = None
    return t, p


def cmd_verificar_referencia(cfg):
    """Recomputa as fracoes centrais e compara com o valor medido no relatorio."""
    patch = int(cfg["data"]["patch_size"])
    split_seed = int(cfg["data"].get("split_seed", cfg["seed"]))
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], split_seed)
    print(f"val {len(val)} | patch {patch} | split_seed {split_seed}")
    erros, nao_nulas = 0, 0
    for i, (_, mask_path) in enumerate(val):
        ref = ler_ref(mask_path)
        lado = ref.shape[0]
        off = (lado - patch) // 2
        frac = float((ref[off:off + patch, off:off + patch] == 1).mean() * 100)
        esperado = CENTRAIS_ESPERADAS.get(i, 0.0)
        if frac > 0:
            nao_nulas += 1
        if abs(frac - esperado) > 0.1:
            erros += 1
            print(f"  FALHA img {i:02d}: medido {frac:.1f}% | esperado {esperado:.1f}%")
    print(f"cenas com oleo no centro: {nao_nulas} de {len(val)}")
    print("RESULTADO:", "OK" if erros == 0 else f"{erros} divergencias")
    return erros == 0


def cmd_grupo(cfg, grupo, runs):
    dev = get_device()
    split_seed = int(cfg["data"].get("split_seed", cfg["seed"]))
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], split_seed)
    print(f"grupo {grupo} | {len(runs)} runs | val {len(val)} | split_seed {split_seed}")
    SAIDA.mkdir(exist_ok=True)
    agregados = []
    for run in runs:
        nome = Path(run).name
        valores, epoca, miou = iou_por_imagem(run, cfg, dev, val)
        fin = [v for v in valores if np.isfinite(v)]
        media = float(np.mean(fin)) if fin else float("nan")
        agregados.append(media)
        destino = SAIDA / f"{grupo}__{nome}.json"
        destino.write_text(json.dumps({
            "grupo": grupo, "run": nome, "epoca": epoca,
            "miou_treino": miou, "iou_por_imagem": valores,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {nome:28s} epoca {str(epoca):>3s} | media {media:.4f} | {len(fin)} imagens")
    if len(agregados) > 1:
        print(f"  media do grupo {np.mean(agregados):.4f} | "
              f"desvio {np.std(agregados, ddof=1):.4f}")


def cmd_comparar(grupo_a, grupo_b):
    """Teste pareado por imagem: media das sementes de cada grupo, por imagem."""
    def carregar_grupo(g):
        arqs = sorted(SAIDA.glob(f"{g}__*.json"))
        if not arqs:
            raise SystemExit(f"nenhum resultado para o grupo {g}. Rode --grupo {g} antes.")
        dados = [json.loads(a.read_text(encoding="utf-8")) for a in arqs]
        matriz = np.array([d["iou_por_imagem"] for d in dados], dtype=float)
        return dados, np.nanmean(matriz, axis=0)

    dados_a, va = carregar_grupo(grupo_a)
    dados_b, vb = carregar_grupo(grupo_b)
    print(f"{grupo_a}: {len(dados_a)} runs | {grupo_b}: {len(dados_b)} runs "
          f"| n por imagem {len(va)}")

    d = va - vb
    media, desvio, lo, hi, p_boot, n = bootstrap_pareado(d)
    t, p_t = t_pareado(d)

    vitorias_a = int((d > 1e-9).sum())
    vitorias_b = int((d < -1e-9).sum())
    empates = int((np.abs(d) <= 1e-9).sum())

    print()
    print(f"diferenca media ({grupo_a} menos {grupo_b}): {media:+.4f}")
    print(f"desvio entre imagens: {desvio:.4f} | n de imagens: {n}")
    print(f"IC 95% bootstrap: [{lo:+.4f}; {hi:+.4f}]")
    print(f"p-valor bootstrap: {p_boot:.4f}")
    if t is not None:
        print(f"t pareado: {t:.3f}" + (f" | p: {p_t:.4f}" if p_t is not None else ""))
    print(f"{grupo_a} vence {vitorias_a} | {grupo_b} vence {vitorias_b} | empates {empates}")
    print()
    print("As cinco imagens com maior vantagem de", grupo_a)
    for idx in np.argsort(-d)[:5]:
        print(f"  img {idx:02d}: {d[idx]:+.4f} ({va[idx]:.4f} vs {vb[idx]:.4f})")
    print("As cinco imagens com maior vantagem de", grupo_b)
    for idx in np.argsort(d)[:5]:
        print(f"  img {idx:02d}: {d[idx]:+.4f} ({va[idx]:.4f} vs {vb[idx]:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--grupo", default=None)
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--comparar", nargs=2, default=None)
    ap.add_argument("--verificar-referencia", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.verificar_referencia:
        ok = cmd_verificar_referencia(cfg)
        raise SystemExit(0 if ok else 1)
    if args.grupo and args.runs:
        cmd_grupo(cfg, args.grupo, args.runs)
        return
    if args.comparar:
        cmd_comparar(*args.comparar)
        return
    ap.print_help()


if __name__ == "__main__":
    main()