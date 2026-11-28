"""Conta vitorias por faixa de cobertura da cena e imprime as linhas LaTeX.

Le o campo iou_por_imagem dos JSONs em per_image/ e as mascaras de validacao.
Aceita dicionario, lista de dicionarios, lista de pares ou lista de numeros.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import rasterio

from data import discover_pairs, split_by_image
from utils.common import load_config

CORTE = 5.0
PASTAS = ("per_image", "avaliacoes", "resultados", "results")
CAMPOS_TABELA = ("iou_por_imagem", "per_image", "por_imagem", "per_images",
                 "iou", "results", "imagens")
CAMPOS_ID = ("image", "img", "name", "arquivo", "file", "cena", "id", "imagem")
CAMPOS_IOU = ("iou", "iou_oleo", "miou", "valor", "value", "score")


def ident(nome):
    """Codigo da cena: ultimo numero do nome. 00800.tif -> '800'."""
    nums = re.findall(r"\d+", Path(str(nome)).stem)
    return str(int(nums[-1])) if nums else Path(str(nome)).stem.lower()


def como_float(valor):
    if isinstance(valor, (int, float)):
        return float(valor)
    if isinstance(valor, dict):
        for k in CAMPOS_IOU:
            if isinstance(valor.get(k), (int, float)):
                return float(valor[k])
    return None


def normaliza(bruto, ordem, nome):
    """Converte o conteudo de iou_por_imagem em dict codigo -> iou."""
    if isinstance(bruto, dict):
        saida = {}
        for k, v in bruto.items():
            f = como_float(v)
            if f is not None:
                saida[ident(k)] = f
        if saida:
            return saida

    if isinstance(bruto, (list, tuple)):
        itens = list(bruto)

        saida = {}
        for item in itens:
            if isinstance(item, dict):
                chave = next((item[k] for k in CAMPOS_ID if k in item), None)
                f = como_float(item)
                if chave is not None and f is not None:
                    saida[ident(chave)] = f
        if saida:
            return saida

        pares = {}
        for item in itens:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                a, b = item
                if isinstance(a, str) and isinstance(b, (int, float)):
                    pares[ident(a)] = float(b)
                elif isinstance(b, str) and isinstance(a, (int, float)):
                    pares[ident(b)] = float(a)
        if pares:
            return pares

        if itens and all(isinstance(x, (int, float)) for x in itens):
            if len(itens) != len(ordem):
                raise SystemExit(
                    f"{nome}: {len(itens)} numeros sem nome e {len(ordem)} cenas "
                    f"na validacao. Nao da para casar por posicao."
                )
            return {c: float(v) for c, v in zip(ordem, itens)}

    raise SystemExit(
        f"{nome}: tipo {type(bruto).__name__} nao reconhecido. "
        f"Amostra: {str(bruto)[:200]}"
    )


def acha_json(tag):
    nome = Path(str(tag)).name.lower()
    vistos = []
    for pasta in PASTAS:
        base = Path(pasta)
        if base.is_dir():
            vistos.extend(sorted(base.rglob("*.json")))
    if not vistos:
        raise SystemExit("nenhum .json encontrado.")
    casam = [p for p in vistos if nome in p.stem.lower()]
    if not casam:
        raise SystemExit(
            f"nao achei JSON para {nome}. Disponiveis:\n  "
            + "\n  ".join(p.name for p in vistos[:20])
        )
    casam.sort(key=lambda p: (not p.stem.lower().endswith(nome), len(p.stem)))
    return casam[0]


def media_do_grupo(tags, ordem):
    acumulado = {}
    for tag in tags:
        caminho = acha_json(tag)
        with open(caminho, encoding="utf-8") as f:
            dados = json.load(f)
        bruto = next((dados[c] for c in CAMPOS_TABELA if c in dados), None)
        if bruto is None:
            raise SystemExit(f"{caminho.name}: campos de topo {list(dados)[:10]}")
        mapa = normaliza(bruto, ordem, caminho.name)
        print(f"  {Path(str(tag)).name:20s} {len(mapa):3d} valores | "
              f"{type(bruto).__name__:5s} | {caminho.name}")
        for k, v in mapa.items():
            acumulado.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acumulado.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--ssl", nargs="+", required=True)
    ap.add_argument("--sup", nargs="+", required=True)
    ap.add_argument("--corte", type=float, default=CORTE)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["data"].get("split_seed", cfg.get("seed", 42)))
    pares = discover_pairs(cfg["paths"]["sar_root"])
    _, val = split_by_image(pares, cfg["data"]["val_fraction"], seed)
    ordem = [ident(mp) for _, mp in val]
    print(f"particao | val {len(val)} imagens | split_seed {seed}")

    oleo, arquivo = {}, {}
    for _, mp in val:
        with rasterio.open(str(mp)) as s:
            m = s.read(1)
        c = ident(mp)
        oleo[c] = 100.0 * float((m > 0).mean())
        arquivo[c] = Path(str(mp)).stem

    print("grupo semissupervisionado:")
    ssl = media_do_grupo(args.ssl, ordem)
    print("grupo supervisionado:")
    sup = media_do_grupo(args.sup, ordem)

    comuns = sorted(set(ssl) & set(sup) & set(oleo), key=int)
    if len(comuns) < len(oleo):
        print(f"\nAVISO: casaram {len(comuns)} de {len(oleo)} cenas.")
        print(f"  so na mascara: {sorted(set(oleo) - set(ssl))[:10]}")
        print(f"  so no JSON:    {sorted(set(ssl) - set(oleo))[:10]}")

    itens = [(ssl[c], sup[c], oleo[c]) for c in comuns]
    alto = [t for t in itens if t[2] >= args.corte]
    baixo = [t for t in itens if t[2] < args.corte]
    vence = lambda g: sum(1 for a, b, _ in g if a > b)
    va, vb = vence(alto), vence(baixo)

    print(f"\ncobertura | {len(itens)} cenas | corte {args.corte:.0f}%")
    print(f"  >= {args.corte:.0f}%: {len(alto):2d} cenas | vence {va:2d} "
          f"({100.0 * va / max(1, len(alto)):.0f}%)")
    print(f"  <  {args.corte:.0f}%: {len(baixo):2d} cenas | vence {vb:2d} "
          f"({100.0 * vb / max(1, len(baixo)):.0f}%)")
    print(f"  diferenca media geral: {np.mean([a - b for a, b, _ in itens]):+.4f}")

    print("\ndetalhe da faixa alta:")
    for c in comuns:
        if oleo[c] >= args.corte:
            m = "A3Uv3" if ssl[c] > sup[c] else "A1b  "
            print(f"  {arquivo[c]:8s} {oleo[c]:5.1f}% | "
                  f"{ssl[c]:.4f} vs {sup[c]:.4f} | {ssl[c] - sup[c]:+.4f} {m}")

    print("\n--- linhas LaTeX ---")
    print(f"{args.corte:.0f}\\% ou mais de óleo & {len(alto)} & {va} \\\\")
    print(f"Menos de {args.corte:.0f}\\% de óleo & {len(baixo)} & {vb} \\\\")
    print("\\midrule")
    print(f"Total & {len(itens)} & {va + vb} \\\\")


if __name__ == "__main__":
    main()