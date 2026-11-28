"""Bootstrap sobre as 30 imagens: IC das variantes e das diferencas pareadas.

O estimador aqui e a media do IoU por imagem. Ela difere do agregado por pixel
reportado no relatorio (soma de interseccoes / soma de unioes), que pondera as
imagens pela area de oleo. NaN indica IoU indefinido no recorte central, quando
referencia e predicao sao ambas vazias.
"""
import json
from pathlib import Path

import numpy as np

N_BOOT = 10000
RNG = np.random.default_rng(20261126)
NAN = float("nan")

DADOS = {
    ("A1", "centro"): [0.4891, 0.0000, 0.0000, 0.0000, 0.0000, 0.6363, 0.7660, 0.0000,
                       0.6952, 0.0000, 0.5591, 0.0000, 0.1425, 0.0000, 0.0790, 0.0000,
                       0.7604, 0.0000, 0.1766, 0.0000, 0.1356, 0.0000, 0.0000, 0.7363,
                       0.0000, 0.7320, 0.8683, 0.3856, 0.0000, 0.0000],
    ("A1", "inteira"): [0.5262, 0.3430, 0.5103, 0.5144, 0.0847, 0.5048, 0.2440, 0.5688,
                        0.5394, 0.1927, 0.4151, 0.6594, 0.5571, 0.3995, 0.1015, 0.4810,
                        0.3266, 0.3365, 0.1304, 0.4111, 0.3539, 0.5086, 0.6468, 0.5608,
                        0.5557, 0.3204, 0.6968, 0.3258, 0.2130, 0.4701],
    ("A1b", "centro"): [0.3452, 0.0000, NAN, 0.0000, 0.0000, 0.7341, 0.7602, NAN,
                        0.3961, NAN, 0.6573, 0.0000, 0.1111, NAN, 0.0186, 0.0000,
                        0.7934, 0.0000, 0.0182, 0.0000, 0.1049, 0.0000, 0.0000, 0.8467,
                        0.0000, 0.6942, 0.8499, 0.4884, NAN, 0.0000],
    ("A1b", "inteira"): [0.5036, 0.7126, 0.2381, 0.7617, 0.1272, 0.6348, 0.5351, 0.5039,
                         0.3181, 0.0700, 0.6226, 0.7253, 0.6539, 0.5539, 0.0397, 0.6410,
                         0.5989, 0.3521, 0.0336, 0.3535, 0.3056, 0.4323, 0.8188, 0.7723,
                         0.8039, 0.3510, 0.6726, 0.5133, 0.3079, 0.5515],
    ("A2", "centro"): [0.5134, 0.0000, 0.0000, 0.0000, 0.0000, 0.6137, 0.7843, 0.0000,
                       0.7115, 0.0000, 0.5162, 0.0000, 0.1054, 0.0000, 0.0849, 0.0000,
                       0.8268, 0.0000, 0.1948, 0.0000, 0.1274, 0.0000, 0.0000, 0.7697,
                       0.0000, 0.7316, 0.8727, 0.3953, 0.0000, 0.0000],
    ("A2", "inteira"): [0.3849, 0.3148, 0.4795, 0.4001, 0.1447, 0.3902, 0.2354, 0.5350,
                        0.4783, 0.1472, 0.3555, 0.5027, 0.3301, 0.3058, 0.1129, 0.2849,
                        0.2938, 0.3326, 0.1651, 0.3352, 0.2539, 0.3533, 0.5846, 0.5072,
                        0.3843, 0.3309, 0.4697, 0.2893, 0.1478, 0.4679],
    ("A2b", "centro"): [0.4886, 0.0000, 0.0000, 0.0000, 0.0000, 0.6668, 0.7669, 0.0000,
                        0.7170, 0.0000, 0.5588, 0.0000, 0.1299, 0.0000, 0.1248, 0.0000,
                        0.8199, 0.0000, 0.2628, 0.0000, 0.1188, 0.0000, 0.0000, 0.7854,
                        0.0000, 0.6997, 0.8756, 0.4509, 0.0000, 0.0000],
    ("A2b", "inteira"): [0.4233, 0.3649, 0.5100, 0.4846, 0.1666, 0.4341, 0.2774, 0.5570,
                         0.5131, 0.1587, 0.4494, 0.5444, 0.3745, 0.3674, 0.1625, 0.3533,
                         0.3431, 0.3599, 0.1683, 0.3307, 0.3212, 0.3985, 0.6728, 0.6035,
                         0.4791, 0.3452, 0.4835, 0.3505, 0.1868, 0.4992],
}

AGREGADO = {
    ("A1", "centro"): 0.4852, ("A1", "inteira"): 0.3979,
    ("A1b", "centro"): 0.4612, ("A1b", "inteira"): 0.4730,
    ("A2", "centro"): 0.5066, ("A2", "inteira"): 0.3519,
    ("A2b", "centro"): 0.5329, ("A2b", "inteira"): 0.3976,
}


def resumo(v):
    v = np.asarray(v, dtype=float)
    ok = v[~np.isnan(v)]
    if ok.size == 0:
        return dict(media=NAN, mediana=NAN, lo=NAN, hi=NAN, n=0, indefinidos=int(v.size))
    boot = ok[RNG.integers(0, ok.size, (N_BOOT, ok.size))].mean(axis=1)
    return dict(media=float(ok.mean()), mediana=float(np.median(ok)),
                lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                n=int(ok.size), indefinidos=int(v.size - ok.size))


def pareado(a, b, rotulo):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    n = d.size
    if n == 0:
        return None
    boot = d[RNG.integers(0, n, (N_BOOT, n))].mean(axis=1)
    r = dict(rotulo=rotulo, n=int(n), diferenca_media=float(d.mean()),
             mediana=float(np.median(d)),
             lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
             vitorias=int((d > 0).sum()), derrotas=int((d < 0).sum()),
             empates=int((d == 0).sum()),
             frac_positiva=float((boot > 0).mean()))
    print(f"\n{rotulo}  (n = {n})")
    print(f"  diferenca media {r['diferenca_media']:+.4f}  "
          f"IC95% [{r['lo']:+.4f}, {r['hi']:+.4f}]  mediana {r['mediana']:+.4f}")
    print(f"  vitorias {r['vitorias']} | derrotas {r['derrotas']} | empates {r['empates']}  "
          f"| reamostragens com diferenca positiva {r['frac_positiva']*100:.1f}%")
    return r


def main():
    print("=" * 78)
    print("IoU por imagem: media, mediana e IC95 por bootstrap")
    print("=" * 78)
    print(f"{'variante':6} {'protocolo':9} {'agregado':>9} {'media':>8} {'IC95':>19} {'n':>4}")

    saida = {"resumos": {}, "pareados": [], "agregados": {}}

    for (variante, protocolo), valores in DADOS.items():
        r = resumo(valores)
        agr = AGREGADO[(variante, protocolo)]
        faixa = f"[{r['lo']:.4f}, {r['hi']:.4f}]"
        print(f"{variante:6} {protocolo:9} {agr:9.4f} {r['media']:8.4f} {faixa:>19} {r['n']:>4}")
        saida["resumos"][f"{variante}_{protocolo}"] = r
        saida["agregados"][f"{variante}_{protocolo}"] = agr

    print("\n" + "=" * 78)
    print("Diferencas pareadas (A menos B)")
    print("=" * 78)

    for protocolo in ("centro", "inteira"):
        r = pareado(DADOS[("A1b", protocolo)], DADOS[("A2b", protocolo)],
                    f"A1b - A2b | {protocolo}")
        if r:
            saida["pareados"].append(r)

    for variante in ("A1", "A1b", "A2", "A2b"):
        r = pareado(DADOS[(variante, "inteira")], DADOS[(variante, "centro")],
                    f"{variante} | inteira - centro")
        if r:
            saida["pareados"].append(r)

    Path("bootstrap_resultado.json").write_text(
        json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nsalvo em bootstrap_resultado.json")


if __name__ == "__main__":
    main()