"""Monta data/ipicyt/{images,masks} a partir das imagens extraidas e das mascaras."""
import shutil
import sys
from pathlib import Path

PROJETO = Path(__file__).resolve().parent
IMG_ORIGEM = Path("data/raw/01_Train_Val_Oil_Spill_images/Oil")
MSK_ORIGEM = PROJETO / "data" / "masks"
DESTINO = PROJETO / "data" / "ipicyt"
LISTA = PROJETO / "selected.txt"


def _stems(pasta, recursivo=True):
    padrao = pasta.rglob("*") if recursivo else pasta.iterdir()
    return {p.stem: p for p in padrao if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}}


def main():
    if not IMG_ORIGEM.is_dir():
        raise SystemExit(f"Pasta de imagens nao encontrada: {IMG_ORIGEM}")
    if not MSK_ORIGEM.is_dir():
        raise SystemExit(f"Pasta de mascaras nao encontrada: {MSK_ORIGEM}")

    selecionados = None
    if LISTA.exists():
        nomes = [l.strip() for l in LISTA.read_text(encoding="utf-8").splitlines() if l.strip()]
        selecionados = {Path(n).stem for n in nomes}
        print(f"selected.txt: {len(selecionados)} nomes")

    imagens = _stems(IMG_ORIGEM)
    mascaras = _stems(MSK_ORIGEM, recursivo=False)
    print(f"imagens encontradas: {len(imagens)} | mascaras: {len(mascaras)}")

    if selecionados:
        imagens = {k: v for k, v in imagens.items() if k in selecionados}
        print(f"apos filtro de selecao: {len(imagens)}")

    (DESTINO / "images").mkdir(parents=True, exist_ok=True)
    (DESTINO / "masks").mkdir(parents=True, exist_ok=True)

    ok, sem_mascara = 0, []
    for stem, ip in sorted(imagens.items()):
        mp = mascaras.get(stem) or mascaras.get(stem.replace("_image", ""))
        if mp is None:
            sem_mascara.append(stem)
            continue
        shutil.copy2(ip, DESTINO / "images" / f"{stem}.tif")
        shutil.copy2(mp, DESTINO / "masks" / f"{stem}.tif")
        ok += 1

    print(f"\npares copiados: {ok}")
    if sem_mascara:
        print(f"sem mascara correspondente ({len(sem_mascara)}): {sem_mascara[:10]}")


if __name__ == "__main__":
    main()