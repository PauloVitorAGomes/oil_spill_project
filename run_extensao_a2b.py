"""Orquestrador completo dos 4 novos braços experimentais sobre A2b (SegFormer-B2 + DeepLabV3+):
  1. A2b_bal        : 3 seeds (42, 2026, 7777)
  2. A2b_bal_glcm   : 3 seeds (42, 2026, 7777)
  3. A2b_bal_mim    : 3 seeds (42, 2026, 7777)
  4. A3Uv3_mim      : 3 seeds (42, 2026, 7777)

Executa sequencialmente ou paralelamente (2 processos com OMP_NUM_THREADS=6 para otimizar CPU de 12 núcleos),
avalia todos os checkpoints em cena completa (2048x2048) e gera os CSVs/JSONs consolidados.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time

PYTHON = sys.executable
SEEDS = [42, 2026, 7777]
MIM_CKPT = "runs/pretrained/segformer_b2_mim.pth"

EXPERIMENTS = [
    # Braço 1: A2b_bal (Controle Supervisionado Puro)
    *[
        {
            "grupo": "A2b_bal",
            "tag": f"A2b_bal_s{s}",
            "stage": "sup",
            "seed": s,
            "use_glcm": False,
            "pretrained": None,
        }
        for s in SEEDS
    ],
    # Braço 2: A2b_bal + GLCM (Enriquecimento Textural)
    *[
        {
            "grupo": "A2b_bal_glcm",
            "tag": f"A2b_bal_glcm_s{s}",
            "stage": "sup",
            "seed": s,
            "use_glcm": True,
            "pretrained": None,
        }
        for s in SEEDS
    ],
    # Braço 3: A2b_bal + MIM (Pré-treino Autossupervisionado SimMIM + Fine-tuning Supervisionado)
    *[
        {
            "grupo": "A2b_bal_mim",
            "tag": f"A2b_bal_mim_s{s}",
            "stage": "sup",
            "seed": s,
            "use_glcm": True,
            "pretrained": MIM_CKPT,
        }
        for s in SEEDS
    ],
    # Braço 4: A3Uv3 + MIM (Mean Teacher Estabilizado com Inicialização SimMIM + GLCM)
    *[
        {
            "grupo": "A3Uv3_mim",
            "tag": f"A3Uv3_mim_s{s}",
            "stage": "ssl",
            "seed": s,
            "use_glcm": True,
            "pretrained": MIM_CKPT,
        }
        for s in SEEDS
    ],
]


def run_single_experiment(exp, threads_per_job=6):
    tag = exp["tag"]
    last_pt = Path("runs") / tag / "last.pt"
    if last_pt.exists():
        return tag, 0.0, "SKIPPED (last.pt exists)"

    cmd = [
        PYTHON,
        "train_extensao_a2b.py",
        "--config", "config/ssl_v3.yaml",
        "--stage", exp["stage"],
        "--encoder", "mit_b2",
        "--decoder", "deeplabv3plus",
        "--tag", tag,
        "--seed", str(exp["seed"]),
        "--overwrite",
    ]
    if exp["use_glcm"]:
        cmd.append("--use-glcm")
    if exp["pretrained"]:
        cmd.extend(["--pretrained-encoder", exp["pretrained"]])

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads_per_job)
    env["MKL_NUM_THREADS"] = str(threads_per_job)
    env["OPENBLAS_NUM_THREADS"] = str(threads_per_job)

    t0 = time.perf_counter()
    print(f"[START] {tag} | cmd: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, capture_output=False)
    dt = (time.perf_counter() - t0) / 60.0
    if res.returncode != 0:
        raise RuntimeError(f"Falha no experimento {tag} (exit code {res.returncode})")
    print(f"[DONE]  {tag} em {dt:.1f} min", flush=True)
    return tag, dt, "OK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2,
                    help="Numero de runs simultaneos em CPU (padrao=2 com 6 threads cada)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--grupos", nargs="+", default=None,
                    help="Filtrar grupos especificos (ex: A2b_bal A2b_bal_glcm)")
    ap.add_argument("--apenas-avaliar", action="store_true")
    args = ap.parse_args()

    exps = EXPERIMENTS
    if args.grupos:
        exps = [e for e in exps if e["grupo"] in set(args.grupos)]

    if not args.apenas_avaliar:
        t_all = time.perf_counter()
        # Separa supervisionados (rápidos) e SSL (mais pesados com T=8 MC dropout)
        sup_exps = [e for e in exps if e["stage"] == "sup"]
        ssl_exps = [e for e in exps if e["stage"] == "ssl"]

        if sup_exps:
            print(f"=== Executando {len(sup_exps)} runs supervisionados (parallel={args.parallel}) ===", flush=True)
            with ProcessPoolExecutor(max_workers=args.parallel) as pool:
                futs = [pool.submit(run_single_experiment, e, args.threads) for e in sup_exps]
                for f in as_completed(futs):
                    tag, dt, st = f.result()
                    print(f"  -> Finalizado: {tag} ({st}, {dt:.1f} min)", flush=True)

        if ssl_exps:
            print(f"=== Executando {len(ssl_exps)} runs semissupervisionados A3Uv3_mim (parallel={args.parallel}) ===", flush=True)
            with ProcessPoolExecutor(max_workers=args.parallel) as pool:
                futs = [pool.submit(run_single_experiment, e, args.threads) for e in ssl_exps]
                for f in as_completed(futs):
                    tag, dt, st = f.result()
                    print(f"  -> Finalizado: {tag} ({st}, {dt:.1f} min)", flush=True)

        print(f"\nTodos os treinos concluídos em {(time.perf_counter() - t_all)/60.0:.1f} min!", flush=True)

    # Avaliação em cena inteira por grupo
    grupos_unicos = []
    for e in exps:
        if e["grupo"] not in grupos_unicos:
            grupos_unicos.append(e["grupo"])

    for g in grupos_unicos:
        runs_g = [str(Path("runs") / e["tag"]) for e in EXPERIMENTS if e["grupo"] == g]
        if all((Path(r) / "best.pt").exists() for r in runs_g):
            subprocess.run(
                [PYTHON, "avaliar_extensao_a2b.py", "--grupo", g, "--runs", *runs_g],
                check=True,
            )

    # Consolidação final (CSV + JSON + Bootstrap 10.000)
    subprocess.run([PYTHON, "avaliar_extensao_a2b.py", "--consolidar"], check=True)


if __name__ == "__main__":
    main()
