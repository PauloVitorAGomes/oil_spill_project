"""Treino — A1/A2 supervisionado e A3+U semi-supervisionado com incerteza.


"""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data import (SARDataset, SentinelUnlabeledDataset,
                  discover_pairs, list_tifs, split_by_image)
from models import build_model, mc_dropout
from utils.common import (AverageMeter, get_device, get_logger, load_config,
                          make_scaler, save_json, seed_everything)
from utils.ema import ModelEMA
from utils.losses import CombinedLoss, consistency_loss, pseudo_label_loss
from utils.metrics import SegMetrics
from utils.uncertainty import mc_forward_probs


def ramp_weight(step, warmup):
    if warmup <= 0 or step >= warmup:
        return 1.0
    return math.exp(-5.0 * (1.0 - step / warmup) ** 2)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def split_fingerprint(pairs):
    """Hash estavel da particao de validacao, prova de que nao mudou."""
    nomes = sorted(str(p[0]) for p in pairs)
    return hashlib.md5("".join(nomes).encode("utf-8")).hexdigest()[:12]


def ema_gap(teacher, model):
    """Divergencia media absoluta entre pesos do professor e do aluno.

    Substitui a deducao pelo dado: mostra a cada epoca quanto o professor
    ainda difere do aluno. Se a curva nao cai, a media movel esta travada
    em pesos antigos, que era o sintoma da configuracao v2.
    """
    tot, n = 0.0, 0
    with torch.no_grad():
        for pt, ps in zip(teacher.parameters(), model.parameters()):
            tot += float((pt.detach() - ps.detach()).abs().mean())
            n += 1
    return tot / max(1, n)


def check_mc_variability(teacher, cfg, device, logger):
    """Verifica se o MC dropout produz estimativas diferentes entre passadas."""
    d = cfg["data"]
    cin = len(d.get("bands", [1]))
    patch = int(d["patch_size"])
    x = torch.randn(1, cin, patch, patch, device=device)
    with torch.no_grad():
        p1, _ = mc_forward_probs(teacher, x, T=2, use_amp=False)
        p2, _ = mc_forward_probs(teacher, x, T=2, use_amp=False)
    diff = float((p1 - p2).abs().max())
    logger.info("MC dropout | diferenca entre duas estimativas: %.6f", diff)
    if diff < 1e-6:
        logger.warning(
            "MC dropout NAO varia entre passadas. O dropout esta desligado em "
            "mc_forward_probs e o SSL vai degenerar. Corrigir utils/uncertainty.py.")
    return diff


def check_ssl_config(cfg, logger, train_loader):
    """Sanidade dos hiperparametros do SSL antes de gastar horas de treino.

    A checagem decisiva e o peso residual da inicializacao aleatoria no
    professor ao final do treino. O valor padrao da literatura (0.999) foi
    calibrado em treinos de centenas de milhares de passos; aplicado a um
    treino de 1.800 passos ele mantem 16,5% de peso aleatorio no professor.
    """
    ssl = cfg["ssl"]
    spe = max(1, len(train_loader))
    total = cfg["train"]["epochs"] * spe
    decay = float(ssl["ema_decay"])
    janela = 1.0 / max(1e-9, 1.0 - decay)
    residual = decay ** total

    logger.info("SSL cfg | lam %.2f | beta %.2f | tau_u %.2f | ema %.4f",
                ssl["lam"], ssl["beta"], ssl["tau_u"], decay)
    logger.info("SSL cfg | %d passos/epoca | warmup %d passos (epoca %.1f) | total %d",
                spe, ssl["warmup_steps"], ssl["warmup_steps"] / spe, total)
    logger.info("SSL cfg | janela da media movel: %.0f passos (%.1f epocas)",
                janela, janela / spe)
    logger.info("SSL cfg | peso residual da inicializacao no professor ao final: "
                "%.4f%%", residual * 100.0)

    if float(ssl["tau_u"]) > 0.5:
        logger.warning(
            "tau_u=%.2f. Se a entropia for normalizada em [0,1], isto aceita "
            "pixels com p >= ~0.6 e nao filtra nada. Use 0.20 a 0.30.",
            float(ssl["tau_u"]))
    if float(ssl["beta"]) < 0.3:
        logger.warning(
            "beta=%.2f. Com a perda de consistencia tipicamente em 0.01 a 0.05, "
            "a contribuicao fica abaixo de 0.01 e o termo nao atua. Use 1.0.",
            float(ssl["beta"]))
    if residual > 0.05:
        sugestao = 0.995 if total > 800 else 0.99
        logger.warning(
            "ema_decay=%.4f deixa %.1f%% de peso aleatorio no professor ao fim "
            "de %d passos. O professor comeca sendo quase ruido. Calibre pelo "
            "comprimento do treino: %.3f deixa %.4f%% residual aqui.",
            decay, residual * 100.0, total, sugestao, (sugestao ** total) * 100.0)
    else:
        logger.info("SSL cfg | residual dentro do limite (abaixo de 5%)")


def train_epoch_sup(model, loader, opt, scaler, crit, device, amp, clip):
    model.train()
    meter = AverageMeter()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            logits = model(x)
        loss = crit(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        meter.update(loss.item(), x.size(0))
    return meter.avg


def train_epoch_ssl(model, teacher, lab_loader, unlab_iter, opt, scaler,
                    crit, cfg, device, amp, step, clip, ema=None):
    model.train()
    teacher.eval()
    ssl = cfg["ssl"]
    m_loss, m_sup, m_plw, m_cons, m_consw = (AverageMeter(), AverageMeter(),
                                             AverageMeter(), AverageMeter(),
                                             AverageMeter())
    m_conf, m_ent = AverageMeter(), AverageMeter()

    for xl, yl in lab_loader:
        x_clean, x_noisy = next(unlab_iter)
        xl = xl.to(device, non_blocking=True)
        yl = yl.to(device, non_blocking=True)
        x_clean = x_clean.to(device, non_blocking=True)
        x_noisy = x_noisy.to(device, non_blocking=True)

        with torch.autocast("cuda", enabled=amp):
            logits_l = model(xl)
        l_sup = crit(logits_l.float(), yl)

        probs_t, ent_t = mc_forward_probs(teacher, x_clean,
                                          T=int(float(ssl["T_train"])),
                                          use_amp=amp)

        with torch.autocast("cuda", enabled=amp):
            logits_u = model(x_noisy)
        logits_u = logits_u.float()

        tau = ssl["tau_u"] if step >= ssl["warmup_steps"] else None
        l_pl, frac_conf = pseudo_label_loss(logits_u, probs_t, ent_t,
                                            tau=tau,
                                            conf_thr=ssl["conf_thr_warmup"])
        l_cons = consistency_loss(logits_u, probs_t, ent_t)

        # A rampa vale para os DOIS termos nao supervisionados. Antes ela
        # multiplicava so o pseudo-rotulo, o que deixava a consistencia
        # competindo com o termo supervisionado desde o passo 1.
        w = ramp_weight(step, ssl["warmup_steps"])
        l_pl_w = ssl["lam"] * w * l_pl
        l_cons_w = ssl["beta"] * w * l_cons
        loss = l_sup + l_pl_w + l_cons_w

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()

        if ema is not None:
            ema.update(model)

        bs = xl.size(0)
        m_loss.update(loss.item(), bs)
        m_sup.update(l_sup.item(), bs)
        m_plw.update(l_pl_w.item(), bs)
        m_cons.update(l_cons.item(), bs)
        m_consw.update(l_cons_w.item(), bs)
        m_conf.update(float(frac_conf), 1)
        m_ent.update(float(ent_t.mean()), 1)
        step += 1

    return step, dict(loss=m_loss.avg, sup=m_sup.avg, pl_w=m_plw.avg,
                      cons=m_cons.avg, cons_w=m_consw.avg,
                      frac_conf=m_conf.avg, ent=m_ent.avg)


@torch.no_grad()
def validate(model, loader, num_classes, ignore_index, device):
    model.eval()
    metrics = SegMetrics(num_classes, ignore_index)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x).argmax(1).cpu().numpy()
        metrics.update(pred, y.numpy())
    return metrics


def run_check(cfg, logger, split_seed):
    pairs = discover_pairs(cfg["paths"]["sar_root"])
    train_pairs, val_pairs = split_by_image(
        pairs, cfg["data"]["val_fraction"], split_seed)
    logger.info("Pares encontrados: %d (treino %d / validação %d)",
                len(pairs), len(train_pairs), len(val_pairs))
    logger.info("fingerprint val: %s", split_fingerprint(val_pairs))
    ds = SARDataset(train_pairs, cfg, train=False)
    x, y = ds[0]
    logger.info("Amostra: imagem %s | máscara %s | classes %s",
                tuple(x.shape), tuple(y.shape), torch.unique(y).tolist())
    counts = np.zeros(cfg["data"]["num_classes"], dtype=np.int64)
    for i in range(min(len(ds), 50)):
        _, m = ds[i]
        for c, n in zip(*np.unique(m.numpy(), return_counts=True)):
            if 0 <= int(c) < len(counts):
                counts[int(c)] += int(n)
    names = cfg["data"]["class_names"]
    logger.info("Distribuição de pixels (50 amostras): %s",
                {names[i]: int(counts[i]) for i in range(len(names))})
    from data_balanceado import fracao_central
    f = fracao_central(train_pairs, cfg["data"]["patch_size"])
    logger.info("Recorte central no treino | vazio em %d/%d (%.1f%%) | mediana %.3f",
                int((f == 0).sum()), len(f), 100.0 * (f == 0).mean(),
                float(np.median(f)))
    root = cfg["paths"].get("br_unlabeled_root")
    if root and Path(root).is_dir():
        logger.info("Patches não rotulados: %d", len(list_tifs(root)))
    else:
        logger.info("br_unlabeled_root ausente — etapa SSL não rodará.")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--stage", choices=["sup", "ssl"], default="sup")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--decoder", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lr-horizon", choices=["steps", "epochs"], default="steps",
                    help="steps mantem o comportamento dos runs ja feitos; "
                         "epochs corrige o decaimento e invalida a comparacao "
                         "com os quatro supervisionados existentes.")
    ap.add_argument("--sampling", choices=["old", "rand", "bal"], default="old",
                    help="old usa o SARDataset original; rand e bal usam "
                         "amostragem de patch com vies positivo 0 e 0.5.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.encoder:
        cfg["model"]["encoder"] = args.encoder
    if args.decoder:
        cfg["model"]["decoder"] = args.decoder
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs

    base_seed = int(cfg["seed"])
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    split_seed = int(cfg["data"].get("split_seed", base_seed))

    if args.tag:
        tag = args.tag
    else:
        tag = f"{args.stage}_{cfg['model']['encoder']}"
        if args.seed is not None and int(args.seed) != base_seed:
            tag = f"{tag}_seed{args.seed}"

    run_dir = Path(cfg["paths"]["runs_dir"]) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "best.pt").exists() and not args.overwrite:
        raise SystemExit(
            f"{run_dir} ja possui best.pt. Use --tag diferente ou --overwrite.")

    logger = get_logger(tag, run_dir / "train.log")
    seed_everything(cfg["seed"])

    device = get_device()
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    logger.info("Dispositivo: %s | AMP: %s | encoder: %s",
                device, amp, cfg["model"]["encoder"])
    logger.info("semente init %d | split_seed %d", cfg["seed"], split_seed)

    with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    pairs = discover_pairs(cfg["paths"]["sar_root"])
    train_pairs, val_pairs = split_by_image(
        pairs, cfg["data"]["val_fraction"], split_seed)
    logger.info("particao | treino %d | val %d | fingerprint %s",
                len(train_pairs), len(val_pairs), split_fingerprint(val_pairs))

    if args.check:
        run_check(cfg, logger, split_seed)
        return

    # Amostragem: o flag escolhe o dataset de fato.
    if args.sampling == "old":
        train_ds = SARDataset(train_pairs, cfg, train=True)
    else:
        from data_balanceado import PatchDataset
        p_pos = 0.0 if args.sampling == "rand" else 0.5
        train_ds = PatchDataset(train_pairs, cfg, train=True, p_positiva=p_pos)
        logger.info("amostragem | %s | p_positiva %.2f | min_frac %.2f",
                    args.sampling, p_pos, float(cfg["data"].get("min_frac", 0.02)))

    # validacao 
    val_ds = SARDataset(val_pairs, cfg, train=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                              shuffle=True, num_workers=cfg["train"]["num_workers"],
                              pin_memory=True, drop_last=True,
                              persistent_workers=cfg["train"]["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"],
                            shuffle=False, num_workers=cfg["train"]["num_workers"],
                            pin_memory=True)

    if args.sampling != "old":
        from data_balanceado import fracao_central
        f = fracao_central(train_pairs, cfg["data"]["patch_size"])
        logger.info("amostragem | recorte central vazio em %d/%d imagens (%.1f%%)",
                    int((f == 0).sum()), len(f), 100.0 * (f == 0).mean())

    unlab_iter = None
    if args.stage == "ssl":
        unlab_paths = list_tifs(cfg["paths"]["br_unlabeled_root"])
        unlab_ds = SentinelUnlabeledDataset(unlab_paths, cfg)
        unlab_loader = DataLoader(unlab_ds, batch_size=cfg["train"]["batch_size"],
                                  shuffle=True, num_workers=cfg["train"]["num_workers"],
                                  pin_memory=True, drop_last=False)
        if len(unlab_loader) == 0:
            raise RuntimeError(
                f"br_unlabeled tem {len(unlab_ds)} patches com batch_size "
                f"{cfg['train']['batch_size']}. Sem batches o SSL trava em loop.")
        unlab_iter = cycle(unlab_loader)
        logger.info("SSL ativo com %d patches nao rotulados (%d batches)",
                    len(unlab_ds), len(unlab_loader))

    model = build_model(cfg).to(device)
    teacher = ModelEMA(model, cfg["ssl"]["ema_decay"]) if args.stage == "ssl" else None

    if args.stage == "ssl":
        check_mc_variability(teacher.module, cfg, device, logger)
        check_ssl_config(cfg, logger, train_loader)

    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])

    if args.lr_horizon == "epochs":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["train"]["epochs"])
        logger.warning("lr_horizon=epochs: o LR decai de verdade, mas os modelos "
                       "supervisionados ja treinados usaram horizonte em passos. "
                       "Retreine-os antes de comparar.")
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["train"]["epochs"] * max(1, len(train_loader)))
        logger.info("lr_horizon=steps: LR praticamente constante, igual aos runs "
                    "anteriores. Mantido por comparabilidade.")

    scaler = make_scaler(amp)
    crit = CombinedLoss(cfg["data"]["num_classes"], cfg["data"]["ignore_index"])

    best = -1.0
    step = 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        if args.stage == "sup":
            loss = train_epoch_sup(model, train_loader, opt, scaler, crit,
                                   device, amp, cfg["train"]["grad_clip"])
            sched.step()
            logger.info("epoch %d/%d | loss %.4f", epoch,
                        cfg["train"]["epochs"], loss)
        else:
            step, st = train_epoch_ssl(
                model, teacher.module, train_loader, unlab_iter, opt, scaler,
                crit, cfg, device, amp, step, cfg["train"]["grad_clip"],
                ema=teacher)
            sched.step()
            residual = float(cfg["ssl"]["ema_decay"]) ** step
            gap = ema_gap(teacher.module, model)
            logger.info(
                "epoch %d/%d | loss %.4f | sup %.4f | pl %.4f | cons %.4f "
                "| cons_peso %.4f | frac_conf %.3f | ent %.4f "
                "| ema_gap %.6f | ema_res %.4f%%",
                epoch, cfg["train"]["epochs"], st["loss"], st["sup"],
                st["pl_w"], st["cons"], st["cons_w"], st["frac_conf"],
                st["ent"], gap, residual * 100.0)
            if step >= cfg["ssl"]["warmup_steps"]:
                if st["frac_conf"] > 0.80:
                    logger.warning(
                        "  frac_conf %.3f: o limiar de entropia esta aceitando "
                        "quase tudo. Reduza tau_u.", st["frac_conf"])
                elif st["frac_conf"] < 0.02:
                    logger.warning(
                        "  frac_conf %.3f: o limiar esta rejeitando quase tudo. "
                        "Aumente tau_u.", st["frac_conf"])
                if st["cons_w"] < 0.005:
                    logger.warning(
                        "  cons_peso %.4f: o termo de consistencia nao atua. "
                        "Aumente beta.", st["cons_w"])

        metrics = validate(model, val_loader, cfg["data"]["num_classes"],
                           cfg["data"]["ignore_index"], device)
        report = metrics.report(cfg["data"]["class_names"])
        logger.info("  val mIoU %.4f | %s",
                    report["miou"] if "miou" in report else report["mIoU"],
                    {k: (round(v["iou"], 3) if v["iou"] is not None else None)
                     for k, v in report["per_class"].items()})

        score = ((report.get("per_class", {}).get("oleo") or {}).get("iou")) or 0.0
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "epoch": epoch, "miou": score}, run_dir / "best.pt")
            save_json(report, run_dir / "best_metrics.json")
            if teacher is not None:
                torch.save({"model": teacher.module.state_dict(),
                            "cfg": cfg, "epoch": epoch},
                           run_dir / "best_teacher.pt")
            logger.info("novo melhor IoU oleo %.4f — checkpoint salvo", score)

    torch.save({"model": model.state_dict(), "cfg": cfg,
                "epoch": cfg["train"]["epochs"]}, run_dir / "last.pt")
    logger.info("Concluído. Melhor IoU oleo: %.4f | run: %s", best, run_dir)


if __name__ == "__main__":
    main()