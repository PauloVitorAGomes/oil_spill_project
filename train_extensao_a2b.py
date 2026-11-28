"""Treinamento e avaliação modular dos 4 novos braços sobre A2b (SegFormer-B2 + DeepLabV3+):
  1. A2b_bal        : Controle supervisionado puro (amostragem balanceada, entrada original)
  2. A2b_bal + GLCM : Supervisionado com enriquecimento textural [VV, Homogeneity, Variance]
  3. A2b_bal + MIM  : Fine-tuning supervisionado a partir de segformer_b2_mim.pth + GLCM
  4. A3Uv3 + MIM    : Mean Teacher (tau_u=0.25, beta=0.5, alpha=0.995) com segformer_b2_mim.pth + GLCM

Reutiliza integralmente os módulos de perdas, métricas, EMA, incerteza e protocolo de avaliação
do código original, sem modificar train.py, avaliar_inteira.py ou avaliar_pareado.py.
"""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from data import SARDataset, SentinelUnlabeledDataset, discover_pairs, list_tifs, split_by_image
from data.augmentations import add_speckle
from diagnostico.data_balanceado import PatchDataset
from models import build_model
from prepare_dataset import split_fingerprint_crossplatform
from train import (
    check_mc_variability,
    check_ssl_config,
    cycle,
    ema_gap,
    train_epoch_ssl,
    train_epoch_sup,
    validate,
)
from utils.common import get_device, get_logger, load_config, make_scaler, save_json, seed_everything
from utils.ema import ModelEMA
from utils.losses import CombinedLoss

DEFAULT_GLCM_DIR = Path("data/processed_glcm")
DEFAULT_UNLAB_DIR = Path("data/br_unlabeled")


class GLCMPatchDataset(Dataset):
    """Equivalente exato ao PatchDataset (data_balanceado.py), lendo [VV, Homogeneity, Variance] de .npy."""

    def __init__(self, pairs, cfg, glcm_dir=DEFAULT_GLCM_DIR, train=True, p_positiva=0.5, min_frac=0.02, tentativas=12):
        self.pairs = list(pairs)
        self.cfg = cfg
        self.glcm_dir = Path(glcm_dir)
        self.train = train
        self.p_positiva = float(p_positiva)
        self.min_frac = float(min_frac)
        self.tentativas = int(tentativas)
        self.patch = int(cfg["data"]["patch_size"])

        self._masks = {}
        for ip, mp in self.pairs:
            with rasterio.open(str(mp)) as s:
                self._masks[Path(ip).stem] = s.read(1)

    def __len__(self):
        return len(self.pairs)

    def _ler_glcm_mmap(self, stem):
        npy_path = self.glcm_dir / f"{stem}.npy"
        return np.load(npy_path, mmap_mode="r"), self._masks[stem]

    def _sorteia(self, msk):
        h, w = msk.shape
        p = self.patch
        max_y, max_x = h - p, w - p
        pede_positivo = self.train and self.p_positiva > 0 and np.random.rand() < self.p_positiva
        if not pede_positivo:
            return np.random.randint(0, max_y + 1), np.random.randint(0, max_x + 1)
        melhor = None
        for _ in range(self.tentativas):
            y = np.random.randint(0, max_y + 1)
            x = np.random.randint(0, max_x + 1)
            frac = float((msk[y : y + p, x : x + p] == 1).mean())
            if frac > 0 and (melhor is None or frac > melhor[0]):
                melhor = (frac, y, x)
            if frac >= self.min_frac:
                return y, x
        if melhor is not None:
            return melhor[1], melhor[2]
        return np.random.randint(0, max_y + 1), np.random.randint(0, max_x + 1)

    def _augmenta(self, x, y):
        if not self.train:
            return x, y
        if np.random.rand() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if np.random.rand() < 0.5:
            x, y = x[:, ::-1, :], y[::-1, :]
        k = np.random.randint(0, 4)
        if k:
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(0, 1))
        return np.ascontiguousarray(x), np.ascontiguousarray(y)

    def __getitem__(self, i):
        ip, _ = self.pairs[i]
        stem = Path(ip).stem
        img_mmap, msk = self._ler_glcm_mmap(stem)
        y0, x0 = self._sorteia(msk)
        p = self.patch
        x = np.array(img_mmap[:, y0 : y0 + p, x0 : x0 + p], dtype=np.float32)
        y = msk[y0 : y0 + p, x0 : x0 + p].astype(np.int64)
        x, y = self._augmenta(x, y)
        return torch.from_numpy(x).float(), torch.from_numpy(y).long()


class GLCMValCenterDataset(Dataset):
    """Equivalente exato ao SARDataset(val_pairs, train=False) (recorte central 128x128), lendo .npy GLCM."""

    def __init__(self, pairs, cfg, glcm_dir=DEFAULT_GLCM_DIR):
        self.pairs = list(pairs)
        self.glcm_dir = Path(glcm_dir)
        self.patch = int(cfg["data"]["patch_size"])
        self._items = []
        for ip, mp in self.pairs:
            stem = Path(ip).stem
            arr = np.load(self.glcm_dir / f"{stem}.npy", mmap_mode="r")
            with rasterio.open(str(mp)) as s:
                msk = s.read(1)
            _, h, w = arr.shape
            p = self.patch
            y0, x0 = (h - p) // 2, (w - p) // 2
            x_c = np.array(arr[:, y0 : y0 + p, x0 : x0 + p], dtype=np.float32)
            y_c = np.array(msk[y0 : y0 + p, x0 : x0 + p], dtype=np.int64)
            self._items.append((torch.from_numpy(x_c).float(), torch.from_numpy(y_c).long()))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]


class GLCMUnlabeledDataset(Dataset):
    """Equivalente ao SentinelUnlabeledDataset para Mean Teacher, lendo [VV, Homogeneity, Variance] de .npy."""

    def __init__(self, paths, cfg, glcm_dir=DEFAULT_GLCM_DIR):
        self.stems = [Path(p).stem for p in paths]
        self.glcm_dir = Path(glcm_dir)
        self.patch = int(cfg["data"]["patch_size"])
        self.rng = np.random.default_rng(cfg.get("seed", 42))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        arr = np.load(self.glcm_dir / f"{self.stems[i]}.npy", mmap_mode="r")
        _, h, w = arr.shape
        p = self.patch
        y0 = int(self.rng.integers(0, h - p + 1))
        x0 = int(self.rng.integers(0, w - p + 1))
        clean = np.array(arr[:, y0 : y0 + p, x0 : x0 + p], dtype=np.float32)
        if self.rng.random() < 0.5:
            clean = clean[:, :, ::-1]
        if self.rng.random() < 0.5:
            clean = clean[:, ::-1, :]
        clean = np.ascontiguousarray(clean)
        noisy = add_speckle(clean, rng=self.rng)
        return torch.from_numpy(clean), torch.from_numpy(noisy)


class CachedPatchDataset(PatchDataset):
    """Versão otimizada de PatchDataset para A2b_bal que faz cache em RAM evitando reabrir TIFF 1.800 vezes."""

    def __init__(self, pairs, cfg, train=True, p_positiva=0.5, min_frac=0.02, tentativas=12):
        super().__init__(pairs, cfg, train=train, p_positiva=p_positiva, min_frac=min_frac, tentativas=tentativas)
        self._cache = {}

    def _ler(self, i):
        if i not in self._cache:
            img, msk = super()._ler(i)
            self._cache[i] = (img.astype(np.float16), msk)
        img16, msk = self._cache[i]
        return img16, msk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ssl_v3.yaml")
    ap.add_argument("--stage", choices=["sup", "ssl"], default="sup")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--decoder", default="deeplabv3plus")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--use-glcm", action="store_true",
                    help="Substitui a entrada original por [VV, Homogeneity, Variance] de processed_glcm/")
    ap.add_argument("--pretrained-encoder", default=None,
                    help="Caminho para segformer_b2_mim.pth para inicializar o encoder mit_b2")
    ap.add_argument("--glcm-dir", default=None)
    ap.add_argument("--unlab-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    glcm_dir = str(
        args.glcm_dir
        or os.environ.get("OIL_SPILL_GLCM_DIR")
        or cfg.get("paths", {}).get("glcm_root", DEFAULT_GLCM_DIR)
    )
    unlab_dir = str(
        args.unlab_dir
        or cfg.get("paths", {}).get("br_unlabeled_root", DEFAULT_UNLAB_DIR)
    )

    cfg["model"]["encoder"] = args.encoder
    cfg["model"]["decoder"] = args.decoder
    cfg["train"]["epochs"] = args.epochs
    cfg["seed"] = int(args.seed)
    cfg["paths"]["br_unlabeled_root"] = unlab_dir

    if args.use_glcm:
        cfg["model"]["in_channels"] = 3
        cfg["data"]["bands"] = [1, 2, 3]
        cfg["data"]["use_glcm"] = True
        cfg["data"]["glcm_dir"] = glcm_dir
    else:
        cfg["model"]["in_channels"] = 2
        cfg["data"]["bands"] = [1, 2]
        cfg["data"]["use_glcm"] = False

    if args.pretrained_encoder:
        cfg["model"]["pretrained_mim"] = str(args.pretrained_encoder)

    run_dir = Path(cfg["paths"]["runs_dir"]) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "best.pt").exists() and not args.overwrite:
        print(f"[SKIP] {run_dir} ja possui best.pt.")
        return

    logger = get_logger(args.tag, run_dir / "train.log")
    seed_everything(cfg["seed"])

    device = get_device()
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    logger.info(
        "Dispositivo: %s | AMP: %s | stage: %s | encoder: %s | in_channels: %d | use_glcm: %s | mim: %s",
        device, amp, args.stage, cfg["model"]["encoder"],
        cfg["model"]["in_channels"], args.use_glcm, args.pretrained_encoder or "None",
    )
    logger.info("semente init %d | split_seed 42", cfg["seed"])

    with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    pairs = discover_pairs(cfg["paths"]["sar_root"])
    train_pairs, val_pairs = split_by_image(pairs, cfg["data"]["val_fraction"], seed=42)
    fp = split_fingerprint_crossplatform(val_pairs)
    logger.info("particao | treino %d | val %d | fingerprint %s", len(train_pairs), len(val_pairs), fp)
    if fp != "814b38785946":
        raise RuntimeError(f"Fingerprint divergente: {fp}")

    if args.use_glcm:
        train_ds = GLCMPatchDataset(train_pairs, cfg, glcm_dir=glcm_dir, train=True, p_positiva=0.5)
        val_ds = GLCMValCenterDataset(val_pairs, cfg, glcm_dir=glcm_dir)
    else:
        train_ds = CachedPatchDataset(train_pairs, cfg, train=True, p_positiva=0.5)
        val_ds = SARDataset(val_pairs, cfg, train=False)

    logger.info("amostragem | bal | p_positiva 0.50 | min_frac 0.02")

    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"],
        shuffle=True, num_workers=0, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"],
        shuffle=False, num_workers=0, pin_memory=False,
    )

    unlab_iter = None
    if args.stage == "ssl":
        unlab_paths = list_tifs(unlab_dir)
        if args.use_glcm:
            unlab_ds = GLCMUnlabeledDataset(unlab_paths, cfg, glcm_dir=glcm_dir)
        else:
            unlab_ds = SentinelUnlabeledDataset(unlab_paths, cfg)
        unlab_loader = DataLoader(
            unlab_ds, batch_size=cfg["train"]["batch_size"],
            shuffle=True, num_workers=0, pin_memory=False, drop_last=False,
        )
        unlab_iter = cycle(unlab_loader)
        logger.info("SSL ativo com %d patches nao rotulados (%d batches)", len(unlab_ds), len(unlab_loader))

    model = build_model(cfg).to(device)
    if args.pretrained_encoder:
        mim_ckpt = torch.load(args.pretrained_encoder, map_location=device, weights_only=False)
        enc_state = mim_ckpt.get("encoder_state_dict", mim_ckpt)
        res = model.net.encoder.load_state_dict(enc_state)
        missing = getattr(res, "missing_keys", [])
        unexpected = getattr(res, "unexpected_keys", [])
        logger.info(
            "Pesos SimMIM carregados de %s (epoca=%s, L1=%.4f) | missing=%d, unexpected=%d",
            args.pretrained_encoder, mim_ckpt.get("epoch", "?"),
            float(mim_ckpt.get("l1_masked_loss", 0.0)), len(missing), len(unexpected),
        )

    teacher = ModelEMA(model, cfg["ssl"]["ema_decay"]) if args.stage == "ssl" else None

    if args.stage == "ssl":
        check_mc_variability(teacher.module, cfg, device, logger)
        check_ssl_config(cfg, logger, train_loader)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["train"]["epochs"] * max(1, len(train_loader))
    )
    logger.info("lr_horizon=steps: LR praticamente constante, igual aos runs anteriores. Mantido por comparabilidade.")

    scaler = make_scaler(amp)
    crit = CombinedLoss(cfg["data"]["num_classes"], cfg["data"]["ignore_index"])

    best = -1.0
    step = 0
    history = []
    t_run = time.perf_counter()

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t_ep = time.perf_counter()
        if args.stage == "sup":
            loss = train_epoch_sup(
                model, train_loader, opt, scaler, crit,
                device, amp, cfg["train"]["grad_clip"],
            )
            sched.step()
            logger.info("epoch %d/%d | loss %.4f | %.1fs", epoch, cfg["train"]["epochs"], loss, time.perf_counter() - t_ep)
            ep_stats = {"epoch": epoch, "loss": loss}
        else:
            step, st = train_epoch_ssl(
                model, teacher.module, train_loader, unlab_iter, opt, scaler,
                crit, cfg, device, amp, step, cfg["train"]["grad_clip"],
                ema=teacher,
            )
            sched.step()
            residual = float(cfg["ssl"]["ema_decay"]) ** step
            gap = ema_gap(teacher.module, model)
            logger.info(
                "epoch %d/%d | loss %.4f | sup %.4f | pl %.4f | cons %.4f "
                "| cons_peso %.4f | frac_conf %.3f | ent %.4f "
                "| ema_gap %.6f | ema_res %.4f%% | %.1fs",
                epoch, cfg["train"]["epochs"], st["loss"], st["sup"],
                st["pl_w"], st["cons"], st["cons_w"], st["frac_conf"],
                st["ent"], gap, residual * 100.0, time.perf_counter() - t_ep,
            )
            ep_stats = {"epoch": epoch, **st, "ema_gap": gap, "ema_res": residual}

        metrics = validate(
            model, val_loader, cfg["data"]["num_classes"],
            cfg["data"]["ignore_index"], device,
        )
        report = metrics.report(cfg["data"]["class_names"])
        logger.info(
            "  val mIoU %.4f | %s",
            report["miou"] if "miou" in report else report["mIoU"],
            {k: (round(v["iou"], 3) if v["iou"] is not None else None) for k, v in report["per_class"].items()},
        )

        score = ((report.get("per_class", {}).get("oleo") or {}).get("iou")) or 0.0
        ep_stats["val_iou_oleo_center"] = score
        history.append(ep_stats)

        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "miou": score}, run_dir / "best.pt")
            save_json(report, run_dir / "best_metrics.json")
            if teacher is not None:
                torch.save({"model": teacher.module.state_dict(), "cfg": cfg, "epoch": epoch}, run_dir / "best_teacher.pt")
            logger.info("novo melhor IoU oleo %.4f — checkpoint salvo", score)

    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": cfg["train"]["epochs"]}, run_dir / "last.pt")
    save_json({"history": history, "best_val_iou_center": best}, run_dir / "train_history.json")
    logger.info(
        "Concluído em %.1f min. Melhor IoU oleo (centro): %.4f | run: %s",
        (time.perf_counter() - t_run) / 60.0, best, run_dir,
    )


if __name__ == "__main__":
    main()
