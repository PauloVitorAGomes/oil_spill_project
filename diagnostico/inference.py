"""Inferência — janela deslizante com MC dropout e exportação GeoTIFF.

Modo cena (evento 2019):
  python inference.py --mode scene \
      --ckpt runs/A3U/best_teacher.pt \
      --scenes "D:/oil_spill_data/event_2019" \
      --out runs/pred_2019

Modo patches (avaliação quantitativa):
  python inference.py --mode patches --ckpt runs/A3U/best_teacher.pt
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from data import KrestenitisDataset, discover_pairs, sar_to_unit, list_tifs
from models import SarSegmenter
from utils.common import get_device, get_logger, load_config, save_json, seed_everything
from utils.metrics import SegMetrics
from utils.raster import read_scene, write_prediction
from utils.uncertainty import mc_forward_probs
from utils.visualize import save_panel


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["cfg"]
    m = cfg["model"]
    model = SarSegmenter(encoder=m["encoder"],
                         num_classes=cfg["data"]["num_classes"],
                         in_channels=m["in_channels"],
                         dropout=m["dropout"],
                         weights=None)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


def sliding_window_probs(model, image, num_classes, patch, stride,
                         T, device, use_amp=True):
    """image: float32 CxHxW normalizado. Retorna probs (C,H,W) e entropia (H,W)."""
    _, H, W = image.shape
    pad = patch // 2
    imgp = np.pad(image, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    _, Hp, Wp = imgp.shape

    prob_acc = np.zeros((num_classes, Hp, Wp), dtype=np.float32)
    ent_acc = np.zeros((Hp, Wp), dtype=np.float32)
    count = np.zeros((Hp, Wp), dtype=np.float32)

    ys = list(range(0, max(Hp - patch, 0) + 1, stride))
    xs = list(range(0, max(Wp - patch, 0) + 1, stride))
    if ys[-1] != Hp - patch:
        ys.append(Hp - patch)
    if xs[-1] != Wp - patch:
        xs.append(Wp - patch)

    for y in ys:
        for x in xs:
            tile = torch.from_numpy(imgp[:, y:y + patch, x:x + patch])[None].to(device)
            probs, ent = mc_forward_probs(model, tile, T=T, use_amp=use_amp)
            prob_acc[:, y:y + patch, x:x + patch] += probs[0].cpu().numpy()
            ent_acc[y:y + patch, x:x + patch] += ent[0].cpu().numpy()
            count[y:y + patch, x:x + patch] += 1.0

    count = np.maximum(count, 1.0)
    prob_acc /= count[None]
    ent_acc /= count
    return prob_acc[:, pad:pad + H, pad:pad + W], ent_acc[pad:pad + H, pad:pad + W]


def run_scene_mode(args, cfg, logger, device):
    model, ckpt_cfg = load_model(args.ckpt, device)
    cfg = ckpt_cfg
    paths = list_tifs(args.scenes)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    num_classes = cfg["data"]["num_classes"]
    patch = args.patch or cfg["infer"]["patch_size"]
    stride = args.stride or cfg["infer"]["stride"]
    T = args.mc or cfg["infer"]["T_mc"]

    logger.info("%d cenas | patch %d | stride %d | T=%d", len(paths), patch, stride, T)

    for p in paths:
        scene = read_scene(p)
        img = sar_to_unit(scene["image"], cfg["data"]["db_min"], cfg["data"]["db_max"])[None]

        probs, ent = sliding_window_probs(model, img, num_classes, patch,
                                          stride, T, device)
        pred = probs.argmax(0)
        conf = probs.max(0)
        oil_prob = probs[cfg["data"]["class_names"].index("oleo")]

        write_prediction(out_dir / f"{Path(p).stem}_pred.tif",
                         pred, oil_prob, ent, conf, scene["profile"])
        save_panel(out_dir / f"{Path(p).stem}_view.png",
                   img[0], pred=pred, uncertainty=ent,
                   title=Path(p).stem)

        oil_frac = float((pred == cfg["data"]["class_names"].index("oleo")).mean())
        logger.info("%s | pixels de óleo %.4f | incerteza média %.3f",
                    Path(p).stem, oil_frac, float(ent.mean()))


def run_patch_mode(args, cfg, logger, device):
    model, ckpt_cfg = load_model(args.ckpt, device)
    cfg = ckpt_cfg
    pairs = discover_pairs(cfg["paths"]["krestenitis_root"])
    ds = KrestenitisDataset(pairs, cfg, train=False)
    num_classes = cfg["data"]["num_classes"]
    metrics = SegMetrics(num_classes, cfg["data"]["ignore_index"])
    T = args.mc or cfg["infer"]["T_mc"]

    model.eval()
    for i in range(len(ds)):
        x, y = ds[i]
        probs, _ = mc_forward_probs(model, x[None].to(device), T=T, use_amp=True)
        metrics.update(probs.argmax(1).cpu().numpy(), y.numpy()[None])
        if (i + 1) % 50 == 0:
            logger.info("%d/%d patches", i + 1, len(ds))

    report = metrics.report(cfg["data"]["class_names"])
    report["fpr_look_alike"] = metrics.false_positive_rate(
        cfg["data"]["class_names"].index("look_alike"))
    save_json(report, Path(args.out) / "eval_report.json")
    logger.info("mIoU %.4f", report["mIoU"])
    for name, vals in report["per_class"].items():
        logger.info("  %-12s IoU %s | F1 %s", name,
                    vals["iou"], vals["f1"])
    logger.info("FPR look-alike: %.4f", report["fpr_look_alike"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["scene", "patches"], default="scene")
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--out", default="runs/pred")
    ap.add_argument("--patch", type=int, default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--mc", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = get_device()
    logger = get_logger("inference", Path(args.out) / "inference.log")

    if args.mode == "scene":
        if not args.scenes:
            raise SystemExit("--scenes é obrigatório no modo scene")
        run_scene_mode(args, cfg, logger, device)
    else:
        run_patch_mode(args, cfg, logger, device)


if __name__ == "__main__":
    main()