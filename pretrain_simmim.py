"""Pré-treinamento Autossupervisionado Masked Image Modeling (SimMIM) no encoder SegFormer-B2.

Conformidade estrita com as regras do projeto:
  - Dados sem rótulo: 1.050 cenas não rotuladas + 120 cenas de treino da partição fixa
    (hash 814b38785946), totalizando 1.170 cenas (sem nenhum acesso às máscaras ou às 30 cenas de validação).
  - Entrada: 3 canais [VV, Homogeneity, Variance] pré-computados via GLCM 9x9 (32 níveis).
  - Amostragem: patches aleatórios 128x128 (mesma escala espacial do fine-tuning).
  - Mascaramento SimMIM: blocos de 16x16 pixels com razão de máscara de 65% (mask_ratio=0.65),
    substituindo os pixels mascarados por um token aprendível (mask_token).
  - Função de perda: L1 calculada EXCLUSIVAMENTE sobre os pixels mascarados.
  - Orçamento enxuto para CPU: 30 épocas x 60 passos/época = 1.800 passos (batch_size=2, AdamW),
    salvando checkpoint intermediário a cada 5 épocas e o checkpoint final em:
      runs/pretrained/segformer_b2_mim.pth (e cópia na raiz segformer_b2_mim.pth).
"""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data.dataset_sar import discover_pairs, split_by_image
from data.dataset_sentinel import list_tifs
from models import build_model
from prepare_dataset import split_fingerprint_crossplatform
from utils.common import AverageMeter, get_device, get_logger, load_config, save_json, seed_everything

DEFAULT_GLCM_DIR = Path("data/processed_glcm")
DEFAULT_UNLAB_DIR = Path("data/br_unlabeled")


class SimMIMGLCMDataset(Dataset):
    """Amostra patches aleatórios 128x128 das 1.170 cenas (1.050 unlabeled + 120 train) a partir dos .npy GLCM."""

    def __init__(self, stems, glcm_dir=DEFAULT_GLCM_DIR, patch_size=128, samples_per_epoch=120, seed=42):
        self.paths = [Path(glcm_dir) / f"{s}.npy" for s in stems]
        missing = [p for p in self.paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} arquivos GLCM .npy ausentes (ex: {missing[0]}). Rode precompute_glcm.py antes."
            )
        self.patch = int(patch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        scene_idx = int(self.rng.integers(0, len(self.paths)))
        arr = np.load(self.paths[scene_idx], mmap_mode="r")
        _, h, w = arr.shape
        p = self.patch
        y0 = int(self.rng.integers(0, h - p + 1))
        x0 = int(self.rng.integers(0, w - p + 1))
        crop = np.array(arr[:, y0 : y0 + p, x0 : x0 + p], dtype=np.float32)

        if self.rng.random() < 0.5:
            crop = crop[:, :, ::-1]
        if self.rng.random() < 0.5:
            crop = crop[:, ::-1, :]
        k = int(self.rng.integers(0, 4))
        if k:
            crop = np.rot90(crop, k, axes=(1, 2))
        return torch.from_numpy(np.ascontiguousarray(crop)).float()


class SegFormerSimMIM(nn.Module):
    """Wrapper SimMIM para o encoder mit_b2 (SegFormer-B2) do segmentation_models_pytorch."""

    def __init__(self, encoder, in_channels=3, mask_patch_size=16, mask_ratio=0.65):
        super().__init__()
        self.encoder = encoder
        self.in_channels = in_channels
        self.mask_patch_size = mask_patch_size
        self.mask_ratio = mask_ratio

        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        nn.init.trunc_normal_(self.mask_token, mean=0.0, std=0.02)

        embed_dim = 128
        self.proj1 = nn.Conv2d(64, embed_dim, kernel_size=1)
        self.proj2 = nn.Conv2d(128, embed_dim, kernel_size=1)
        self.proj3 = nn.Conv2d(320, embed_dim, kernel_size=1)
        self.proj4 = nn.Conv2d(512, embed_dim, kernel_size=1)

        self.head = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, in_channels * (4 * 4), kernel_size=1),
            nn.PixelShuffle(4),
        )

    def generate_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Gera máscara binária em blocos de 16x16 com 65% dos patches mascarados (1 = mascarado)."""
        b, _, h, w = x.shape
        p = self.mask_patch_size
        gh, gw = h // p, w // p
        num_patches = gh * gw
        num_mask = int(round(num_patches * self.mask_ratio))

        noise = torch.rand(b, num_patches, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        mask_flat = torch.zeros(b, num_patches, device=x.device, dtype=torch.float32)
        mask_flat.scatter_(1, ids_shuffle[:, :num_mask], 1.0)

        mask_grid = mask_flat.view(b, 1, gh, gw)
        mask_pixel = mask_grid.repeat_interleave(p, dim=2).repeat_interleave(p, dim=3)
        return mask_pixel

    def forward(self, x: torch.Tensor):
        mask = self.generate_mask(x)
        x_masked = x * (1.0 - mask) + self.mask_token * mask

        feats = self.encoder(x_masked)
        c1, c2, c3, c4 = feats[-4], feats[-3], feats[-2], feats[-1]
        target_size = c1.shape[-2:]

        p1 = self.proj1(c1)
        p2 = F.interpolate(self.proj2(c2), size=target_size, mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.proj3(c3), size=target_size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.proj4(c4), size=target_size, mode="bilinear", align_corners=False)

        fused = torch.cat([p1, p2, p3, p4], dim=1)
        rec = self.head(fused)

        l1_map = (rec - x).abs()
        mask_expanded = mask.expand_as(l1_map)
        loss = (l1_map * mask_expanded).sum() / mask_expanded.sum().clamp_min(1.0)
        return loss, rec, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ssl_v3.yaml")
    ap.add_argument("--glcm-dir", default=None, help="Diretório com .npy do GLCM (padrão: data/processed_glcm)")
    ap.add_argument("--unlab-dir", default=None, help="Diretório com patches não rotulados (padrão: data/br_unlabeled)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples-per-epoch", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--mask-patch", type=int, default=16)
    ap.add_argument("--mask-ratio", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/pretrained/segformer_b2_mim.pth")
    args = ap.parse_args()

    cfg = load_config(args.config)
    glcm_dir = Path(
        args.glcm_dir
        or os.environ.get("OIL_SPILL_GLCM_DIR")
        or cfg.get("paths", {}).get("glcm_root", DEFAULT_GLCM_DIR)
    )
    unlab_dir = Path(
        args.unlab_dir
        or cfg.get("paths", {}).get("br_unlabeled_root", DEFAULT_UNLAB_DIR)
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger("simmim_b2", out_path.parent / "simmim_pretrain.log")

    seed_everything(args.seed)
    device = get_device()

    pairs = discover_pairs(cfg["paths"]["sar_root"])
    train_pairs, val_pairs = split_by_image(pairs, cfg["data"]["val_fraction"], seed=42)
    fp = split_fingerprint_crossplatform(val_pairs)
    if fp != "814b38785946":
        raise RuntimeError(f"Fingerprint de validação inválido: {fp}")

    train_stems = sorted({Path(p[0]).stem for p in train_pairs})
    val_stems = {Path(p[0]).stem for p in val_pairs}
    unlab_stems = sorted({Path(p).stem for p in list_tifs(unlab_dir)})

    assert not (set(train_stems) & val_stems), "Vazamento detectado entre treino e validação!"
    assert not (set(unlab_stems) & val_stems), "Vazamento detectado entre unlabeled e validação!"

    all_stems = train_stems + unlab_stems
    logger.info(
        "SimMIM Pool | unlabeled=%d + train_unlabeled=%d = %d cenas | val=%d (fingerprint %s excluido)",
        len(unlab_stems), len(train_stems), len(all_stems), len(val_stems), fp,
    )

    ds = SimMIMGLCMDataset(
        all_stems,
        glcm_dir=glcm_dir,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    cfg["model"]["encoder"] = "mit_b2"
    cfg["model"]["decoder"] = "deeplabv3plus"
    cfg["model"]["in_channels"] = 3
    base_seg = build_model(cfg).to(device)

    simmim = SegFormerSimMIM(
        encoder=base_seg.net.encoder,
        in_channels=3,
        mask_patch_size=args.mask_patch,
        mask_ratio=args.mask_ratio,
    ).to(device)

    total_steps = args.epochs * len(loader)
    opt = torch.optim.AdamW(simmim.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    logger.info(
        "SimMIM Config | patch=%dx%d | mask_patch=%dx%d | mask_ratio=%.2f | epochs=%d | steps/epoch=%d | total_steps=%d",
        args.patch_size, args.patch_size, args.mask_patch, args.mask_patch,
        args.mask_ratio, args.epochs, len(loader), total_steps,
    )

    history = []
    best_loss = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        simmim.train()
        meter = AverageMeter()
        t_ep = time.perf_counter()

        for x in loader:
            x = x.to(device, non_blocking=True)
            loss, _, _ = simmim(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(simmim.parameters(), 1.0)
            opt.step()
            sched.step()
            meter.update(loss.item(), x.size(0))

        dt_ep = time.perf_counter() - t_ep
        history.append({"epoch": epoch, "l1_masked_loss": meter.avg, "time_s": round(dt_ep, 2)})
        logger.info(
            "SimMIM epoch %02d/%02d | L1_masked %.4f | lr %.6f | %.1fs",
            epoch, args.epochs, meter.avg, opt.param_groups[0]["lr"], dt_ep,
        )

        if meter.avg < best_loss:
            best_loss = meter.avg

        if epoch % 5 == 0 or epoch == args.epochs:
            ckpt_payload = {
                "encoder_state_dict": simmim.encoder.state_dict(),
                "epoch": epoch,
                "l1_masked_loss": meter.avg,
                "best_l1_masked_loss": best_loss,
                "in_channels": 3,
                "channels": ["VV", "Homogeneity", "Variance"],
                "mask_patch_size": args.mask_patch,
                "mask_ratio": args.mask_ratio,
                "pool_scenes": len(all_stems),
                "history": history,
            }
            torch.save(ckpt_payload, out_path)
            if epoch % 5 == 0:
                torch.save(ckpt_payload, out_path.parent / f"segformer_b2_mim_ep{epoch:02d}.pth")

    root_copy = Path("segformer_b2_mim.pth")
    torch.save(torch.load(out_path, map_location="cpu", weights_only=False), root_copy)
    save_json({"history": history, "best_loss": best_loss}, out_path.parent / "simmim_metrics.json")

    total_min = (time.perf_counter() - t_start) / 60.0
    logger.info(
        "SimMIM concluído em %.1f min | L1 inicial=%.4f -> final=%.4f (melhor=%.4f) | salvo em %s e %s",
        total_min, history[0]["l1_masked_loss"], history[-1]["l1_masked_loss"],
        best_loss, out_path, root_copy,
    )


if __name__ == "__main__":
    main()
