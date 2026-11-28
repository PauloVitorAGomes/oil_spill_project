"""Custo do SSL por epoca em funcao de T e do numero de epocas."""
import time

import torch

from data import list_tifs
from models import build_model
from utils.common import get_device, load_config

cfg = load_config("config/default.yaml")
dev = get_device()
m = build_model(cfg).to(dev)

patch = int(cfg["data"]["patch_size"])
bs = int(cfg["train"].get("batch_size", 2))
n = len(list_tifs(cfg["paths"]["br_unlabeled_root"]))
batches = max(n // bs, 1)
cin = int(cfg["data"].get("in_channels", len(cfg["data"].get("bands", [1, 2]))))

x = torch.randn(bs, cin, patch, patch, device=dev)
m.eval()
with torch.no_grad():
    m(x)

t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(3):
        m(x)
t_prof = (time.perf_counter() - t0) / 3

m.train()
t0 = time.perf_counter()
for _ in range(2):
    m.zero_grad(set_to_none=True)
    m(x).mean().backward()
t_aluno = (time.perf_counter() - t0) / 2

print(f"canais {cin} | batch {bs} | batches/epoca {batches} | nao rotulados {n}")
print(f"forward do professor: {t_prof:.3f} s | passo do aluno: {t_aluno:.3f} s")
print()
print(f"{'T':>3} {'min/epoca':>10} {'8 ep':>7} {'15 ep':>7} {'30 ep':>7}")
for T in (1, 2, 4, 8, 16):
    por_batch = T * t_prof + 2 * t_aluno
    ep = por_batch * batches / 60
    print(f"{T:>3} {ep:>10.1f} {ep*8/60:>6.1f}h {ep*15/60:>6.1f}h {ep*30/60:>6.1f}h")