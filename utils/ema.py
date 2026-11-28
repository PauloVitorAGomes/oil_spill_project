import copy

import torch


class ModelEMA:
    """Média móvel exponencial dos pesos — o 'teacher' do Mean Teacher."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for pt, ps in zip(self.module.parameters(), model.parameters()):
            pt.mul_(d).add_(ps, alpha=1.0 - d)
        for bt, bs in zip(self.module.buffers(), model.buffers()):
            bt.copy_(bs)