import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

class MutualCoherenceLoss(nn.Module):

    def __init__(
        self,
        aux_loss_coef: float = 1,
        reduction: str = "mean",
        num_expert: int = 8,
    ):
        super().__init__()
        assert reduction in ["max", "mean"]
        self.aux_loss_coef = aux_loss_coef
        self.reduction = reduction

        assert num_expert > 0
        self.num_expert = num_expert

    def forward(self, expert_proxy_embeddings) -> torch.Tensor:
        assert expert_proxy_embeddings.dim() == 2

        N_expert, Dim = expert_proxy_embeddings.shape

        E_norm = F.normalize(expert_proxy_embeddings, p=2, dim=-1)

        sim = torch.mm(E_norm, E_norm.t())

        mask = torch.eye(N_expert, device=expert_proxy_embeddings.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, 0.0)
        abs_sim = sim.abs()

        mu = 0
        if self.reduction == "max":
            mu = abs_sim.max()
        elif self.reduction == "mean":
            mu = abs_sim.sum() / (N_expert * (N_expert - 1))

        total_mu = mu if mu else torch.tensor(0.0, device=expert_proxy_embeddings.device)

        return self.aux_loss_coef * total_mu