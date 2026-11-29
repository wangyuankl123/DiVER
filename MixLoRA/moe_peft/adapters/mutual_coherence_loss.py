import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

class MutualCoherenceLoss(nn.Module):
    def __init__(
        self,
        device,
        aux_loss_coef: float = 1,
        num_expert: int = 8,
    ):
        super().__init__()
        self.aux_loss_coef = aux_loss_coef
        self.device = device

        assert num_expert > 0
        self.num_expert = num_expert

    def forward(self, expert_embeddings_list) -> torch.Tensor:
        total_mu = []

        for ilayer in range(len(expert_embeddings_list)):
            curr_layer_expert_embeddings = expert_embeddings_list[ilayer]

            assert curr_layer_expert_embeddings.dim() == 2

            N_expert, Dim = curr_layer_expert_embeddings.shape

            
            E_norm = F.normalize(curr_layer_expert_embeddings, p=2, dim=-1)

            
            sim = torch.mm(E_norm, E_norm.t())

            
            mask = torch.eye(N_expert, device=curr_layer_expert_embeddings.device, dtype=torch.bool)
            sim = sim.masked_fill(mask, 0.0)
            abs_sim = sim.abs()

            
            mu = abs_sim.sum() / (N_expert * (N_expert - 1))
            total_mu.append(mu)

        total_mu = torch.stack(total_mu).sum() if total_mu else torch.tensor(0.0, device=self.device)

        return self.aux_loss_coef * total_mu