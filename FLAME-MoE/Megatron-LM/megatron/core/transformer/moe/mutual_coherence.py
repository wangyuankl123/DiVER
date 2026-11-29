# Copyright (c) 2026. All rights reserved.








from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.nn.functional import all_gather as differentiable_all_gather

from megatron.core import parallel_state


def pairwise_coherence(
    proxy_directions: torch.Tensor,
    valid_experts: Optional[torch.Tensor] = None,
    reduction: str = "mean",
    eps: float = 1.0e-6,
) -> torch.Tensor:

    if proxy_directions.dim() != 2:
        raise ValueError("proxy_directions must have shape [num_experts, rank]")
    if reduction not in ("mean", "max"):
        raise ValueError(f"Unsupported coherence reduction: {reduction}")

    num_experts = proxy_directions.shape[0]
    if valid_experts is None:
        valid_experts = torch.ones(num_experts, dtype=torch.bool, device=proxy_directions.device)
    else:
        valid_experts = valid_experts.to(device=proxy_directions.device, dtype=torch.bool)

    normalized = F.normalize(proxy_directions, p=2, dim=-1, eps=eps)
    similarity = torch.abs(normalized @ normalized.transpose(0, 1))
    pair_mask = valid_experts[:, None] & valid_experts[None, :]
    pair_mask &= ~torch.eye(num_experts, dtype=torch.bool, device=similarity.device)

    values = similarity.masked_select(pair_mask)
    if values.numel() == 0:
        return proxy_directions.sum() * 0.0
    if reduction == "max":
        return values.max()
    return values.mean()


class MutualCoherenceRegularizer(nn.Module):


    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        local_expert_indices: Sequence[int],
        loss_coeff: float,
        rank: int = 16,
        beta: float = 0.9,
        reduction: str = "mean",
        centering: str = "none",
        max_samples_per_expert: int = 128,
        basis_update_interval: int = 16,
        layer_number: Optional[int] = None,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.local_expert_indices = tuple(local_expert_indices)
        self.loss_coeff = loss_coeff
        self.rank = min(rank, hidden_size)
        self.beta = beta
        self.reduction = reduction
        self.centering = centering
        self.max_samples_per_expert = max_samples_per_expert
        self.basis_update_interval = basis_update_interval
        self.layer_number = layer_number or 0
        self.eps = eps



        self.register_buffer("history_directions", torch.zeros(num_experts, hidden_size))
        self.register_buffer("history_valid", torch.zeros(num_experts, dtype=torch.bool))
        self.register_buffer("shared_basis", torch.zeros(hidden_size, self.rank))
        self.register_buffer("shared_mean", torch.zeros(hidden_size))
        self.register_buffer("basis_rank", torch.zeros((), dtype=torch.long))
        self.register_buffer("basis_valid", torch.zeros((), dtype=torch.bool))
        self.register_buffer("forward_step", torch.zeros((), dtype=torch.long))

    def _apply(self, fn, recurse: bool = True):

        super()._apply(fn, recurse=recurse)
        for name in ("history_directions", "shared_basis", "shared_mean"):
            buffer = self._buffers[name]
            if buffer is not None:
                self._buffers[name] = buffer.float()
        return self

    def _ep_context(self) -> Tuple[int, Optional[dist.ProcessGroup]]:
        if not dist.is_available() or not dist.is_initialized():
            return 1, None
        group = parallel_state.get_expert_model_parallel_group()
        return dist.get_world_size(group=group), group

    def _sample_expert_outputs(
        self, expert_output: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> List[torch.Tensor]:
        counts = [int(count) for count in tokens_per_expert.detach().cpu().tolist()]
        if len(counts) != len(self.local_expert_indices):
            raise ValueError(
                "tokens_per_expert does not match the number of local experts: "
                f"{len(counts)} != {len(self.local_expert_indices)}"
            )
        if sum(counts) != expert_output.shape[0]:
            raise ValueError(
                "tokens_per_expert does not sum to the expert output length: "
                f"{sum(counts)} != {expert_output.shape[0]}"
            )

        samples = []
        for output in torch.split(expert_output, counts, dim=0):
            sample_count = min(output.shape[0], self.max_samples_per_expert)
            if sample_count == 0:
                samples.append(output)
                continue
            if sample_count == output.shape[0]:
                samples.append(output)
                continue

            indices = torch.linspace(
                0,
                output.shape[0] - 1,
                steps=sample_count,
                device=output.device,
            ).round().long()
            samples.append(output.index_select(0, indices))
        return samples

    def _gather_padded_samples(
        self, samples: Sequence[torch.Tensor], ep_size: int, ep_group: Optional[dist.ProcessGroup]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        reference = samples[0]
        padded = reference.new_zeros(
            len(samples), self.max_samples_per_expert, self.hidden_size
        )
        mask = torch.zeros(
            len(samples), self.max_samples_per_expert, dtype=torch.bool, device=reference.device
        )
        for index, sample in enumerate(samples):
            count = sample.shape[0]
            if count:
                padded[index, :count].copy_(sample.detach())
                mask[index, :count] = True

        if ep_size == 1:
            return padded, mask

        gathered_samples = [torch.empty_like(padded) for _ in range(ep_size)]
        gathered_masks = [torch.empty_like(mask) for _ in range(ep_size)]
        dist.all_gather(gathered_samples, padded, group=ep_group)
        dist.all_gather(gathered_masks, mask, group=ep_group)
        return torch.cat(gathered_samples, dim=0), torch.cat(gathered_masks, dim=0)

    @torch.no_grad()
    def _compute_shared_basis(
        self,
        samples: Sequence[torch.Tensor],
        ep_size: int,
        ep_group: Optional[dist.ProcessGroup],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        padded, mask = self._gather_padded_samples(samples, ep_size, ep_group)
        group_rank = 0 if ep_size == 1 else dist.get_rank(group=ep_group)

        basis = padded.new_zeros(self.hidden_size, self.rank, dtype=torch.float32)
        mean = padded.new_zeros(self.hidden_size, dtype=torch.float32)
        effective_rank = torch.zeros((), dtype=torch.long, device=padded.device)

        if group_rank == 0:
            matrix = padded[mask].float()
            if matrix.shape[0] > 0:
                if self.centering in ("global", "both"):
                    mean.copy_(matrix.mean(dim=0))
                    matrix = matrix - mean

                q = min(self.rank, matrix.shape[0], matrix.shape[1])
                if q > 0:

                    sketch_rank = min(matrix.shape[1], matrix.shape[0], q + 8)
                    generator = torch.Generator(device=matrix.device)
                    generator.manual_seed(
                        1729 + 1009 * self.layer_number + int(self.forward_step.item())
                    )
                    omega = torch.randn(
                        matrix.shape[1],
                        sketch_rank,
                        device=matrix.device,
                        dtype=matrix.dtype,
                        generator=generator,
                    )
                    sketch = matrix.transpose(0, 1) @ (matrix @ omega)
                    sketch, _ = torch.linalg.qr(sketch, mode="reduced")
                    sketch = matrix.transpose(0, 1) @ (matrix @ sketch)
                    q_basis, _ = torch.linalg.qr(sketch, mode="reduced")
                    reduced = matrix @ q_basis
                    _, _, vh = torch.linalg.svd(reduced, full_matrices=False)
                    basis[:, :q].copy_(q_basis @ vh[:q].transpose(0, 1))
                    effective_rank.fill_(q)

        if ep_size > 1:
            dist.broadcast(basis, src=dist.get_global_rank(ep_group, 0), group=ep_group)
            dist.broadcast(mean, src=dist.get_global_rank(ep_group, 0), group=ep_group)
            dist.broadcast(effective_rank, src=dist.get_global_rank(ep_group, 0), group=ep_group)

        q = int(effective_rank.item())
        if q == 0:
            return None, None, 0
        return basis, mean, q

    def _get_shared_basis(
        self,
        samples: Sequence[torch.Tensor],
        ep_size: int,
        ep_group: Optional[dist.ProcessGroup],
        update_state: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        needs_update = not bool(self.basis_valid.item()) or (
            int(self.forward_step.item()) % self.basis_update_interval == 0
        )
        if needs_update:
            basis, mean, effective_rank = self._compute_shared_basis(samples, ep_size, ep_group)
            if basis is None:
                return None, None, 0
            if update_state:
                self.shared_basis.copy_(basis)
                self.shared_mean.copy_(mean)
                self.basis_rank.fill_(effective_rank)
                self.basis_valid.fill_(True)
            return basis, mean, effective_rank

        return self.shared_basis.float(), self.shared_mean.float(), int(self.basis_rank.item())

    def _local_proxy_directions(
        self, samples: Sequence[torch.Tensor], basis: torch.Tensor, mean: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proxies = []
        current_directions = []
        current_valid = []

        for local_index, (global_index, sample) in enumerate(
            zip(self.local_expert_indices, samples)
        ):
            del local_index
            previous_valid = bool(self.history_valid[global_index].item())
            previous = self.history_directions[global_index].to(
                device=basis.device, dtype=torch.float32
            )
            previous_low = F.normalize(previous @ basis, dim=0, eps=self.eps)

            if sample.shape[0] == 0:
                proxy = previous_low if previous_valid else basis.new_zeros(self.rank)
                proxies.append(proxy)
                current_directions.append(previous)
                current_valid.append(previous_valid)
                continue

            projected_input = sample.float()
            if self.centering in ("global", "both"):
                projected_input = projected_input - mean
            projected = projected_input @ basis
            if self.centering in ("expert", "both") and projected.shape[0] > 1:
                projected = projected - projected.mean(dim=0, keepdim=True)

            if projected.shape[0] == 1:
                current = F.normalize(projected[0], dim=0, eps=self.eps)
            else:
                _, _, vh = torch.linalg.svd(projected, full_matrices=False)
                current = F.normalize(vh[0], dim=0, eps=self.eps)

            if previous_valid and torch.dot(current.detach(), previous_low) < 0:
                current = -current
            if previous_valid:
                proxy = F.normalize(
                    self.beta * previous_low + (1.0 - self.beta) * current,
                    dim=0,
                    eps=self.eps,
                )
            else:
                proxy = current

            proxies.append(proxy)
            current_directions.append(proxy @ basis.transpose(0, 1))
            current_valid.append(True)

        return (
            torch.stack(proxies, dim=0),
            torch.stack(current_directions, dim=0),
            torch.tensor(current_valid, dtype=torch.bool, device=basis.device),
        )

    def _gather_global_proxies(
        self,
        local_proxies: torch.Tensor,
        local_valid: torch.Tensor,
        ep_size: int,
        ep_group: Optional[dist.ProcessGroup],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if ep_size == 1:
            return local_proxies, local_valid
        global_proxies = torch.cat(
            tuple(differentiable_all_gather(local_proxies, group=ep_group)), dim=0
        )
        gathered_valid = [torch.empty_like(local_valid) for _ in range(ep_size)]
        dist.all_gather(gathered_valid, local_valid, group=ep_group)
        return global_proxies, torch.cat(gathered_valid, dim=0)

    @torch.no_grad()
    def _update_history(
        self,
        local_directions: torch.Tensor,
        local_valid: torch.Tensor,
        ep_size: int,
        ep_group: Optional[dist.ProcessGroup],
    ) -> None:
        if ep_size == 1:
            global_directions = local_directions.detach()
            global_valid = local_valid
        else:
            gathered_directions = [torch.empty_like(local_directions) for _ in range(ep_size)]
            gathered_valid = [torch.empty_like(local_valid) for _ in range(ep_size)]
            dist.all_gather(gathered_directions, local_directions.detach(), group=ep_group)
            dist.all_gather(gathered_valid, local_valid, group=ep_group)
            global_directions = torch.cat(gathered_directions, dim=0)
            global_valid = torch.cat(gathered_valid, dim=0)

        valid_indices = torch.nonzero(global_valid, as_tuple=False).flatten()
        self.history_directions.index_copy_(
            0,
            valid_indices,
            global_directions.index_select(0, valid_indices).to(self.history_directions.dtype),
        )
        self.history_valid.logical_or_(global_valid)

    def forward(
        self, expert_output: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if expert_output.dim() != 2 or expert_output.shape[1] != self.hidden_size:
            raise ValueError(
                "expert_output must have shape [num_tokens, hidden_size], got "
                f"{tuple(expert_output.shape)}"
            )

        samples = self._sample_expert_outputs(expert_output, tokens_per_expert)
        ep_size, ep_group = self._ep_context()
        update_state = torch.is_grad_enabled()
        basis, mean, effective_rank = self._get_shared_basis(
            samples, ep_size, ep_group, update_state
        )
        if basis is None or mean is None or effective_rank == 0:
            zero = expert_output.sum() * 0.0
            return zero.detach(), zero

        local_proxies, local_directions, local_valid = self._local_proxy_directions(
            samples, basis, mean
        )
        global_proxies, global_valid = self._gather_global_proxies(
            local_proxies, local_valid, ep_size, ep_group
        )
        raw_coherence = pairwise_coherence(
            global_proxies, global_valid, reduction=self.reduction, eps=self.eps
        )



        scaled_loss = raw_coherence * (self.loss_coeff / ep_size)

        if update_state:
            self._update_history(
                local_directions, local_valid, ep_size, ep_group
            )
            self.forward_step.add_(1)

        return raw_coherence, scaled_loss
