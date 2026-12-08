import torch
from torch import nn
import torch.nn.functional as F

class ListwiseSoftmaxLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        similarities: torch.Tensor,
        labels: torch.Tensor,
        query_flags: torch.Tensor,
    ) -> torch.Tensor:
        similarities = similarities.reshape(-1)
        query_flags = query_flags.reshape(-1)
        labels = labels.reshape(-1)
        loss = []

        for flag in query_flags.unique():
            mask = query_flags == flag
            query_sims = similarities[mask]
            query_labels = labels[mask]

            if query_labels.sum() == 0:
                continue
            p = query_labels / query_labels.sum()

            log_p_est = F.log_softmax(
                query_sims / self.temperature,
                dim=0,
            )
            
            query_loss = -(p * log_p_est).sum()
            loss.append(query_loss)

        return torch.stack(loss).mean()
