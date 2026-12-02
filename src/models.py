import torch
import torch.nn.functional as F
from torch import nn

from transformers import AutoModel

class Tower(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hf_model_name = config['hf_model_name']
        self.bert = AutoModel.from_pretrained(hf_model_name)

    def forward(
        self,
        input_ids,
        attention_mask,
    ):
        return self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        model_config: dict,
    ):
        super().__init__()
        
        self.query_tower = Tower(model_config['query_tower'])
        self.product_tower = Tower(model_config['product_tower'])

        self.pooling = model_config['pooling_strategy']
        if self.pooling not in ('mean', 'cls'):
            raise ValueError(f"Unsupported pooling strategy: {self.pooling!r}. Use 'mean' or 'cls'.")

    def _pooling(
        self,
        tensor: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.pooling == 'mean':
            mask = attention_mask.unsqueeze(-1)
            count = mask.sum(dim=1).clamp(min=1)
            value = (tensor * mask).sum(dim=1)
            return value / count

        return tensor[:, 0]

    def forward(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        product_input_ids: torch.Tensor,
        product_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_output = self.query_tower(query_input_ids, query_attention_mask)
        product_output = self.product_tower(product_input_ids, product_attention_mask)

        query_emb = self._pooling(
            query_output.last_hidden_state,
            query_attention_mask,
        )
        product_emb = self._pooling(
            product_output.last_hidden_state,
            product_attention_mask,
        )

        query_norm = F.normalize(query_emb, dim=-1)
        product_norm = F.normalize(product_emb, dim=-1)

        return (query_norm * product_norm).sum(
            dim=-1,
            keepdim=True,
        )
