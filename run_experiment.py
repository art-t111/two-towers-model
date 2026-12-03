import torch
from torch import nn

from torch.utils.data import DataLoader
from torch.utils.data import Sampler






QueryBatchSampler







similarities = model(
    query_input_ids,
    query_attention_mask,
    product_input_ids,
    product_attention_mask,
)

_, query_flags = torch.unique(
    query_input_ids,
    dim=0,
    return_inverse=True,
)

loss_input = torch.cat(
    (query_flags.unsqueeze(1).float(), similarities),
    dim=1,
)

loss = criterion(loss_input, labels)
loss.backward()
optimizer.step()