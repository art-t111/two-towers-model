import torch
from torch import nn


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        eval_loader:  torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        loss: nn. Module
    ):
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.optimizer = optimizer
        self.loss = loss
        self.model = model
        self.training_args = dict()

    def train(
        self,
        num_epochs: int = 1,
        device = 'cpu',
    ):
        for epoch in range(num_epochs):
            self.model.train()
            for batch in self.train_loader:
                self.optimizer.zero_grad(set_to_none=True)

                similarities = self.model(
                    batch['query_input_ids'].to(device),
                    batch['query_attention_mask'].to(device),
                    batch['product_input_ids'].to(device),
                    batch['product_attention_mask'].to(device),
                )

                query_to_flag: dict[str, int] = {}
                flags = [
                    query_to_flag.setdefault(query, len(query_to_flag))
                    for query in batch['query']
                ]
                query_flags = torch.tensor(
                    flags, dtype=torch.long, device=similarities.device
                )
                loss = self.loss(similarities, batch['labels'], query_flags)
                loss.backward()
                self.optimizer.step()

    def evaluate(
        self,
        similarities: torch.Tensor,
        query_flags: torch.Tensor,
    ):
        metrics_evaluator = MetricsEvaluator()