from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.trainer import Trainer


def run_experiment(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    *,
    num_epochs: int = 1,
) -> None:
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        optimizer=optimizer,
        loss=criterion,
    )
    trainer.train(num_epochs=num_epochs)
