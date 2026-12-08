import torch

class MetricsEvaluator:
    def __init__(self, metrics_config):
        self.metrics_config = metrics_config

    def compute_metrics(
        self,
        similarities: torch.Tensor,
        query_flag: torch.Tensor,
        labels: torch.Tensor
    ): 
        pass

    def _NDCG(
        self,
        similarities: torch.Tensor,
        query_flag: torch.Tensor,
        labels: torch.Tensor
    ): 
        pass

    def _MRR(
        self,
        similarities: torch.Tensor,
        query_flag: torch.Tensor,
        labels: torch.Tensor
    ): 
        pass