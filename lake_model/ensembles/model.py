"""Weighted combination of the base-model predictions."""

import torch
from torch import nn


class FixedWeightPredictor(nn.Module):
    """Weighted sum of the base-model predictions; the weights [depths, models] are a buffer, not trained."""

    def __init__(self, weights):
        super().__init__()
        self.register_buffer('weights', torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, inputs):
        """inputs [batch, models * depths], grouped by model -> [batch, depths]"""
        depths, models = self.weights.shape
        predictions = inputs.reshape(-1, models, depths)
        return (predictions * self.weights.T.unsqueeze(0)).sum(dim=1)
