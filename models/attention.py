import torch
from torch import Tensor, nn


class AdditiveAttention(nn.Module):
    """Additive attention in Show, Attend, and Tell."""

    def __init__(self, feature_dim: int, hidden_dim: int):
        """Initialize AdditiveAttention.

        Args:
            feature_dim (int): Feature dimension.
            hidden_dim (int): Hidden dimension.
        """
        super().__init__()
        self.feature_projection = nn.Linear(feature_dim, hidden_dim)
        self.hidden_projection = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, features: Tensor, hidden: Tensor) -> Tensor:
        joint = self.feature_projection(features) + self.hidden_projection(hidden).unsqueeze(1)
        weights = self.score(torch.tanh(joint)).softmax(dim=1)
        return (weights * features).sum(dim=1)
