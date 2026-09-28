
import torch
from torch import nn


class StockDirectionModel(nn.Module):

    def __init__(self, input_size: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        # Returns a raw logit, not a probability.
        return self.network(x).squeeze(-1)
