import torch
import torch.nn as nn
from .encoder import FoldVisionEncoder

class FoldVisionPredictor(nn.Module):
    def __init__(self, encoder: FoldVisionEncoder, hidden_dim: int = 256, output_dim: int = 1):
        super().__init__()
        self.encoder = encoder

        self.fc = nn.Sequential(
            nn.Linear(1024, hidden_dim, bias=True),
            nn.GroupNorm(16, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)          # (B,1024)
        y = self.fc(z)               # (B,1)
        return y.squeeze(-1)         # (B,)
