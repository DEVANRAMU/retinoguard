import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class RetinaGuardTNet(nn.Module):
    """Project-defined Siamese EfficientNet-B0 + cross-attention progression head.

    Inputs must be two time-point images from the SAME patient. This is a research
    architecture proposal, not a published or clinically validated model.
    """
    def __init__(self, pretrained: bool = True, embed_dim: int = 256, num_heads: int = 8, dropout: float = 0.3):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        encoder = efficientnet_b0(weights=weights)
        self.encoder = encoder.features
        self.project = nn.Conv2d(1280, embed_dim, 1)
        self.cross_attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, 2)
        )

    def forward(self, baseline: torch.Tensor, followup: torch.Tensor):
        f0 = self.project(self.encoder(baseline)).flatten(2).transpose(1, 2)
        f1 = self.project(self.encoder(followup)).flatten(2).transpose(1, 2)
        attended, weights = self.cross_attention(f0, f1, f1, need_weights=True)
        attended = self.norm(attended + f0)
        p0, p1, pa = f0.mean(1), f1.mean(1), attended.mean(1)
        fused = torch.cat([p0, p1, pa, torch.abs(p1 - p0)], dim=1)
        return {"progression_logits": self.head(fused), "attention": weights}
