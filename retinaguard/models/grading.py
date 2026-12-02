import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class EfficientNetB0Grader(nn.Module):
    """Five-grade EfficientNet-B0 classifier.

    Grades: 0 no DR, 1 mild, 2 moderate, 3 severe NPDR, 4 proliferative DR.
    """
    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        if num_classes != 5:
            raise ValueError("RetinaGuard DR grading expects exactly five classes (0..4).")
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(self.dropout(features))
