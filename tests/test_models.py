import torch
from retinaguard.models import EfficientNetB0Grader, AttentionUNet, RetinaGuardTNet


def test_grading_output_shape():
    model = EfficientNetB0Grader(pretrained=False)
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, 5)


def test_attention_unet_output_shape():
    model = AttentionUNet(base_channels=8)
    assert model(torch.randn(1, 3, 128, 128)).shape == (1, 4, 128, 128)


def test_temporal_head_output_shape():
    model = RetinaGuardTNet(pretrained=False, embed_dim=64, num_heads=4)
    out = model(torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224))
    assert out["progression_logits"].shape == (1, 2)
