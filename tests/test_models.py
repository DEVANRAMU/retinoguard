import numpy as np
import torch
from PIL import Image

from retinaguard.models import EfficientNetB0Grader, AttentionUNet, RetinaGuardTNet
from retinaguard.metrics import grading_metrics
from retinaguard.uncertainty import mc_dropout_predict
from retinaguard.inference import predict_lesion_overlay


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


def test_uncertainty_outputs():
    model = EfficientNetB0Grader(pretrained=False).eval()
    result = mc_dropout_predict(model, torch.randn(2, 3, 224, 224), n_samples=3)
    assert result["probabilities"].shape == (2, 5)
    assert result["mutual_information"].shape == (2,)


def test_grading_metrics_and_calibration():
    probabilities = np.full((5, 5), 0.02, dtype=float)
    for i in range(5):
        probabilities[i, i] = 0.92
    result = grading_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], probabilities)
    assert result["macro_f1"] == 1.0
    assert result["brier_score"] >= 0
    assert "expected_calibration_error" in result


def test_lesion_overlay_preserves_image_size():
    model = AttentionUNet(base_channels=8).eval()
    image = Image.new("RGB", (160, 120), (120, 90, 80))
    overlay = predict_lesion_overlay(model, image, torch.device("cpu"), image_size=128)
    assert overlay.size == image.size
