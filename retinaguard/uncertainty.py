import torch
from torch import nn


def mc_dropout_predict(model: nn.Module, images: torch.Tensor, n_samples: int = 20):
    """Estimate predictive entropy and mutual information with MC Dropout.

    Uncertainty thresholds must be calibrated on a held-out validation set.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            module.train()
    samples = []
    with torch.inference_mode():
        for _ in range(n_samples):
            samples.append(torch.softmax(model(images), dim=1))
    model.eval()
    probs = torch.stack(samples)
    mean_probs = probs.mean(0)

    def entropy(p):
        p = p.clamp_min(1e-8)
        return -(p * p.log()).sum(dim=-1)

    predictive_entropy = entropy(mean_probs)
    expected_entropy = entropy(probs).mean(0)
    return {
        "probabilities": mean_probs,
        "samples": probs,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": (predictive_entropy - expected_entropy).clamp_min(0),
    }
