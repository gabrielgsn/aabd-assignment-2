"""
model.py
--------
ResNet-50 model builder for the Lego Minifig classification project.

Strategy
--------
1. Load ResNet-50 pre-trained on ImageNet (IMAGENET1K_V2 weights).
2. Freeze all parameters so only the new head trains initially.
3. Replace the final fully-connected layer with a new linear layer for
   ``num_classes`` outputs.
4. Unfreeze ``layer4`` (the last residual block group) to allow fine-tuning
   of higher-level feature maps while keeping earlier layers frozen.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


def build_resnet50(num_classes: int, device: torch.device) -> nn.Module:
    """
    Construct a fine-tunable ResNet-50 classifier.

    Parameters
    ----------
    num_classes : int
        Number of output classes (21 for top-20 + "Other").
    device : torch.device
        Target device (CPU or CUDA GPU).

    Returns
    -------
    nn.Module
        Model moved to ``device`` with trainable parameters in ``layer4``
        and ``fc`` only.
    """
    # ── Load pretrained backbone ─────────────────────────────────────────────
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    # ── Freeze ALL layers ────────────────────────────────────────────────────
    for param in model.parameters():
        param.requires_grad = False

    # ── Replace classifier head ──────────────────────────────────────────────
    # ResNet-50 fc: Linear(2048, 1000)  →  Linear(2048, num_classes)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    # The newly created fc layer has requires_grad=True by default.

    # ── Unfreeze layer4 for domain-specific fine-tuning ──────────────────────
    # layer4 contains the last residual block group (stride-32 feature maps),
    # which captures the most task-specific features.
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Count trainable vs. total parameters
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"ResNet-50 loaded — "
        f"total params: {total_params:,} | "
        f"trainable params: {trainable_params:,} "
        f"({100 * trainable_params / total_params:.1f}%)"
    )

    return model.to(device)
