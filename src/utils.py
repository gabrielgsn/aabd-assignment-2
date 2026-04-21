"""
utils.py
--------
Utility functions for the Lego Minifig classification project:
  - Grad-CAM implementation (no extra dependencies)
  - Training-curve plotting
  - Confusion-matrix plotting
  - Prediction-grid plotting
  - Grad-CAM grid plotting
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ============================================================================
# Grad-CAM
# ============================================================================

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
    Networks via Gradient-based Localization", ICCV 2017.

    Parameters
    ----------
    model        : nn.Module — the full classification model.
    target_layer : nn.Module — the convolutional layer to hook into.
                   For ResNet-50, use ``model.layer4[-1]``.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None
        self._register_hooks()

    def _register_hooks(self):
        def _forward_hook(module, inp, out):
            # Save feature maps from the forward pass
            self._activations = out.detach()

        def _backward_hook(module, grad_in, grad_out):
            # Save gradients flowing back through the target layer
            self._gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(_forward_hook)
        self.target_layer.register_full_backward_hook(_backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ):
        """
        Compute the Grad-CAM heat-map for one image.

        Parameters
        ----------
        input_tensor : torch.Tensor of shape (1, C, H, W)
        target_class : int or None — class index to explain.
                       If None, uses the predicted class.

        Returns
        -------
        cam     : np.ndarray of shape (h, w) in [0, 1]
        logits  : raw model output (1 × num_classes)
        pred_cls: int — predicted class index
        """
        self.model.eval()

        # Forward pass
        logits = self.model(input_tensor)
        pred_cls = int(logits.argmax(dim=1).item())
        if target_class is None:
            target_class = pred_cls

        # Backward pass w.r.t. the target class score
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot)

        # Global-average-pool the gradients → channel weights
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)

        # Weighted sum of activation maps + ReLU
        cam = (weights * self._activations).sum(dim=1).squeeze()
        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam = cam.cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam, logits, pred_cls

    def overlay(
        self,
        cam: np.ndarray,
        original_img: Image.Image,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """
        Overlay the heat-map on the original image.

        Parameters
        ----------
        cam          : np.ndarray in [0, 1], shape (h, w)
        original_img : PIL Image (RGB)
        alpha        : blending weight for the heat-map overlay

        Returns
        -------
        np.ndarray in [0, 1], shape (H, W, 3)
        """
        # Upsample CAM to original image resolution
        cam_pil     = Image.fromarray((cam * 255).astype(np.uint8))
        cam_resized = np.array(
            cam_pil.resize(original_img.size, Image.BILINEAR)
        ) / 255.0

        # Apply jet colormap
        heatmap = cm.jet(cam_resized)[:, :, :3]   # (H, W, 3)

        img_array = np.array(original_img) / 255.0
        overlaid  = alpha * heatmap + (1 - alpha) * img_array
        overlaid  = np.clip(overlaid, 0.0, 1.0)

        return overlaid


# ============================================================================
# Training-curve plotting
# ============================================================================

def plot_training_curves(
    history: dict,
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot loss and accuracy curves for train and validation sets.

    Parameters
    ----------
    history   : dict with keys 'train_loss', 'val_loss',
                'train_acc', 'val_acc' (lists of per-epoch values).
    save_path : if given, saves the figure to this path.
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(epochs, history['train_loss'], 'o-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_loss'],   's--', label='Val',   linewidth=2)
    axes[0].set_title('Loss per Epoch', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cross-Entropy Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], 'o-', label='Train', linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in history['val_acc']],   's--', label='Val',   linewidth=2)
    axes[1].set_title('Accuracy per Epoch', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Training History — ResNet-50 Fine-tuning', fontsize=15, fontweight='bold')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves → {save_path}")

    plt.show()


# ============================================================================
# Confusion matrix
# ============================================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Optional[Path] = None,
    figsize=(18, 15),
) -> None:
    """
    Plot and optionally save a normalised confusion matrix.

    Parameters
    ----------
    y_true       : ground-truth labels
    y_pred       : predicted labels
    class_names  : ordered list of class name strings
    save_path    : output PNG path (optional)
    """
    from sklearn.metrics import confusion_matrix

    cm_raw = confusion_matrix(y_true, y_pred)
    cm_norm = cm_raw.astype(float) / cm_raw.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=9)

    # Annotate cells
    thresh = 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            colour = 'white' if val > thresh else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=7, color=colour)

    ax.set_ylabel('True label',      fontsize=12)
    ax.set_xlabel('Predicted label', fontsize=12)
    ax.set_title('Normalised Confusion Matrix — Test Set', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved confusion matrix → {save_path}")

    plt.show()


# ============================================================================
# Prediction examples grid
# ============================================================================

def plot_prediction_examples(
    images_paths: List[str],
    true_labels: List[str],
    pred_labels: List[str],
    confidences: List[float],
    title: str = 'Prediction Examples',
    save_path: Optional[Path] = None,
    n_cols: int = 4,
) -> None:
    """
    Display a grid of images with predicted vs. ground-truth labels.

    Parameters
    ----------
    images_paths : list of absolute image paths
    true_labels  : list of ground-truth class name strings
    pred_labels  : list of predicted class name strings
    confidences  : list of softmax confidence values for the prediction
    title        : figure title
    save_path    : output PNG path (optional)
    n_cols       : number of columns in the grid
    """
    n = len(images_paths)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
    axes = np.array(axes).flatten()

    for i, (path, true, pred, conf) in enumerate(
        zip(images_paths, true_labels, pred_labels, confidences)
    ):
        img = Image.open(path).convert('RGB')
        axes[i].imshow(img)
        correct = (true == pred)
        colour  = 'green' if correct else 'red'
        axes[i].set_title(
            f"GT:   {true}\nPred: {pred}\nConf: {conf:.1%}",
            fontsize=9, color=colour, fontweight='bold'
        )
        axes[i].axis('off')

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved prediction examples → {save_path}")

    plt.show()


# ============================================================================
# Grad-CAM visualisation grid
# ============================================================================

def plot_gradcam_grid(
    gradcam: GradCAM,
    images_paths: List[str],
    true_labels: List[str],
    pred_labels: List[str],
    confidences: List[float],
    val_transform,
    device: torch.device,
    save_path: Optional[Path] = None,
) -> None:
    """
    For each image, plot three panels: original | Grad-CAM heat-map | overlay.

    Parameters
    ----------
    gradcam        : GradCAM instance already attached to the model.
    images_paths   : list of absolute image paths.
    true_labels    : list of ground-truth class names.
    pred_labels    : list of predicted class names.
    confidences    : list of top-1 softmax probabilities.
    val_transform  : val/test transform to preprocess the image tensor.
    device         : torch device.
    save_path      : output PNG path (optional).
    """
    n = len(images_paths)
    n_cols = 3   # original | heatmap | overlay
    fig, axes = plt.subplots(n, n_cols, figsize=(n_cols * 4, n * 4))

    if n == 1:
        axes = axes[np.newaxis, :]   # ensure 2-D

    for row, (path, true, pred, conf) in enumerate(
        zip(images_paths, true_labels, pred_labels, confidences)
    ):
        orig_img = Image.open(path).convert('RGB')

        # Preprocess and run Grad-CAM
        tensor = val_transform(orig_img).unsqueeze(0).to(device)
        cam, _, _ = gradcam.generate(tensor)
        overlay   = gradcam.overlay(cam, orig_img)

        # Apply colourmap to raw CAM for display
        heatmap_img = cm.jet(cam)[:, :, :3]

        correct = (true == pred)
        colour  = 'green' if correct else 'red'
        title   = f"GT: {true} | Pred: {pred} ({conf:.1%})"

        for col, (img_data, subtitle) in enumerate([
            (np.array(orig_img),   'Original'),
            (heatmap_img,          'Grad-CAM'),
            (overlay,              'Overlay'),
        ]):
            axes[row, col].imshow(img_data)
            axes[row, col].set_title(
                f"{subtitle}\n{title}" if col == 1 else subtitle,
                fontsize=9, color=colour if col == 1 else 'black'
            )
            axes[row, col].axis('off')

    fig.suptitle('Grad-CAM Visualisations — ResNet-50 (layer4)', fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved Grad-CAM grid → {save_path}")

    plt.show()
