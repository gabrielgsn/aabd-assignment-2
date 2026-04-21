"""
train.py
--------
Training and evaluation routines for the Lego Minifig classifier.
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run one full training epoch.

    Parameters
    ----------
    model     : The neural network (in train mode after this call).
    loader    : DataLoader for the training set.
    criterion : Loss function (CrossEntropyLoss).
    optimizer : Parameter update rule.
    device    : Target device.

    Returns
    -------
    (epoch_loss, epoch_accuracy)
    """
    model.train()
    running_loss = 0.0
    correct      = 0
    total        = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted  = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = correct / total
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate the model on a given DataLoader (no gradient computation).

    Parameters
    ----------
    model     : The neural network (eval mode set internally).
    loader    : DataLoader for the val or test set.
    criterion : Loss function.
    device    : Target device.

    Returns
    -------
    (epoch_loss, epoch_accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct      = 0
    total        = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Eval ", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted  = outputs.max(1)
            correct      += predicted.eq(labels).sum().item()
            total        += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = correct / total
    return epoch_loss, epoch_acc


def predict_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
):
    """
    Collect all predictions and ground-truth labels from a DataLoader.

    Returns
    -------
    (all_preds, all_labels, all_probs)
        all_preds  : np.ndarray of predicted class indices
        all_labels : np.ndarray of true class indices
        all_probs  : np.ndarray of shape (N, num_classes) with softmax probs
    """
    import numpy as np
    import torch.nn.functional as F

    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Predict", leave=False):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs   = F.softmax(outputs, dim=1)

            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
    )
