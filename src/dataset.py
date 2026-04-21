"""
dataset.py
----------
Custom PyTorch Dataset and transform definitions for the Lego Minifig
classification project.
"""

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

# ImageNet normalisation statistics (mean and std per RGB channel)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Transform factories
# ---------------------------------------------------------------------------

def get_train_transforms() -> transforms.Compose:
    """
    Augmented transforms for the training set.

    Applies spatial and colour augmentations to improve generalisation:
      - RandomResizedCrop  : random scale/aspect-ratio + crop to 224×224
      - RandomHorizontalFlip : 50 % probability flip
      - RandomRotation(15°) : small in-plane rotation
      - ColorJitter         : random brightness, contrast, saturation, hue
      - Normalize           : ImageNet mean/std
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """
    Deterministic transforms for validation and test sets.

    Resize to 256 on the short edge, then take a centred 224×224 crop and
    normalise using ImageNet statistics.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class LegoMinifigDataset(Dataset):
    """
    PyTorch Dataset for the Lego Minifigure image classification task.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns:
          - ``img_full_path`` : absolute path to the image file.
          - ``target``        : integer class label.
    transform : callable, optional
        torchvision transform applied to every PIL image.
    """

    def __init__(self, df, transform=None):
        # Reset index so iloc always works from 0
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row['img_full_path']
        label    = int(row['target'])

        # Load image and convert to RGB (handles greyscale / RGBA images)
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        return image, label
