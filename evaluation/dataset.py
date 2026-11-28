"""
Shared dataset utilities — single source of truth for data loading.
"""

import os
import random
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image


def _d4_augment(img, gt):
    """Apply random D4 group augmentation (rotation + flip) to image and GT."""
    k = random.randint(0, 3)
    if random.random() > 0.5:
        img = img.flip(-1)
        gt = gt.flip(-1)
    if k > 0:
        img = img.rot90(k, [-2, -1])
        gt = gt.rot90(k, [-2, -1])
    return img, gt


class StressDataset(Dataset):
    """Metamaterial stress-slice dataset (grayscale 64x64 → stress 64x64)."""

    def __init__(self, image_dir, gt_dir, transform=None, img_size=(64, 64),
                 augment=False):
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.augment = augment

        self.image_files = sorted(
            [f for f in os.listdir(image_dir) if f.endswith('.png')])
        self.gt_files = sorted(
            [f for f in os.listdir(gt_dir) if f.endswith('.png')])

        assert len(self.image_files) == len(self.gt_files), \
            f"Mismatch: {len(self.image_files)} images vs {len(self.gt_files)} GT files"

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(img_size, interpolation=Image.BILINEAR),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('L')

        gt_path = os.path.join(self.gt_dir, self.gt_files[idx])
        gt = Image.open(gt_path).convert('L')

        image = self.transform(image)
        gt = self.transform(gt)

        if self.augment:
            image, gt = _d4_augment(image, gt)

        filename = self.image_files[idx]
        try:
            layer_str = filename.split('slice_Z_')[-1].replace('.png', '')
            layer_val = float(layer_str)
        except Exception:
            layer_val = 0.0

        layers = torch.tensor([layer_val], dtype=torch.float32)
        return {
            'image': image, 'gt': gt, 'layers': layers, 'filename': filename
        }


def custom_collate_fn(batch):
    return {
        'image': torch.stack([b['image'] for b in batch]),
        'gt': torch.stack([b['gt'] for b in batch]),
        'layers': torch.stack([b['layers'] for b in batch]),
        'filename': [b['filename'] for b in batch],
    }


def get_train_val_split(dataset, train_ratio=0.60, seed=42):
    """Return (train_indices, val_indices) with deterministic split."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=gen).tolist()
    n_train = int(len(dataset) * train_ratio)
    return sorted(perm[:n_train]), sorted(perm[n_train:])


def get_dataloaders(image_dir, gt_dir, batch_size=16, train_ratio=0.60,
                    seed=42, num_workers=0, augment_train=True):
    """Build train and val DataLoaders from data directories."""
    train_ds = StressDataset(image_dir, gt_dir, augment=augment_train)
    val_ds = StressDataset(image_dir, gt_dir, augment=False)

    train_idx, val_idx = get_train_val_split(train_ds, train_ratio, seed)

    train_loader = DataLoader(
        Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=custom_collate_fn)
    val_loader = DataLoader(
        Subset(val_ds, val_idx), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=custom_collate_fn)

    return train_loader, val_loader, train_idx, val_idx
