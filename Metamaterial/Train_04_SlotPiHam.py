"""
Training script for the SlotPi-Hamiltonian model (V2.0 — ConvAttention decoder).

Architecture:
  D4InputProjection ──┬── (direct features)
                      └── HamiltonianModule → (dQ, dP)
  concat(feat, dQ_2d, dP_2d) → 1x1 fuse → [ConvAttentionBlock x N] → CNN head → stress

Each ConvAttentionBlock interleaves local Conv3x3 with global Eidetic
Attention (on pooled tokens), fused additively—no 1D flattening, no
positional embeddings.  Hamilton's equations dQ=dH/dP, dP=-dH/dQ are
computed via autograd every forward step.
"""

import os
import sys
import json
import tarfile
import random
import numpy as np
try:
    if not hasattr(np.ndarray, 'tostring'):
        np.ndarray.tostring = np.ndarray.tobytes
except Exception:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.d4cnn import D4InputProjection
from models.hamiltonian_slotpi import HamiltonianModule
from models.conv_attention import ConvAttentionBlock


def setup_logging(log_dir):
    log_file = os.path.join(log_dir, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def _d4_augment(img, gt):
    """Apply random D4 group augmentation (rotation + flip) to image and GT jointly."""
    k = random.randint(0, 3)
    if random.random() > 0.5:
        img = img.flip(-1)
        gt = gt.flip(-1)
    if k > 0:
        img = img.rot90(k, [-2, -1])
        gt = gt.rot90(k, [-2, -1])
    return img, gt


class StressDataset(Dataset):
    def __init__(self, image_dir, gt_dir, transform=None, img_size=(64, 64),
                 augment=False):
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.img_size = img_size
        self.augment = augment

        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
        self.gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.png')])

        assert len(self.image_files) == len(self.gt_files), \
            f"Number of images ({len(self.image_files)}) != number of GT files ({len(self.gt_files)})"

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(img_size, interpolation=Image.BILINEAR),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform

        logging.info(f"Dataset loaded: {len(self.image_files)} samples (augment={augment})")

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
        except Exception as e:
            logging.warning(f"Error parsing layer from {filename}: {e}. Using default 0.0")
            layer_val = 0.0

        layers = torch.tensor([layer_val], dtype=torch.float32)

        return {
            'image': image,
            'gt': gt,
            'layers': layers,
            'filename': self.image_files[idx]
        }


class StressPredictor(nn.Module):
    """
    D4CNN + SlotPi Hamiltonian branch → fuse → Interleaved ConvAttention decoder.

    The Hamiltonian branch runs in parallel with the D4CNN encoder,
    producing (dQ, dP) that are concatenated with D4CNN features
    and processed by stacked ConvAttentionBlocks (local conv + global
    Eidetic Attention) entirely in 2D—no spatial flattening.
    """

    def __init__(self, input_channels=1, output_channels=1,
                 n_layers=3, n_hidden=128, img_size=64, ham_size=8,
                 dropout=0.3, n_head=4):
        super().__init__()
        assert n_hidden % n_head == 0

        self.n_hidden = n_hidden
        self.img_size = img_size
        self.ham_size = ham_size
        d_ham = n_hidden // 2
        self.d_ham = d_ham

        self.input_proj = D4InputProjection(input_channels, n_hidden, kernel_size=3, padding=1)

        self.ham_module = HamiltonianModule(
            in_dim=n_hidden, d_ham=d_ham, n_head=n_head, n_history=8, dropout=dropout,
        )

        self.fuse_proj = nn.Sequential(
            nn.Conv2d(n_hidden + 2 * d_ham, n_hidden, 1),
            nn.GELU(),
        )

        self.layer_embed_mlp = nn.Sequential(
            nn.Linear(1, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, n_hidden),
            nn.Dropout(dropout),
        )

        self.decoder = nn.Sequential(*[
            ConvAttentionBlock(n_hidden, n_head=n_head, attn_size=ham_size,
                               slice_num=16, dropout=dropout)
            for _ in range(n_layers)
        ])

        self.output_head = nn.Sequential(
            nn.Conv2d(n_hidden, n_hidden // 2, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(n_hidden // 2, output_channels, 3, 1, 1),
        )

    def forward(self, x, layers=None, ham_detach=False):
        B, C, H, W = x.shape

        feat = self.input_proj(x)                               # (B, n_hidden, H, W)

        # --- Hamiltonian branch at reduced resolution ---
        feat_small = F.adaptive_avg_pool2d(feat, (self.ham_size, self.ham_size))
        feat_small_seq = feat_small.permute(0, 2, 3, 1).reshape(
            B, self.ham_size * self.ham_size, self.n_hidden)

        dQ_s, dP_s = self.ham_module(feat_small_seq, layers)    # (B, ham_size^2, d_ham)
        if ham_detach:
            dQ_s = dQ_s.detach()
            dP_s = dP_s.detach()

        dQ_2d = dQ_s.reshape(B, self.ham_size, self.ham_size, self.d_ham).permute(0, 3, 1, 2)
        dP_2d = dP_s.reshape(B, self.ham_size, self.ham_size, self.d_ham).permute(0, 3, 1, 2)
        dQ_2d = F.interpolate(dQ_2d, size=(H, W), mode='bilinear', align_corners=False)
        dP_2d = F.interpolate(dP_2d, size=(H, W), mode='bilinear', align_corners=False)

        # --- Fuse in 2D: D4CNN features + Hamiltonian dynamics ---
        fused = torch.cat([feat, dQ_2d, dP_2d], dim=1)         # (B, n_hidden+2*d_ham, H, W)
        fused = self.fuse_proj(fused)                            # (B, n_hidden, H, W)

        if layers is not None:
            layer_feat = self.layer_embed_mlp(layers / 10.0)     # (B, n_hidden)
            fused = fused + layer_feat[:, :, None, None]

        out = self.decoder(fused)                                # (B, n_hidden, H, W)
        out = self.output_head(out)                              # (B, output_channels, H, W)
        return out


def get_nb_trainable_params(model):
    return sum(np.prod(p.size()) for p in model.parameters() if p.requires_grad)


def custom_collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    gts = torch.stack([item['gt'] for item in batch])
    layers = torch.stack([item['layers'] for item in batch])
    filenames = [item['filename'] for item in batch]
    return {'image': images, 'gt': gts, 'layers': layers, 'filename': filenames}


def train_epoch(device, model, train_loader, optimizer, scheduler, criterion,
                ham_detach=False):
    model.train()
    losses = []

    pbar = tqdm(train_loader, desc='Training', leave=False)
    for batch in pbar:
        images = batch['image'].to(device)
        targets = batch['gt'].to(device)
        layers = batch['layers'].to(device)

        optimizer.zero_grad()

        outputs = model(images, layers=layers, ham_detach=ham_detach)
        loss = criterion(outputs, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return np.mean(losses)


@torch.no_grad()
def validate(device, model, val_loader, criterion):
    model.eval()
    losses = []

    pbar = tqdm(val_loader, desc='Validating', leave=False)
    for batch in pbar:
        images = batch['image'].to(device)
        targets = batch['gt'].to(device)
        layers = batch['layers'].to(device)

        outputs = model(images, layers=layers)
        loss = criterion(outputs, targets)
        losses.append(loss.item())
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return np.mean(losses)


def save_model_to_tar(model, model_dir, tar_filename='MM.tar'):
    tar_path = os.path.join(model_dir, tar_filename)
    with tarfile.open(tar_path, 'w') as tar:
        model_pth = os.path.join(model_dir, 'model.pth')
        torch.save(model.state_dict(), model_pth)
        tar.add(model_pth, arcname='model.pth')
        os.remove(model_pth)
    logging.info(f"Model saved to {tar_path}")
    return tar_path


def main():
    data_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'data', 'stress_slices')
    image_dir = os.path.join(data_root, 'image')
    gt_dir = os.path.join(data_root, 'gt')
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Models')
    os.makedirs(models_dir, exist_ok=True)

    logger = setup_logging(models_dir)
    logger.info("=" * 80)
    logger.info("Starting SlotPi-Hamiltonian D4CNN Training (V2.0 — aug+compact)")
    logger.info("=" * 80)

    batch_size = 16
    num_epochs = 200
    learning_rate = 1e-3
    weight_decay = 1e-3
    train_ratio = 0.60
    freeze_ham_epochs = 50

    hparams = {
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'train_ratio': train_ratio,
        'freeze_ham_epochs': freeze_ham_epochs,
        'augmentation': 'D4 (rot+flip)',
    }
    logger.info(f"Hyperparameters: {hparams}")

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    logger.info(f"Loading dataset from {image_dir} and {gt_dir}")
    train_ds = StressDataset(image_dir, gt_dir, augment=True)
    val_ds   = StressDataset(image_dir, gt_dir, augment=False)

    all_indices = list(range(len(train_ds)))
    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(train_ds), generator=gen).tolist()
    n_train = int(len(train_ds) * train_ratio)
    train_indices = sorted(perm[:n_train])
    val_indices   = sorted(perm[n_train:])

    train_subset = torch.utils.data.Subset(train_ds, train_indices)
    val_subset   = torch.utils.data.Subset(val_ds, val_indices)

    logger.info(f"Train set size: {len(train_subset)}, Val set size: {len(val_subset)}")

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=0, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=0, collate_fn=custom_collate_fn)

    logger.info("Creating model")
    model = StressPredictor(
        input_channels=1,
        output_channels=1,
        n_layers=3,
        n_hidden=128,
        ham_size=8,
        dropout=0.3,
        n_head=4,
    ).to(device)

    num_params = get_nb_trainable_params(model)
    logger.info(f"Trainable parameters: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        final_div_factor=1000.0,
    )
    criterion = nn.L1Loss()

    logger.info("Starting training")
    start_time = time.time()

    loss_history = {'train': [], 'val': [], 'epochs': []}
    best_val_loss = float('inf')
    best_state = None

    pbar_epochs = tqdm(range(num_epochs), desc='Epochs', position=0)

    for epoch in pbar_epochs:
        detach_ham = epoch < freeze_ham_epochs
        if epoch == freeze_ham_epochs:
            logger.info(f"Epoch {epoch+1}: enabling Hamiltonian gradients")

        train_loss = train_epoch(device, model, train_loader, optimizer, scheduler,
                                 criterion, ham_detach=detach_ham)
        val_loss = validate(device, model, val_loader, criterion)

        loss_history['epochs'].append(epoch)
        loss_history['train'].append(train_loss)
        loss_history['val'].append(val_loss)

        pbar_epochs.set_postfix({
            'train_loss': f'{train_loss:.4f}',
            'val_loss': f'{val_loss:.4f}'
        })

        log_msg = f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        logger.info(log_msg)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"New best model saved with val_loss: {val_loss:.4f}")

    elapsed_time = time.time() - start_time
    logger.info(f"Training completed in {elapsed_time:.2f} seconds")

    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"Restored best model (val_loss={best_val_loss:.4f})")

    logger.info("Saving model to tar file")
    tar_path = save_model_to_tar(model, models_dir, 'MM_04_SlotPiHam.tar')

    loss_log_path = os.path.join(models_dir, 'training_loss_04_SlotPiHam.json')
    with open(loss_log_path, 'w') as f:
        json.dump(loss_history, f, indent=2)
    logger.info(f"Loss history saved to {loss_log_path}")

    summary = {
        'num_parameters': int(num_params),
        'elapsed_time': elapsed_time,
        'hparams': hparams,
        'final_train_loss': float(loss_history['train'][-1]),
        'final_val_loss': float(loss_history['val'][-1]),
        'best_val_loss': float(best_val_loss),
        'model_path': tar_path,
        'loss_log_path': loss_log_path,
    }
    summary_path = os.path.join(models_dir, 'training_summary_04_SlotPiHam.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Training summary saved to {summary_path}")

    logger.info("=" * 80)
    logger.info("Training completed")
    return model, loss_history


if __name__ == '__main__':
    main()
