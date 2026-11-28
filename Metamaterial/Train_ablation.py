"""
Parameterized ablation training script for V2.0 SlotPi-Ham model.

Usage:
  python Train_ablation.py --name full_v2
  python Train_ablation.py --no-d4-proj --name no_d4proj
  python Train_ablation.py --no-hamiltonian --name no_ham
  python Train_ablation.py --no-conv-attention --name no_convatt
  python Train_ablation.py --no-d4-augment --name no_d4aug
  python Train_ablation.py --no-layer-embed --name no_layerembed
  python Train_ablation.py --no-freeze-ham --name no_freezeham
"""

import os
import sys
import json
import argparse
import tarfile
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import logging
import time

try:
    if not hasattr(np.ndarray, 'tostring'):
        np.ndarray.tostring = np.ndarray.tobytes
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.d4cnn import D4InputProjection
from models.hamiltonian_slotpi import HamiltonianModule
from models.conv_attention import ConvAttentionBlock
from evaluation.dataset import StressDataset, custom_collate_fn, get_train_val_split


# ===== Plain conv block (replaces ConvAttentionBlock in ablation) =====

class PlainConvBlock(nn.Module):
    """Double Conv3x3 + BN + GELU with residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1), nn.BatchNorm2d(dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1), nn.BatchNorm2d(dim))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv(x))


# ===== Ablation model =====

class AblationStressPredictor(nn.Module):
    """
    V2.0 model with configurable component ablation.

    Args:
        use_d4_proj:        Use D4InputProjection (True) or standard Conv (False)
        use_hamiltonian:    Include HamiltonianModule branch (True/False)
        use_conv_attention: Use ConvAttentionBlock (True) or PlainConvBlock (False)
        use_layer_embed:    Include layer embedding MLP (True/False)
    """

    def __init__(self, input_channels=1, output_channels=1,
                 n_layers=3, n_hidden=128, img_size=64, ham_size=8,
                 dropout=0.3, n_head=4,
                 use_d4_proj=True, use_hamiltonian=True,
                 use_conv_attention=True, use_layer_embed=True):
        super().__init__()
        assert n_hidden % n_head == 0

        self.n_hidden = n_hidden
        self.img_size = img_size
        self.ham_size = ham_size
        self.use_hamiltonian = use_hamiltonian
        self.use_layer_embed = use_layer_embed
        d_ham = n_hidden // 2
        self.d_ham = d_ham

        # --- Input projection ---
        if use_d4_proj:
            self.input_proj = D4InputProjection(input_channels, n_hidden, kernel_size=3, padding=1)
        else:
            self.input_proj = nn.Sequential(
                nn.Conv2d(input_channels, n_hidden, 3, 1, 1),
                nn.BatchNorm2d(n_hidden),
                nn.ReLU(inplace=True))

        # --- Hamiltonian branch ---
        if use_hamiltonian:
            self.ham_module = HamiltonianModule(
                in_dim=n_hidden, d_ham=d_ham, n_head=n_head,
                n_history=8, dropout=dropout)
            fuse_in_dim = n_hidden + 2 * d_ham
        else:
            self.ham_module = None
            fuse_in_dim = n_hidden

        self.fuse_proj = nn.Sequential(
            nn.Conv2d(fuse_in_dim, n_hidden, 1), nn.GELU())

        # --- Layer embedding ---
        if use_layer_embed:
            self.layer_embed_mlp = nn.Sequential(
                nn.Linear(1, n_hidden), nn.GELU(),
                nn.Linear(n_hidden, n_hidden), nn.Dropout(dropout))
        else:
            self.layer_embed_mlp = None

        # --- Decoder ---
        if use_conv_attention:
            self.decoder = nn.Sequential(*[
                ConvAttentionBlock(n_hidden, n_head=n_head, attn_size=ham_size,
                                   slice_num=16, dropout=dropout)
                for _ in range(n_layers)])
        else:
            self.decoder = nn.Sequential(*[
                PlainConvBlock(n_hidden) for _ in range(n_layers)])

        # --- Output head ---
        self.output_head = nn.Sequential(
            nn.Conv2d(n_hidden, n_hidden // 2, 3, 1, 1), nn.GELU(),
            nn.Conv2d(n_hidden // 2, output_channels, 3, 1, 1))

    def forward(self, x, layers=None, ham_detach=False):
        B, C, H, W = x.shape

        feat = self.input_proj(x)

        if self.use_hamiltonian and self.ham_module is not None:
            feat_small = F.adaptive_avg_pool2d(feat, (self.ham_size, self.ham_size))
            feat_small_seq = feat_small.permute(0, 2, 3, 1).reshape(
                B, self.ham_size * self.ham_size, self.n_hidden)
            dQ_s, dP_s = self.ham_module(feat_small_seq, layers)
            if ham_detach:
                dQ_s, dP_s = dQ_s.detach(), dP_s.detach()
            dQ_2d = dQ_s.reshape(B, self.ham_size, self.ham_size, self.d_ham).permute(0, 3, 1, 2)
            dP_2d = dP_s.reshape(B, self.ham_size, self.ham_size, self.d_ham).permute(0, 3, 1, 2)
            dQ_2d = F.interpolate(dQ_2d, (H, W), mode='bilinear', align_corners=False)
            dP_2d = F.interpolate(dP_2d, (H, W), mode='bilinear', align_corners=False)
            fused = torch.cat([feat, dQ_2d, dP_2d], dim=1)
        else:
            fused = feat

        fused = self.fuse_proj(fused)

        if self.use_layer_embed and self.layer_embed_mlp is not None and layers is not None:
            layer_feat = self.layer_embed_mlp(layers / 10.0)
            fused = fused + layer_feat[:, :, None, None]

        out = self.decoder(fused)
        out = self.output_head(out)
        return out


# ===== Training functions =====

def _d4_augment(img, gt):
    k = random.randint(0, 3)
    if random.random() > 0.5:
        img = img.flip(-1)
        gt = gt.flip(-1)
    if k > 0:
        img = img.rot90(k, [-2, -1])
        gt = gt.rot90(k, [-2, -1])
    return img, gt


def train_epoch(device, model, loader, optimizer, scheduler, criterion,
                ham_detach=False):
    model.train()
    losses = []
    pbar = tqdm(loader, desc='Training', leave=False)
    for batch in pbar:
        images = batch['image'].to(device)
        targets = batch['gt'].to(device)
        layers_t = batch['layers'].to(device)

        optimizer.zero_grad()
        outputs = model(images, layers=layers_t, ham_detach=ham_detach)
        loss = criterion(outputs, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    return np.mean(losses)


@torch.no_grad()
def validate(device, model, loader, criterion):
    model.eval()
    losses = []
    for batch in loader:
        images = batch['image'].to(device)
        targets = batch['gt'].to(device)
        layers_t = batch['layers'].to(device)
        loss = criterion(model(images, layers=layers_t), targets)
        losses.append(loss.item())
    return np.mean(losses)


def save_model_to_tar(model, path, filename):
    tar_path = os.path.join(path, filename)
    pth = os.path.join(path, 'model.pth')
    torch.save(model.state_dict(), pth)
    with tarfile.open(tar_path, 'w') as t:
        t.add(pth, arcname='model.pth')
    os.remove(pth)
    return tar_path


def main():
    parser = argparse.ArgumentParser(description='Ablation training for V2.0')
    parser.add_argument('--name', type=str, required=True,
                        help='Ablation variant name (e.g. no_d4proj, no_ham, full_v2)')
    parser.add_argument('--no-d4-proj', action='store_true',
                        help='Replace D4InputProjection with standard Conv')
    parser.add_argument('--no-hamiltonian', action='store_true',
                        help='Remove Hamiltonian branch entirely')
    parser.add_argument('--no-conv-attention', action='store_true',
                        help='Replace ConvAttentionBlock with PlainConvBlock')
    parser.add_argument('--no-d4-augment', action='store_true',
                        help='Disable D4 data augmentation')
    parser.add_argument('--no-layer-embed', action='store_true',
                        help='Remove layer embedding MLP')
    parser.add_argument('--no-freeze-ham', action='store_true',
                        help='Train Hamiltonian from epoch 0 (no freeze phase)')
    args = parser.parse_args()

    # --- Paths ---
    data_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'data', 'stress_slices')
    image_dir = os.path.join(data_root, 'image')
    gt_dir = os.path.join(data_root, 'gt')
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'Models', 'Ablation')
    os.makedirs(models_dir, exist_ok=True)

    # --- Logging ---
    log_file = os.path.join(models_dir, f'training_{args.name}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        force=True)
    logger = logging.getLogger(__name__)

    # --- Hyperparameters (same as V2.0) ---
    batch_size = 16
    num_epochs = 200
    learning_rate = 1e-3
    weight_decay = 1e-3
    train_ratio = 0.60
    freeze_ham_epochs = 0 if args.no_freeze_ham else 50

    ablation_flags = {
        'use_d4_proj': not args.no_d4_proj,
        'use_hamiltonian': not args.no_hamiltonian,
        'use_conv_attention': not args.no_conv_attention,
        'use_layer_embed': not args.no_layer_embed,
    }

    logger.info("=" * 80)
    logger.info(f"Ablation Training: {args.name}")
    logger.info(f"Flags: {ablation_flags}")
    logger.info(f"D4 augmentation: {not args.no_d4_augment}")
    logger.info(f"Freeze ham epochs: {freeze_ham_epochs}")
    logger.info("=" * 80)

    # --- Seed and device ---
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # --- Data ---
    augment_train = not args.no_d4_augment
    train_ds = StressDataset(image_dir, gt_dir, augment=augment_train)
    val_ds = StressDataset(image_dir, gt_dir, augment=False)
    train_idx, val_idx = get_train_val_split(train_ds, train_ratio, seed=42)

    train_loader = DataLoader(
        Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True,
        num_workers=0, collate_fn=custom_collate_fn)
    val_loader = DataLoader(
        Subset(val_ds, val_idx), batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=custom_collate_fn)

    logger.info(f"Train: {len(train_idx)}, Val: {len(val_idx)}")

    # --- Model ---
    model = AblationStressPredictor(
        input_channels=1, output_channels=1,
        n_layers=3, n_hidden=128, ham_size=8,
        dropout=0.3, n_head=4,
        **ablation_flags
    ).to(device)

    num_params = sum(np.prod(p.size()) for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {num_params:,}")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, epochs=num_epochs,
        steps_per_epoch=len(train_loader), final_div_factor=1000.0)
    criterion = nn.L1Loss()

    # --- Train ---
    logger.info("Starting training")
    start_time = time.time()
    loss_history = {'train': [], 'val': [], 'epochs': []}
    best_val_loss = float('inf')
    best_state = None

    pbar_epochs = tqdm(range(num_epochs), desc='Epochs')
    for epoch in pbar_epochs:
        detach_ham = epoch < freeze_ham_epochs
        if epoch == freeze_ham_epochs and freeze_ham_epochs > 0:
            logger.info(f"Epoch {epoch + 1}: enabling Hamiltonian gradients")

        train_loss = train_epoch(device, model, train_loader, optimizer,
                                 scheduler, criterion, ham_detach=detach_ham)
        val_loss = validate(device, model, val_loader, criterion)

        loss_history['epochs'].append(epoch)
        loss_history['train'].append(float(train_loss))
        loss_history['val'].append(float(val_loss))

        pbar_epochs.set_postfix(train=f'{train_loss:.4f}', val=f'{val_loss:.4f}')
        logger.info(f"Epoch {epoch + 1}/{num_epochs} — "
                     f"Train: {train_loss:.4f}, Val: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"  New best (val_loss={val_loss:.4f})")

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.1f}s")

    # --- Save ---
    if best_state is not None:
        model.load_state_dict(best_state)

    tar_name = f'MM_04_ablation_{args.name}.tar'
    tar_path = save_model_to_tar(model, models_dir, tar_name)
    logger.info(f"Model saved to {tar_path}")

    loss_path = os.path.join(models_dir, f'training_loss_ablation_{args.name}.json')
    with open(loss_path, 'w') as f:
        json.dump(loss_history, f, indent=2)

    summary = {
        'name': args.name,
        'num_parameters': int(num_params),
        'elapsed_time': elapsed,
        'ablation_flags': ablation_flags,
        'd4_augment': augment_train,
        'freeze_ham_epochs': freeze_ham_epochs,
        'final_train_loss': float(loss_history['train'][-1]),
        'final_val_loss': float(loss_history['val'][-1]),
        'best_val_loss': float(best_val_loss),
        'model_path': tar_path,
    }
    summary_path = os.path.join(models_dir, f'training_summary_ablation_{args.name}.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {summary_path}")


if __name__ == '__main__':
    main()
