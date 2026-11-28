"""
Unified metrics library — image-level and physics-level evaluation.

All metric functions operate on 2D numpy arrays (H, W) with values in [0, 1].
"""

import numpy as np
import torch
import torch.nn.functional as F
from collections import OrderedDict

try:
    from skimage.metrics import structural_similarity as _ssim
    from skimage.metrics import peak_signal_noise_ratio as _psnr
except ImportError:
    _ssim = None
    _psnr = None

# ---------------------------------------------------------------------------
# Laplacian kernel (shared)
# ---------------------------------------------------------------------------
_LAP_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def _laplacian(arr):
    """Apply 3x3 Laplacian via torch conv2d and return result as numpy."""
    t = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0)
    k = torch.tensor(_LAP_KERNEL).reshape(1, 1, 3, 3)
    return F.conv2d(t, k, padding=1).squeeze().numpy()


# ===== Image-level metrics =================================================

def mse(gt, pred):
    return float(np.mean((gt - pred) ** 2))


def mae(gt, pred):
    return float(np.mean(np.abs(gt - pred)))


def rmse(gt, pred):
    return float(np.sqrt(np.mean((gt - pred) ** 2)))


def relative_l2(gt, pred):
    denom = np.linalg.norm(gt.ravel())
    if denom < 1e-8:
        denom = 1e-8
    return float(np.linalg.norm((gt - pred).ravel()) / denom)


def r2_score(gt, pred):
    gf = gt.ravel()
    pf = pred.ravel()
    ss_res = np.sum((gf - pf) ** 2)
    ss_tot = np.sum((gf - gf.mean()) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def ssim_score(gt, pred):
    if _ssim is None:
        return float('nan')
    try:
        return float(_ssim(gt, pred, data_range=1.0))
    except Exception:
        return float('nan')


def psnr_score(gt, pred):
    if _psnr is None:
        return float('nan')
    try:
        return float(_psnr(gt, pred, data_range=1.0))
    except Exception:
        return float('nan')


def peak_error(gt, pred):
    gmax = max(np.max(np.abs(gt.ravel())), 1e-8)
    return float(np.abs(np.max(pred) - np.max(gt)) / gmax)


def error_percentiles(gt, pred):
    err = np.abs(gt - pred).ravel()
    return {
        'P50': float(np.percentile(err, 50)),
        'P90': float(np.percentile(err, 90)),
        'P95': float(np.percentile(err, 95)),
        'P99': float(np.percentile(err, 99)),
    }


# ===== Physics-level metrics ===============================================

def stress_equilibrium(pred, mask=None):
    """RMS of Laplacian(pred) — proxy for div(sigma) ~ 0.
    If mask is provided, compute only on masked pixels."""
    lap = _laplacian(pred)
    if mask is not None:
        lap = lap[mask]
    return float(np.sqrt(np.mean(lap ** 2)))


def spatial_smoothness(pred, material_mask):
    """Laplacian magnitude in material regions only."""
    lap = _laplacian(pred)
    return float(np.sqrt(np.mean(lap[material_mask] ** 2)))


def gradient_field_rmse(gt, pred):
    """RMSE between finite-difference gradients of gt and pred.
    Returns total, x-component, and y-component."""
    gx_g, gy_g = np.diff(gt, axis=1), np.diff(gt, axis=0)
    gx_p, gy_p = np.diff(pred, axis=1), np.diff(pred, axis=0)
    rmse_x = float(np.sqrt(np.mean((gx_g - gx_p) ** 2)))
    rmse_y = float(np.sqrt(np.mean((gy_g - gy_p) ** 2)))
    rmse_total = float(np.sqrt(0.5 * (rmse_x ** 2 + rmse_y ** 2)))
    return rmse_total, rmse_x, rmse_y


def boundary_error(gt, pred, input_image, threshold=0.15):
    """MAE and RMSE at material-void boundary pixels.
    Boundary detected via Sobel edge magnitude on input image."""
    from scipy.ndimage import sobel
    sx = sobel(input_image, axis=1)
    sy = sobel(input_image, axis=0)
    edge_mag = np.sqrt(sx ** 2 + sy ** 2)
    edge_mag = edge_mag / max(edge_mag.max(), 1e-8)
    boundary_mask = edge_mag > threshold
    if boundary_mask.sum() < 5:
        return float('nan'), float('nan')
    diff = np.abs(gt - pred)
    b_mae = float(np.mean(diff[boundary_mask]))
    b_rmse = float(np.sqrt(np.mean(diff[boundary_mask] ** 2)))
    return b_mae, b_rmse


def strain_energy_error(gt, pred):
    """Relative error of approximate strain energy density: 0.5 * sigma^2."""
    se_gt = 0.5 * np.sum(gt ** 2)
    se_pred = 0.5 * np.sum(pred ** 2)
    denom = max(se_gt, 1e-12)
    return float(np.abs(se_pred - se_gt) / denom)


# ===== Masked metrics (for rotation evaluation) ============================

METRIC_NAMES = ['MAE', 'RMSE', 'Rel.L2', 'R2', 'SSIM', 'PSNR',
                'Phys.Res.', 'Grad.RMSE', 'Peak.Err.',
                'Boundary.MAE', 'Boundary.RMSE', 'Strain.Energy.Err.']
METRIC_DIRS = ['down', 'down', 'down', 'up', 'up', 'up',
               'down', 'down', 'down',
               'down', 'down', 'down']

ROT_METRIC_NAMES = ['MAE', 'RMSE', 'Rel.L2', 'R2',
                    'Phys.Res.', 'Grad.RMSE', 'Peak.Err.']


def compute_all_metrics(gt, pred, input_image=None):
    """Compute the full metric suite on 2D arrays.

    Args:
        gt: (H, W) ground truth array in [0, 1]
        pred: (H, W) prediction array in [0, 1]
        input_image: (H, W) input image, needed for boundary metrics

    Returns:
        OrderedDict of metric_name -> value
    """
    res = OrderedDict()

    # Image-level
    res['MAE'] = mae(gt, pred)
    res['RMSE'] = rmse(gt, pred)
    res['Rel.L2'] = relative_l2(gt, pred)
    res['R2'] = r2_score(gt, pred)
    res['SSIM'] = ssim_score(gt, pred)
    res['PSNR'] = psnr_score(gt, pred)

    # Physics-level
    res['Phys.Res.'] = stress_equilibrium(pred)
    grad_total, _, _ = gradient_field_rmse(gt, pred)
    res['Grad.RMSE'] = grad_total
    res['Peak.Err.'] = peak_error(gt, pred)

    # Boundary and strain energy (require input_image)
    if input_image is not None:
        b_mae, b_rmse = boundary_error(gt, pred, input_image)
        res['Boundary.MAE'] = b_mae
        res['Boundary.RMSE'] = b_rmse
    else:
        res['Boundary.MAE'] = float('nan')
        res['Boundary.RMSE'] = float('nan')

    res['Strain.Energy.Err.'] = strain_energy_error(gt, pred)

    # Error distribution
    pctls = error_percentiles(gt, pred)
    for k, v in pctls.items():
        res[k] = v

    return res


def compute_masked_metrics(gt, pred, mask):
    """Compute rotation-compatible metrics on masked region (no SSIM/PSNR)."""
    gm, pm = gt[mask], pred[mask]
    res = OrderedDict()
    res['MAE'] = float(np.mean(np.abs(gm - pm)))
    res['RMSE'] = float(np.sqrt(np.mean((gm - pm) ** 2)))
    d = max(np.linalg.norm(gm), 1e-8)
    res['Rel.L2'] = float(np.linalg.norm(gm - pm) / d)
    ss_t = np.sum((gm - gm.mean()) ** 2)
    res['R2'] = float(1.0 - np.sum((gm - pm) ** 2) / max(ss_t, 1e-12))

    # Physics on full pred, then mask
    lap = _laplacian(pred)
    res['Phys.Res.'] = float(np.sqrt(np.mean(lap[mask] ** 2)))

    gx_g, gy_g = np.diff(gt, axis=1), np.diff(gt, axis=0)
    gx_p, gy_p = np.diff(pred, axis=1), np.diff(pred, axis=0)
    mx = mask[:, :-1] & mask[:, 1:]
    my = mask[:-1, :] & mask[1:, :]
    gx_err = np.mean((gx_g[mx] - gx_p[mx]) ** 2) if mx.sum() > 0 else 0
    gy_err = np.mean((gy_g[my] - gy_p[my]) ** 2) if my.sum() > 0 else 0
    res['Grad.RMSE'] = float(np.sqrt(0.5 * (gx_err + gy_err)))

    gmax = max(np.max(np.abs(gm)), 1e-8)
    res['Peak.Err.'] = float(np.abs(np.max(pm) - np.max(gm)) / gmax)
    return res
