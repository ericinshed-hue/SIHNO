"""
Baseline model definitions for comparison experiments.

All models share the interface: model(x, layers=layers)
  x:      (B, 1, 64, 64) grayscale input
  layers: (B, 1) Z-layer value
  output: (B, 1, 64, 64) predicted stress
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cblk(ic, oc, stride=1):
    return nn.Sequential(nn.Conv2d(ic, oc, 3, stride, 1), nn.BatchNorm2d(oc), nn.GELU())


# ======================== 1. SimpleCNN (U-Net mini) ========================
class SimpleCNN(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=64):
        super().__init__()
        self.enc1 = _cblk(in_ch + 1, base)
        self.enc2 = _cblk(base, base * 2, stride=2)
        self.enc3 = _cblk(base * 2, base * 4, stride=2)
        self.bot = _cblk(base * 4, base * 4)
        self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.dec3 = _cblk(base * 4, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.dec2 = _cblk(base * 2, base)
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        e1 = self.enc1(torch.cat([x, lc], 1))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bot(e3)
        d3 = self.dec3(torch.cat([self.up3(b), e2], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], 1))
        return self.head(d2)


# ======================== 1b. PurePINN ========================
class PurePINN(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, cond_dim=128, hidden=256,
                 n_mlp=4, img_size=64, n_freq=8):
        super().__init__()
        self.n_freq = n_freq
        coord_dim = 2 + 4 * n_freq

        self.cond_enc = nn.Sequential(
            _cblk(in_ch + 1, 64),
            _cblk(64, 128, stride=2),
            _cblk(128, 256, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, cond_dim),
            nn.GELU(),
        )

        layers = [nn.Linear(coord_dim + cond_dim, hidden), nn.GELU()]
        for _ in range(n_mlp - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, out_ch))
        self.mlp = nn.Sequential(*layers)

        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, img_size),
            torch.linspace(0, 1, img_size), indexing='ij')
        self.register_buffer('grid', torch.stack([gx, gy], dim=-1))

    def _pos_enc(self, coords):
        freqs = (2.0 ** torch.arange(self.n_freq, device=coords.device)) * 3.14159
        proj = coords.unsqueeze(-1) * freqs
        return torch.cat([coords,
                          proj.sin().flatten(-2),
                          proj.cos().flatten(-2)], dim=-1)

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        cond = self.cond_enc(torch.cat([x, lc], 1))

        pe = self._pos_enc(self.grid).reshape(1, H * W, -1).expand(B, -1, -1)
        inp = torch.cat([pe, cond.unsqueeze(1).expand(-1, H * W, -1)], -1)
        out = self.mlp(inp)
        return out.permute(0, 2, 1).reshape(B, -1, H, W)


# ======================== 1c. PurePINN2 (Navier-Cauchy) ========================
class PurePINN2(nn.Module):
    """Elasticity-aware PINN with Navier-Cauchy physics residual.

    The network outputs a 2-channel displacement field u = (u_x, u_y).
    The prediction that is compared against the GT stress map is the
    von-Mises stress derived analytically from u via the linear-elastic
    plane-stress constitutive law:

        eps_xx = d u_x / d x,      eps_yy = d u_y / d y
        eps_xy = 0.5 (d u_x / d y + d u_y / d x)
        sig_xx = E/(1-nu^2) * (eps_xx + nu eps_yy)
        sig_yy = E/(1-nu^2) * (eps_yy + nu eps_xx)
        sig_xy = E/(1+nu) * eps_xy
        sig_vm = sqrt(sig_xx^2 - sig_xx sig_yy + sig_yy^2 + 3 sig_xy^2)

    The physics residual (exposed via `physics_loss`) is the homogeneous
    Navier-Cauchy equation

        mu * Laplace(u) + (lambda + mu) * grad(div(u)) = 0 .

    All spatial derivatives are evaluated with centered finite-difference
    kernels using replication padding (approximate traction-free BC).
    """

    def __init__(self, in_ch=1, cond_dim=128, hidden=256, n_mlp=4,
                 img_size=64, n_freq=8, E=1.0, nu=0.3):
        super().__init__()
        self.n_freq = n_freq
        self.E, self.nu = float(E), float(nu)
        coord_dim = 2 + 4 * n_freq

        self.cond_enc = nn.Sequential(
            _cblk(in_ch + 1, 64),
            _cblk(64, 128, stride=2),
            _cblk(128, 256, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, cond_dim),
            nn.GELU(),
        )

        layers = [nn.Linear(coord_dim + cond_dim, hidden), nn.GELU()]
        for _ in range(n_mlp - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, 2))  # (u_x, u_y)
        self.mlp = nn.Sequential(*layers)

        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, img_size),
            torch.linspace(0, 1, img_size), indexing='ij')
        self.register_buffer('grid', torch.stack([gx, gy], dim=-1))

        kx = torch.tensor([[0., 0., 0.],
                           [-0.5, 0., 0.5],
                           [0., 0., 0.]], dtype=torch.float32)
        ky = torch.tensor([[0., -0.5, 0.],
                           [0.,   0., 0.],
                           [0.,  0.5, 0.]], dtype=torch.float32)
        klap = torch.tensor([[0., 1., 0.],
                             [1., -4., 1.],
                             [0., 1., 0.]], dtype=torch.float32)
        self.register_buffer('_kx',   kx.reshape(1, 1, 3, 3))
        self.register_buffer('_ky',   ky.reshape(1, 1, 3, 3))
        self.register_buffer('_klap', klap.reshape(1, 1, 3, 3))

        # populated by forward(); consumed by physics_loss()
        self._cached_u = None

    # ---------- helpers ----------
    def _pos_enc(self, coords):
        freqs = (2.0 ** torch.arange(self.n_freq, device=coords.device)) * 3.14159
        proj = coords.unsqueeze(-1) * freqs
        return torch.cat([coords,
                          proj.sin().flatten(-2),
                          proj.cos().flatten(-2)], dim=-1)

    def _dx(self, f):
        return F.conv2d(F.pad(f, (1, 1, 1, 1), mode='replicate'), self._kx)

    def _dy(self, f):
        return F.conv2d(F.pad(f, (1, 1, 1, 1), mode='replicate'), self._ky)

    def _lap(self, f):
        return F.conv2d(F.pad(f, (1, 1, 1, 1), mode='replicate'), self._klap)

    def _predict_u(self, x, layers=None):
        B, C, H, W = x.shape
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        cond = self.cond_enc(torch.cat([x, lc], 1))

        pe = self._pos_enc(self.grid).reshape(1, H * W, -1).expand(B, -1, -1)
        inp = torch.cat([pe, cond.unsqueeze(1).expand(-1, H * W, -1)], -1)
        out = self.mlp(inp)
        return out.permute(0, 2, 1).reshape(B, 2, H, W)

    def _von_mises(self, u):
        ux = u[:, 0:1]
        uy = u[:, 1:2]
        E, nu = self.E, self.nu
        c = E / (1.0 - nu * nu)
        eps_xx = self._dx(ux)
        eps_yy = self._dy(uy)
        eps_xy = 0.5 * (self._dy(ux) + self._dx(uy))
        s_xx = c * (eps_xx + nu * eps_yy)
        s_yy = c * (eps_yy + nu * eps_xx)
        s_xy = (E / (1.0 + nu)) * eps_xy
        return torch.sqrt(s_xx ** 2 - s_xx * s_yy + s_yy ** 2
                          + 3.0 * s_xy ** 2 + 1e-8)

    # ---------- public API ----------
    def forward(self, x, layers=None):
        u = self._predict_u(x, layers)
        self._cached_u = u
        return self._von_mises(u)

    def physics_loss(self, x=None, layers=None):
        """Mean-squared Navier-Cauchy residual on the cached forward pass."""
        u = self._cached_u if self._cached_u is not None \
            else self._predict_u(x, layers)
        ux = u[:, 0:1]
        uy = u[:, 1:2]
        E, nu = self.E, self.nu
        mu  = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

        div    = self._dx(ux) + self._dy(uy)
        gdiv_x = self._dx(div)
        gdiv_y = self._dy(div)
        lap_ux = self._lap(ux)
        lap_uy = self._lap(uy)

        res_x = mu * lap_ux + (lam + mu) * gdiv_x
        res_y = mu * lap_uy + (lam + mu) * gdiv_y
        return (res_x.pow(2) + res_y.pow(2)).mean()


# ======================== 2. FNO2d ========================
class SpectralConv2d(nn.Module):
    def __init__(self, ic, oc, m1, m2):
        super().__init__()
        self.ic, self.oc, self.m1, self.m2 = ic, oc, m1, m2
        s = 1.0 / (ic * oc)
        self.w1 = nn.Parameter(s * torch.randn(ic, oc, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.randn(ic, oc, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)
        of = torch.zeros(B, self.oc, H, W // 2 + 1,
                         dtype=torch.cfloat, device=x.device)
        of[:, :, :self.m1, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], self.w1)
        of[:, :, -self.m1:, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], self.w2)
        return torch.fft.irfft2(of, s=(H, W))


class FNO2d(nn.Module):
    def __init__(self, modes=12, width=32, in_ch=1, out_ch=1, n_layers=4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch + 3, width, 1)
        self.sps = nn.ModuleList(
            [SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Conv2d(width, width * 4, 1), nn.GELU(),
            nn.Conv2d(width * 4, out_ch, 1))

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        gx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        h = self.proj(torch.cat([x, gx, gy, lc], 1))
        for sp, w in zip(self.sps, self.ws):
            h = F.gelu(sp(h) + w(h))
        return self.head(h)


# ======================== 3. Transolver++ Baseline ========================
class TransolverBaseline(nn.Module):
    def __init__(self, n_hidden=256, n_layers=5, img_size=64):
        super().__init__()
        from models.Transolver_plus import Model
        self.d, self.s = n_hidden, img_size
        self.inp = nn.Sequential(
            nn.Conv2d(1, n_hidden // 2, 3, 1, 1), nn.GELU(),
            nn.Conv2d(n_hidden // 2, n_hidden, 3, 1, 1), nn.GELU())
        self.le = nn.Sequential(
            nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, n_hidden))
        self.pos = nn.Parameter(torch.randn(1, img_size ** 2, 2) * 0.02)
        self.tsv = Model(
            space_dim=2, n_layers=n_layers, n_hidden=n_hidden, dropout=0.1,
            n_head=8, act='gelu', mlp_ratio=4, fun_dim=n_hidden, out_dim=1,
            slice_num=32, ref=8, unified_pos=False)
        self.out = nn.Conv2d(1, 1, 3, 1, 1)

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        f = self.inp(x).permute(0, 2, 3, 1).reshape(B, H * W, self.d)
        if layers is not None:
            f = f + self.le(layers / 10.).unsqueeze(1)
        p = self.pos[:, :H * W].expand(B, -1, -1)
        c = x.new_zeros(B, 3)
        if layers is not None:
            c[:, 0] = layers.squeeze(-1) / 10.
        o = self.tsv((torch.cat([f, p], -1), p, c))
        return self.out(o.reshape(B, H, W, -1).permute(0, 3, 1, 2))


# ======================== 4. Hamiltonian Neural Network ========================
class SimpleHNN(nn.Module):
    """Pure-MLP Hamiltonian Neural Network — faithful to Greydanus et al. 2019.

    The original HNN is a feed-forward network (no convolutions) that:
      1) represents the system state as z = (q, p),
      2) parameterises a scalar Hamiltonian H(q, p) with an MLP,
      3) evolves the state via the symplectic rule
             q' = q + dH/dp ,   p' = p - dH/dq ,
         where the gradients are obtained by autodiff.

    Here the image (+ optional scalar layer index) is flattened and embedded
    into a latent state z = (q, p) by an MLP; after one (or more) symplectic
    steps the evolved state is decoded back to an image by another MLP.
    No CNN modules are used.
    """

    def __init__(self, in_ch=1, out_ch=1, base=64, img_size=64,
                 hidden=None, latent=None, n_steps=1):
        super().__init__()
        hidden = hidden or base * 2          # 128 when base=64
        latent = latent or base * 4          # 256 when base=64 (split half-half)
        assert latent % 2 == 0, 'latent dim must be even for (q, p) split'

        self.img_size = img_size
        self.in_ch    = in_ch
        self.out_ch   = out_ch
        self.half     = latent // 2
        self.n_steps  = n_steps

        flat_in  = in_ch  * img_size * img_size + 1   # +1 for layer scalar
        flat_out = out_ch * img_size * img_size

        # --- Encoder MLP: flattened input -> state z = (q, p) -----------
        self.embed = nn.Sequential(
            nn.Linear(flat_in, hidden), nn.GELU(),
            nn.Linear(hidden,  hidden), nn.GELU(),
            nn.Linear(hidden,  latent),
        )

        # --- Hamiltonian MLP: H(q, p) -> scalar -------------------------
        self.H_net = nn.Sequential(
            nn.Linear(latent, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

        # --- Decoder MLP: evolved state -> output field -----------------
        self.decode = nn.Sequential(
            nn.Linear(latent, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, flat_out),
        )

    def _symplectic_step(self, q, p):
        """One step of q' = q + dH/dp , p' = p - dH/dq via autodiff."""
        with torch.enable_grad():
            q_r = q.detach().requires_grad_(True)
            p_r = p.detach().requires_grad_(True)
            H_sum = self.H_net(torch.cat([q_r, p_r], dim=-1)).sum()
            dHdp = torch.autograd.grad(H_sum, p_r,
                                       create_graph=self.training,
                                       retain_graph=True)[0]
            dHdq = torch.autograd.grad(H_sum, q_r,
                                       create_graph=self.training)[0]
        return q + dHdp, p - dHdq

    def forward(self, x, layers=None):
        B = x.shape[0]
        flat = x.reshape(B, -1)
        ly   = (layers / 10.).view(B, 1) if layers is not None else x.new_zeros(B, 1)
        z = self.embed(torch.cat([flat, ly], dim=1))
        q, p = z[:, :self.half], z[:, self.half:]
        for _ in range(self.n_steps):
            q, p = self._symplectic_step(q, p)
        y = self.decode(torch.cat([q, p], dim=-1))
        return y.view(B, self.out_ch, self.img_size, self.img_size)


# ======================== 5. U-DeepONet ========================
class _FiLM(nn.Module):
    """Feature-wise Linear Modulation: scale & shift feature maps."""

    def __init__(self, cond_dim, n_channels):
        super().__init__()
        self.fc = nn.Linear(cond_dim, n_channels * 2)

    def forward(self, feat, cond):
        gamma, beta = self.fc(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return feat * (1 + gamma) + beta


class DeepONet2d(nn.Module):
    """U-DeepONet: Branch encodes the input function into a latent vector,
    which modulates a U-Net decoder via FiLM at every scale.

    Ref: Diab & Al-Obaidi, "U-DeepONet: U-Net enhanced deep operator
    network for geologic carbon sequestration", 2022.
    """

    def __init__(self, in_ch=1, out_ch=1, base=64, p=128, img_size=64):
        super().__init__()
        self.p = p

        # --- Branch network (encodes input function → latent vector) ---
        self.branch = nn.Sequential(
            _cblk(in_ch + 1, base),
            _cblk(base, base * 2, stride=2),
            _cblk(base * 2, base * 4, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base * 4, p),
            nn.GELU(),
        )

        # --- U-Net encoder (shared spatial features) ---
        self.enc1 = _cblk(in_ch + 1, base)
        self.enc2 = _cblk(base, base * 2, stride=2)
        self.enc3 = _cblk(base * 2, base * 4, stride=2)

        # --- U-Net decoder with FiLM conditioning from branch ---
        self.film3 = _FiLM(p, base * 4)
        self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.dec3 = _cblk(base * 4, base * 2)

        self.film2 = _FiLM(p, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.dec2 = _cblk(base * 2, base)

        self.film1 = _FiLM(p, base)
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        inp = torch.cat([x, lc], 1)

        # Branch → latent condition vector
        cond = self.branch(inp)                         # (B, p)

        # Encoder
        e1 = self.enc1(inp)                             # (B, base,   H,   W)
        e2 = self.enc2(e1)                              # (B, base*2, H/2, W/2)
        e3 = self.enc3(e2)                              # (B, base*4, H/4, W/4)

        # Decoder with FiLM modulation at each scale
        e3 = self.film3(e3, cond)
        d3 = self.dec3(torch.cat([self.up3(e3), e2], 1))

        d3 = self.film2(d3, cond)
        d2 = self.dec2(torch.cat([self.up2(d3), e1], 1))

        d2 = self.film1(d2, cond)
        return self.head(d2)


# ======================== 6. WNO ========================
def _haar_dwt2d(x):
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5
    hl = (x00 - x01 + x10 - x11) * 0.5
    hh = (x00 - x01 - x10 - x11) * 0.5
    return ll, lh, hl, hh


def _haar_idwt2d(ll, lh, hl, hh):
    B, C, H, W = ll.shape
    out = ll.new_zeros(B, C, H * 2, W * 2)
    out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[:, :, 0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    out[:, :, 1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out


class WaveletConv2d(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        s = 1 / (ic * oc) ** 0.5
        self.w_ll = nn.Parameter(s * torch.randn(ic, oc))
        self.w_lh = nn.Parameter(s * torch.randn(ic, oc))
        self.w_hl = nn.Parameter(s * torch.randn(ic, oc))
        self.w_hh = nn.Parameter(s * torch.randn(ic, oc))

    def forward(self, x):
        ll, lh, hl, hh = _haar_dwt2d(x)
        ll = torch.einsum('bchw,co->bohw', ll, self.w_ll)
        lh = torch.einsum('bchw,co->bohw', lh, self.w_lh)
        hl = torch.einsum('bchw,co->bohw', hl, self.w_hl)
        hh = torch.einsum('bchw,co->bohw', hh, self.w_hh)
        return _haar_idwt2d(ll, lh, hl, hh)


class WNO2d(nn.Module):
    def __init__(self, modes=12, width=32, in_ch=1, out_ch=1, n_layers=4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch + 3, width, 1)
        self.wcs = nn.ModuleList(
            [WaveletConv2d(width, width) for _ in range(n_layers)])
        self.ws = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Conv2d(width, width * 4, 1), nn.GELU(),
            nn.Conv2d(width * 4, out_ch, 1))

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        gx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        h = self.proj(torch.cat([x, gx, gy, lc], 1))
        for wc, w in zip(self.wcs, self.ws):
            h = F.gelu(wc(h) + w(h))
        return self.head(h)


# ======================== 7. NSM ========================
class NSM2d(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=64, K=24, img_size=64):
        super().__init__()
        self.K = K
        self.img_size = img_size
        self.encoder = nn.Sequential(
            _cblk(in_ch + 1, base),
            _cblk(base, base * 2, stride=2),
            _cblk(base * 2, base * 4, stride=2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(base * 4 * 16, base * 4),
            nn.GELU(),
        )
        n_coeffs = K * (K // 2 + 1) * 2
        self.coeff_head = nn.Linear(base * 4, n_coeffs)
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, base, 3, 1, 1), nn.GELU(),
            nn.Conv2d(base, out_ch, 3, 1, 1),
        )

    def forward(self, x, layers=None):
        B, C, H, W = x.shape
        lc = (layers / 10.).view(B, 1, 1, 1).expand(B, 1, H, W) \
            if layers is not None else x.new_zeros(B, 1, H, W)
        feat = self.encoder(torch.cat([x, lc], 1))
        raw = self.coeff_head(feat)
        K, Kh = self.K, self.K // 2 + 1
        raw = raw.view(B, K, Kh, 2)
        coeffs = torch.complex(raw[..., 0], raw[..., 1])
        full = x.new_zeros(B, H, W // 2 + 1, dtype=torch.cfloat)
        full[:, :K, :Kh] = coeffs
        spatial = torch.fft.irfft2(full, s=(H, W)).unsqueeze(1)
        return spatial + self.refine(spatial)


# ======================== D4 Test-Time Augmentation ========================
class D4TTA(nn.Module):
    """Wraps any model with D4 test-time averaging (8 transforms)."""

    def __init__(self, base_model):
        super().__init__()
        self.base = base_model

    @staticmethod
    def _d4_transforms():
        for k in range(4):
            yield (
                (lambda x, _k=k: torch.rot90(x, _k, [-2, -1])),
                (lambda x, _k=k: torch.rot90(x, -_k % 4, [-2, -1])),
            )
            yield (
                (lambda x, _k=k: torch.rot90(x.flip(-1), _k, [-2, -1])),
                (lambda x, _k=k: torch.rot90(x, -_k % 4, [-2, -1]).flip(-1)),
            )

    def forward(self, x, **kwargs):
        preds = []
        for fwd, inv in self._d4_transforms():
            preds.append(inv(self.base(fwd(x), **kwargs)))
        return torch.stack(preds).mean(0)
