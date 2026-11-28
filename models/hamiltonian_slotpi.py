"""
SlotPi-inspired Hamiltonian Module.

Parallel branch that computes generalized coordinates Q (self-attention),
generalized momentum P (cross-attention with layer-modulated history tokens),
derives the Hamiltonian H(Q, P), and returns Hamilton's equations of motion
dQ = dH/dP, dP = -dH/dQ via autograd.

Reference:
    Li et al., "SlotPi: Physics-informed Object-centric Reasoning Models",
    KDD 2025, Section 3.1 (Equations 1-4).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HamiltonianModule(nn.Module):
    """
    SlotPi Physical Module adapted for metamaterial stress prediction.

    Given spatial features from D4CNN and a layer (Z) index:
      1. Q = SelfAtt(features)         — generalized coordinates  (Eq. 1b)
      2. P = CrossAtt(features, ctx)   — generalized momentum     (Eq. 1a)
      3. H = sum(Softplus(Linear(SelfAtt_H(Q||P)))) — total energy (Eq. 2)
      4. dQ = dH/dP,  dP = -dH/dQ     — Hamilton's equations      (Eq. 3)

    Returns (dQ, dP) to be concatenated with the D4CNN features.
    """

    def __init__(self, in_dim, d_ham, n_head=4, n_history=8, dropout=0.1):
        super().__init__()
        self.d_ham = d_ham

        # --- Q branch: self-attention on features ---
        self.proj_Q = nn.Linear(in_dim, d_ham)
        self.ln_Q = nn.LayerNorm(d_ham)
        self.self_att_Q = nn.MultiheadAttention(d_ham, n_head, dropout=dropout, batch_first=True)

        # --- P branch: cross-attention with layer-modulated history ---
        self.proj_P = nn.Linear(in_dim, d_ham)
        self.ln_P = nn.LayerNorm(d_ham)
        self.history_tokens = nn.Parameter(torch.randn(n_history, d_ham) * 0.02)
        self.layer_mlp = nn.Sequential(
            nn.Linear(1, d_ham), nn.GELU(), nn.Linear(d_ham, d_ham),
        )
        self.cross_att_P = nn.MultiheadAttention(d_ham, n_head, dropout=dropout, batch_first=True)

        # --- H branch: self-attention on (Q||P) → scalar energy ---
        self.ln_H = nn.LayerNorm(2 * d_ham)
        self.self_att_H = nn.MultiheadAttention(2 * d_ham, n_head, dropout=dropout, batch_first=True)
        self.H_proj = nn.Sequential(
            nn.Linear(2 * d_ham, d_ham),
            nn.Softplus(),
        )
        self.H_out = nn.Linear(d_ham, 1)

    def forward(self, features, layers):
        """
        Args:
            features: (B, N, in_dim) — D4CNN spatial features
            layers:   (B, 1)         — Z-layer index

        Returns:
            dQ: (B, N, d_ham) — dH/dP   (rate of change of coordinates)
            dP: (B, N, d_ham) — -dH/dQ  (rate of change of momentum)
        """
        # autograd.grad requires gradient tracking even during inference
        with torch.enable_grad():
            return self._hamiltonian_forward(features, layers)

    def _hamiltonian_forward(self, features, layers):
        B, N, _ = features.shape

        # --- Generalized coordinates Q via self-attention (Eq. 1b) ---
        q_in = self.ln_Q(self.proj_Q(features))
        Q, _ = self.self_att_Q(q_in, q_in, q_in)         # (B, N, d_ham)
        Q = Q + q_in                                      # residual

        # --- Generalized momentum P via cross-attention (Eq. 1a) ---
        p_in = self.ln_P(self.proj_P(features))
        layer_feat = self.layer_mlp(layers / 10.0)         # (B, d_ham)
        context = self.history_tokens.unsqueeze(0).expand(B, -1, -1) \
                  + layer_feat.unsqueeze(1)                 # (B, K, d_ham)
        P, _ = self.cross_att_P(p_in, context, context)    # (B, N, d_ham)
        P = P + p_in                                       # residual

        # --- Hamiltonian energy H (Eq. 2) ---
        QP = torch.cat([Q, P], dim=-1)                     # (B, N, 2*d_ham)
        QP_normed = self.ln_H(QP)
        H_att, _ = self.self_att_H(QP_normed, QP_normed, QP_normed)
        H_att = H_att + QP_normed                          # residual
        H_per_token = self.H_out(self.H_proj(H_att))       # (B, N, 1)
        H_total = H_per_token.sum()                        # scalar

        # --- Hamilton's equations via autograd (Eq. 3) ---
        dQ = torch.autograd.grad(
            H_total, P, create_graph=self.training, retain_graph=True
        )[0]                                                # dH/dP → (B, N, d_ham)
        dP = -torch.autograd.grad(
            H_total, Q, create_graph=self.training
        )[0]                                                # -dH/dQ → (B, N, d_ham)

        return dQ, dP
