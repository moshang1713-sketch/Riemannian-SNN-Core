# 使用 VS Code 打开文件：code core/layers.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class RiemannianSpikingLayer(nn.Module):
    """
    Manifold Spiking Layer integrating RiemannGFM (WWW 2025) [cite: 8] 
    and MSG (NeurIPS 2024) [cite: 862] core logic.
    """
    def __init__(self, d_dim, curvature=-1.0, eps=0.1):
        super().__init__()
        self.d = d_dim
        self.k = curvature
        self.eps = eps
        self.weight = nn.Parameter(torch.Tensor(d_dim, d_dim))
        nn.init.xavier_uniform_(self.weight)

    def manifold_linear(self, x):
        """Manifold-preserving Linear Operation [cite: 167, 187]"""
        xt, xs = x[..., 0:1], x[..., 1:]
        w_xs = F.linear(xs, self.weight)
        inv_k = 1.0 / self.k
        sgn_k = -1.0 if self.k < 0 else 1.0
        alpha = torch.sqrt(torch.clamp(inv_k - sgn_k * xt**2, min=1e-9)) / (torch.norm(w_xs, p=2, dim=-1, keepdim=True) + 1e-9)
        return torch.cat([xt, alpha * w_xs], dim=-1)

    def exp_map(self, z, v):
        """Exponential Map on Geodesically Complete Manifolds [cite: 886, 1045]"""
        norm_v = torch.sqrt(torch.clamp(torch.sum(v[..., 1:]**2, dim=-1, keepdim=True) - v[..., 0:1]**2, min=1e-9))
        return torch.cosh(norm_v) * z + (torch.sinh(norm_v) / (norm_v + 1e-9)) * v

    def forward(self, x_spikes, z_prev, adj):
        avg_spikes = torch.mean(x_spikes, dim=0) 
        current_I = torch.mm(adj, avg_spikes)
        v_momentum = self.manifold_linear(current_I)
        return self.exp_map(z_prev, self.eps * v_momentum)