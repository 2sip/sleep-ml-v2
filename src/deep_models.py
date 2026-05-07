"""
MIT License
Copyright (c) 2026
Deep Feature Mixer Architecture.
Focuses on finding non-linear interactions between handcrafted biomarkers.
"""
import torch
import torch.nn as nn
from torch.autograd import Function

class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class GRL(nn.Module):
    def __init__(self, alpha=1.0):
        super(GRL, self).__init__()
        self.alpha = alpha
    def forward(self, x):
        return GradientReversal.apply(x, self.alpha)

class ResidualMLPBlock(nn.Module):
    def __init__(self, d_model, dropout=0.2):
        super(ResidualMLPBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GroupNorm(8, d_model)
        )
        self.gelu = nn.GELU()

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        return self.gelu(out)

class DeepFeatureMixer(nn.Module):
    def __init__(self, n_features, n_sites=3, d_model=256, n_blocks=3):
        super(DeepFeatureMixer, self).__init__()
        
        # 1. Feature Projection
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.GroupNorm(8, d_model),
            nn.GELU()
        )
        
        # 2. Interaction Mixer
        self.mixer_blocks = nn.ModuleList([
            ResidualMLPBlock(d_model) for _ in range(n_blocks)
        ])
        
        # 3. Label Head (CI Detection)
        self.label_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
        
        # 4. Domain Head (Adversarial Site-Blindness)
        self.grl = GRL()
        self.domain_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, n_sites)
        )

    def forward(self, x, alpha=1.0):
        # x: (Batch, n_features)
        z = self.input_proj(x)
        
        for block in self.mixer_blocks:
            z = block(z)
            
        ci_logit = self.label_head(z)
        
        self.grl.alpha = alpha
        z_rev = self.grl(z)
        site_logit = self.domain_head(z_rev)
        
        return ci_logit, site_logit
