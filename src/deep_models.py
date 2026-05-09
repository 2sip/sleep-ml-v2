"""
MIT License
Copyright (c) 2026
Cross-Modal Contrastive Learning Architecture.
Aligns raw PSG waveforms (Signal Tower) with handcrafted biomarkers (Feature Tower).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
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

# --- Signal Modality Components ---

class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock1D, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y.expand_as(x)

class ResNetBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super(ResNetBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels)
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(8, out_channels)
            )
    def forward(self, x):
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class SignalTower(nn.Module):
    def __init__(self, n_channels=11, d_emb=128):
        super(SignalTower, self).__init__()
        self.input_attention = SEBlock1D(n_channels, reduction=1)
        self.layers = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            ResNetBlock1D(64, 64, stride=2),
            ResNetBlock1D(64, 128, stride=2),
            ResNetBlock1D(128, 128, stride=2),
            ResNetBlock1D(128, 256, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(256, d_emb)

    def forward(self, x):
        x = self.input_attention(x)
        x = self.layers(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# --- Feature Modality Components ---

class FeatureTower(nn.Module):
    def __init__(self, n_features, d_emb=128):
        super(FeatureTower, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, d_emb)
        )
    def forward(self, x):
        return self.mlp(x)

# --- Unified Contrastive Mixer ---

class ContrastiveMixerModel(nn.Module):
    def __init__(self, n_features, n_channels=11, n_sites=3, d_emb=128):
        super(ContrastiveMixerModel, self).__init__()
        self.signal_tower = SignalTower(n_channels, d_emb)
        self.feature_tower = FeatureTower(n_features, d_emb)
        
        # Temperature for contrastive loss
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
        # Deep Feature Mixer (Fuses Aligned Embeddings)
        self.fusion_mixer = nn.Sequential(
            nn.Linear(d_emb * 2, 256),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1) # CI Logit
        )
        
        # Adversarial Head
        self.grl = GRL()
        self.domain_head = nn.Sequential(
            nn.Linear(d_emb, 64),
            nn.GELU(),
            nn.Linear(64, n_sites)
        )

    def forward(self, signal, handcrafted, alpha=1.0):
        # 1. Encode both modalities
        z_sig = self.signal_tower(signal)
        z_feat = self.feature_tower(handcrafted)
        
        # 2. Normalize for contrastive alignment
        z_sig_n = F.normalize(z_sig, dim=1)
        z_feat_n = F.normalize(z_feat, dim=1)
        
        # 3. Fusion Prediction
        ci_logit = self.fusion_mixer(torch.cat([z_sig, z_feat], dim=1))
        
        # 4. Site Blindness (Adversarial)
        self.grl.alpha = alpha
        site_logit = self.domain_head(self.grl(z_sig))
        
        return ci_logit, site_logit, z_sig_n, z_feat_n

def info_nce_loss(z_sig, z_feat, logit_scale):
    """CLIP-style symmetric contrastive loss."""
    device = z_sig.device
    batch_size = z_sig.shape[0]
    labels = torch.arange(batch_size, device=device)
    
    # Cosine similarity matrix
    logits = torch.matmul(z_sig, z_feat.T) * logit_scale.exp()
    
    loss_sig = F.cross_entropy(logits, labels)
    loss_feat = F.cross_entropy(logits.T, labels)
    
    return (loss_sig + loss_feat) / 2
