"""
MIT License

Copyright (c) 2026

Deep Expert Fusion Architecture.
Combines a 1D-ResNet with Channel Attention (Squeeze-and-Excitation) 
and a Domain-Adversarial (DANN) head for site-blind representation learning.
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
        output = grad_output.neg() * ctx.alpha
        return output, None

class GRL(nn.Module):
    """Gradient Reversal Layer."""
    def __init__(self, alpha=1.0):
        super(GRL, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversal.apply(x, self.alpha)

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation block for 1D signals."""
    def __init__(self, channels, reduction=4):
        super(SEBlock1D, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y.expand_as(x)

class ResNetBlock1D(nn.Module):
    """1D Residual Block with optional Squeeze-and-Excitation."""
    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super(ResNetBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class SignalExpert(nn.Module):
    """ResNet-based extractor with Channel Attention for the Physiological Bus."""
    def __init__(self, n_channels=13, d_model=128):
        super(SignalExpert, self).__init__()
        # Initial Channel Attention to learn dynamic montage
        self.input_attention = SEBlock1D(n_channels)
        
        self.layers = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            ResNetBlock1D(64, 64, stride=2),
            ResNetBlock1D(64, 128, stride=2),
            ResNetBlock1D(128, 128, stride=2),
            ResNetBlock1D(128, 256, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(256, d_model)

    def forward(self, x):
        x = self.input_attention(x)
        x = self.layers(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class FeatureExpert(nn.Module):
    """MLP for Handcrafted Expert features."""
    def __init__(self, n_handcrafted=47, d_model=128):
        super(FeatureExpert, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_handcrafted, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, d_model)
        )

    def forward(self, x):
        return self.mlp(x)

class HybridFusionClassifier(nn.Module):
    """Final model uniting Signal and Feature Experts with DANN site-blindness."""
    def __init__(self, n_channels=13, n_handcrafted=47, n_sites=3, d_model=128):
        super(HybridFusionClassifier, self).__init__()
        self.signal_expert = SignalExpert(n_channels, d_model)
        self.feature_expert = FeatureExpert(n_handcrafted, d_model)
        
        # Binary Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )
        
        # Domain Adversarial Head
        self.grl = GRL()
        self.domain_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_sites)
        )

    def forward(self, signal, handcrafted, alpha=1.0):
        z_sig = self.signal_expert(signal)
        z_feat = self.feature_expert(handcrafted)
        
        # CI Detection Logit
        ci_logit = self.classifier(torch.cat([z_sig, z_feat], dim=1))
        
        # Site Prediction Logit (adversarial)
        self.grl.alpha = alpha
        site_logit = self.domain_head(self.grl(z_sig))
        
        return ci_logit, site_logit
