import torch
import pytest
import numpy as np
from src.deep_models import SignalTower, FeatureTower, ContrastiveMixerModel, info_nce_loss

def test_signal_tower_forward():
    batch_size = 4
    n_channels = 11
    time_steps = 3000
    d_emb = 128
    
    model = SignalTower(n_channels=n_channels, d_emb=d_emb)
    x = torch.randn(batch_size, n_channels, time_steps)
    
    output = model(x)
    assert output.shape == (batch_size, d_emb)

def test_feature_tower_forward():
    batch_size = 8
    n_features = 38
    d_emb = 128
    
    model = FeatureTower(n_features=n_features, d_emb=d_emb)
    x = torch.randn(batch_size, n_features)
    
    output = model(x)
    assert output.shape == (batch_size, d_emb)

def test_contrastive_mixer_forward():
    batch_size = 4
    n_features = 38
    n_channels = 11
    n_sites = 3
    d_emb = 128
    
    model = ContrastiveMixerModel(n_features, n_channels, n_sites, d_emb)
    
    signal = torch.randn(batch_size, n_channels, 3000)
    handcrafted = torch.randn(batch_size, n_features)
    
    ci_logit, site_logit, z_sig_n, z_feat_n = model(signal, handcrafted, alpha=1.0)
    
    assert ci_logit.shape == (batch_size, 1)
    assert site_logit.shape == (batch_size, n_sites)
    assert z_sig_n.shape == (batch_size, d_emb)
    assert z_feat_n.shape == (batch_size, d_emb)
    # Norm check
    assert torch.allclose(torch.norm(z_sig_n, dim=1), torch.ones(batch_size), atol=1e-5)

def test_info_nce_loss():
    batch_size = 4
    d_emb = 64
    logit_scale = torch.tensor(np.log(1 / 0.07))
    
    # Create identical embeddings (perfect alignment)
    z = torch.randn(batch_size, d_emb)
    z = torch.nn.functional.normalize(z, dim=1)
    
    loss = info_nce_loss(z, z, logit_scale)
    
    # Loss should be low for perfect alignment
    assert loss.item() > 0
    
    # Create orthogonal/random embeddings
    z1 = torch.randn(batch_size, d_emb)
    z2 = torch.randn(batch_size, d_emb)
    z1 = torch.nn.functional.normalize(z1, dim=1)
    z2 = torch.nn.functional.normalize(z2, dim=1)
    
    loss_rand = info_nce_loss(z1, z2, logit_scale)
    
    # Loss for random should be higher than perfect alignment
    assert loss_rand.item() > loss.item()
