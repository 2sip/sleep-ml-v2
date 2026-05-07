import torch
import pytest
from src.deep_models import DeepFeatureMixer

def test_mixer_forward():
    batch_size = 8
    n_features = 150
    n_sites = 3
    d_model = 256
    
    model = DeepFeatureMixer(n_features=n_features, n_sites=n_sites, d_model=d_model)
    x = torch.randn(batch_size, n_features)
    
    ci_logit, site_logit = model(x, alpha=1.0)
    
    assert ci_logit.shape == (batch_size, 1)
    assert site_logit.shape == (batch_size, n_sites)

def test_mixer_residual_stability():
    """Verifies that the residual blocks don't explode gradients easily."""
    n_features = 100
    model = DeepFeatureMixer(n_features=n_features)
    x = torch.randn(4, n_features, requires_grad=True)
    
    ci_logit, _ = model(x)
    loss = ci_logit.sum()
    loss.backward()
    
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()
