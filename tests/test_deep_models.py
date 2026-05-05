import torch
import pytest
from src.deep_models import SignalExpert, FeatureExpert, HybridFusionClassifier

def test_signal_expert_forward():
    batch_size = 4
    n_channels = 13
    time_steps = 3000 # 30s @ 100Hz
    d_model = 128
    
    model = SignalExpert(n_channels=n_channels, d_model=d_model)
    x = torch.randn(batch_size, n_channels, time_steps)
    
    output = model(x)
    assert output.shape == (batch_size, d_model)

def test_feature_expert_forward():
    batch_size = 8
    n_handcrafted = 47
    d_model = 128
    
    model = FeatureExpert(n_handcrafted=n_handcrafted, d_model=d_model)
    x = torch.randn(batch_size, n_handcrafted)
    
    output = model(x)
    assert output.shape == (batch_size, d_model)

def test_hybrid_fusion_forward():
    batch_size = 4
    n_channels = 13
    time_steps = 3000
    n_handcrafted = 47
    n_sites = 3
    d_model = 128
    
    model = HybridFusionClassifier(n_channels, n_handcrafted, n_sites, d_model)
    
    signal = torch.randn(batch_size, n_channels, time_steps)
    handcrafted = torch.randn(batch_size, n_handcrafted)
    
    ci_logit, site_logit = model(signal, handcrafted, alpha=1.0)
    
    assert ci_logit.shape == (batch_size, 1)
    assert site_logit.shape == (batch_size, n_sites)

def test_grl_gradient_reversal():
    """Verifies that the GRL actually flips the gradient sign."""
    from src.deep_models import GRL
    
    grl = GRL(alpha=1.0)
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    
    # Forward pass: should be identity
    out = grl(x)
    loss = out.sum()
    loss.backward()
    
    # Gradient of sum(x) is [1, 1, 1]
    # GRL should make it [-1, -1, -1]
    expected_grad = torch.tensor([-1.0, -1.0, -1.0])
    assert torch.allclose(x.grad, expected_grad)
