import os
import pytest
from src.train_hybrid import train_hybrid_model

def test_train_hybrid_smoke(dummy_data, tmp_path):
    """Smoke test to ensure the training loop runs for a few iterations."""
    data_dir, demo_path, feat_path = dummy_data
    model_dir = tmp_path / "models"
    
    # Run a tiny training session
    train_hybrid_model(
        data_folder=data_dir,
        model_folder=str(model_dir),
        demographics_file=demo_path,
        feature_file=feat_path,
        epochs=2,
        batch_size=2,
        verbose=False
    )
    
    # Verify model is saved
    assert (model_dir / "hybrid_model.pt").exists()
