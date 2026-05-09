import os, pytest
from src.train_contrastive import train_contrastive_model

def test_train_contrastive_smoke(contrastive_data, tmp_path):
    feat_path, cache_dir = contrastive_data
    model_dir = tmp_path / "models"
    
    # Run a tiny training session
    train_contrastive_model(
        feature_file=feat_path,
        model_folder=str(model_dir),
        cache_folder=cache_dir,
        epochs=2,
        batch_size=2,
        verbose=False
    )
    
    # Verify model is saved
    assert (model_dir / "contrastive_model.pt").exists()
