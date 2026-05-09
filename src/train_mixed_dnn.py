"""
MIT License
Copyright (c) 2026
Traditional Pooled Training for Deep Feature Mixer.
Performs a random 80/20 split across all sites to find the maximum possible accuracy.
"""
import os, torch, numpy as np, pandas as pd, sys, time
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from .deep_dataset import SleepTabularDataset
from .deep_models import DeepFeatureMixer

def train_mixed():
    feature_file = "/Users/tsp/sleep-ml-v2/model_v21_mixer/all_patients_features.csv"
    model_folder = "/Users/tsp/sleep-ml-v2/model_v21_mixer/mixed_run"
    
    # 1. Setup Dataset
    dataset = SleepTabularDataset(feature_file)
    indices = np.arange(len(dataset))
    
    # Random 80/20 Split
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=dataset.y, random_state=42)
    
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=32, shuffle=False)
    
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = DeepFeatureMixer(len(dataset.feature_names), n_sites=dataset.n_sites).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    print(f"Starting Pooled Mixed Training on {device}...")
    print(f"Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")
    
    best_auroc = 0
    for epoch in range(100):
        model.train()
        for batch in train_loader:
            X, y = batch['features'].to(device), batch['label'].to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            ci_logit, _ = model(X, alpha=0) # Disable DANN for pure max-accuracy run
            loss = criterion(ci_logit, y)
            loss.backward()
            optimizer.step()
            
        # Evaluation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                X, y = batch['features'].to(device), batch['label']
                logit, _ = model(X)
                y_true.extend(y.tolist())
                y_pred.extend(torch.sigmoid(logit).cpu().numpy().flatten().tolist())
        
        val_auroc = roc_auc_score(y_true, y_pred)
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/100 | Val AUROC: {val_auroc:.4f} | Best: {best_auroc:.4f}")
            sys.stdout.flush()

    print(f"\nFinal Breakthrough Potential (Mixed Sites): {best_auroc:.4f}")

if __name__ == "__main__":
    # Ensure Clean Biology is off for max potential check, or on for comparison
    # We will run with CLEAN_BIOLOGY=1 first as requested.
    train_mixed()
