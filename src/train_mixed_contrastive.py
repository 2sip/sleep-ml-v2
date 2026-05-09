"""
MIT License
Copyright (c) 2026
Traditional Pooled Training for Cross-Modal Contrastive Mixer.
Performs a random 80/20 split to find the maximum possible accuracy over 1000 epochs.
"""
import os, torch, numpy as np, pandas as pd, sys, time
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from .deep_dataset import SleepContrastiveDataset
from .deep_models import ContrastiveMixerModel, info_nce_loss

def train_mixed():
    feature_file = "/Users/tsp/sleep-ml-v2/model_v21_mixer/all_patients_features.csv"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    
    # 1. Setup Dataset
    dataset = SleepContrastiveDataset(feature_file, cache_folder=cache_folder)
    indices = np.arange(len(dataset))
    
    # Random 80/20 Split
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=dataset.y, random_state=42)
    
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=32, shuffle=False)
    
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = ContrastiveMixerModel(len(dataset.feature_names), n_channels=11, n_sites=dataset.n_sites).to(device)
    
    # Reduced LR for very long training run to prevent divergence
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    print(f"Starting 1000-Epoch Pooled Mixed Training (Contrastive) on {device}...")
    
    best_auroc = 0
    total_epochs = 1000
    
    for epoch in range(total_epochs):
        model.train()
        epoch_ci_loss = 0
        for batch in train_loader:
            sig, feat, label = batch['signal'].to(device), batch['features'].to(device), batch['label'].to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            ci_logit, _, z_sig, z_feat = model(sig, feat, alpha=0)
            
            loss_ci = criterion(ci_logit, label)
            loss_cont = info_nce_loss(z_sig, z_feat, model.logit_scale)
            
            total_loss = loss_ci + 0.1 * loss_cont
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_ci_loss += loss_ci.item()
            
        # [HEARTBEAT] High-frequency updates to prevent CLI timeout
        if (epoch + 1) % 10 == 0:
            # Evaluation
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for batch in val_loader:
                    sig, feat, y = batch['signal'].to(device), batch['features'].to(device), batch['label']
                    logit, _, _, _ = model(sig, feat)
                    y_true.extend(y.tolist())
                    y_pred.extend(torch.sigmoid(logit).cpu().numpy().flatten().tolist())
            
            val_auroc = roc_auc_score(y_true, y_pred)
            if val_auroc > best_auroc:
                best_auroc = val_auroc
                # Save checkpoint
                os.makedirs("/Users/tsp/sleep-ml-v2/model_v22_contrastive", exist_ok=True)
                torch.save(model.state_dict(), "/Users/tsp/sleep-ml-v2/model_v22_contrastive/best_mixed_model.pt")
                
            print(f"  [Progress] Epoch {epoch+1}/{total_epochs} | Val AUROC: {val_auroc:.4f} | Best: {best_auroc:.4f} | CI Loss: {epoch_ci_loss/len(train_loader):.4f}")
            sys.stdout.flush()

    print(f"\nFinal Long-Run Potential (1000 Epochs): {best_auroc:.4f}")

if __name__ == "__main__":
    os.environ["CLEAN_BIOLOGY"] = "1"
    train_mixed()
