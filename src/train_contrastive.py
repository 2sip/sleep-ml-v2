"""
MIT License
Copyright (c) 2026
Cross-Modal Contrastive Training Loop.
Aligns Signal and Feature modalities while optimizing for Cognitive Impairment detection.
"""
import os, torch, torch.nn as nn, torch.optim as optim, sys, time, numpy as np
from torch.utils.data import DataLoader
from .deep_dataset import SleepContrastiveDataset
from .deep_models import ContrastiveMixerModel, info_nce_loss

def train_contrastive_model(feature_file, model_folder, cache_folder=None, 
                            epochs=50, batch_size=32, lr=1e-4, lmbda_cont=0.1, verbose=True):
    # 1. Setup Data
    dataset = SleepContrastiveDataset(feature_file, cache_folder=cache_folder)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    sample = dataset[0]
    n_features = sample['features'].shape[0]
    n_channels = sample['signal'].shape[0]
    
    if torch.backends.mps.is_available(): device = torch.device("mps")
    elif torch.cuda.is_available(): device = torch.device("cuda")
    else: device = torch.device("cpu")
    
    # 2. Initialize Two-Tower Model
    model = ContrastiveMixerModel(n_features, n_channels, n_sites=dataset.n_sites).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    
    criterion_ci = nn.BCEWithLogitsLoss()
    criterion_site = nn.CrossEntropyLoss()
    
    model.train()
    if verbose: print(f"Starting Contrastive training on {device}...")
    
    for epoch in range(epochs):
        epoch_ci_loss = 0
        epoch_cont_loss = 0
        
        # DANN alpha scheduler
        p = epoch / max(1, epochs)
        alpha = 5.0 * (2. / (1. + np.exp(-10 * p)) - 1)
        
        for batch in loader:
            sig = batch['signal'].to(device)
            feat = batch['features'].to(device)
            label = batch['label'].to(device).float().unsqueeze(1)
            site = batch['site'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            ci_logit, site_logit, z_sig, z_feat = model(sig, feat, alpha=alpha)
            
            # 1. Task Loss (CI Detection)
            loss_ci = criterion_ci(ci_logit, label)
            
            # 2. Alignment Loss (Contrastive)
            loss_cont = info_nce_loss(z_sig, z_feat, model.logit_scale)
            
            # 3. Adversarial Loss (Site Blindness)
            loss_site = criterion_site(site_logit, site)
            
            # Joint Objective
            total_loss = loss_ci + (lmbda_cont * loss_cont) + 1.2 * loss_site
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_ci_loss += loss_ci.item()
            epoch_cont_loss += loss_cont.item()
            
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [Epoch {epoch+1}/{epochs}] CI Loss: {epoch_ci_loss/len(loader):.4f} | Cont Loss: {epoch_cont_loss/len(loader):.4f}")
            sys.stdout.flush()
            
    # 3. Save State
    os.makedirs(model_folder, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_features': n_features,
        'n_channels': n_channels,
        'n_sites': dataset.n_sites,
        'feature_names': dataset.feature_names,
        'transformers': dataset.transformers,
        'means': dataset.means.to_dict(),
        'stds': dataset.stds.to_dict(),
        'site_map': dataset.site_map
    }, os.path.join(model_folder, 'contrastive_model.pt'))
    
    if verbose: print(f"Contrastive model saved to {os.path.join(model_folder, 'contrastive_model.pt')}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--feature_file', required=True)
    parser.add_argument('-m', '--model_folder', required=True)
    parser.add_argument('-c', '--cache_folder', required=False)
    args = parser.parse_args()
    train_contrastive_model(args.feature_file, args.model_folder, cache_folder=args.cache_folder)
