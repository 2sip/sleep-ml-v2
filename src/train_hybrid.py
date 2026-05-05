"""
MIT License

Copyright (c) 2026

Adversarial Training Loop for the Hybrid Deep-Feature Model.
Supports dual-task optimization (CI detection + Site blindness).
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .deep_dataset import SleepDeepDataset
from .deep_models import HybridFusionClassifier
from tqdm import tqdm
import numpy as np

def train_hybrid_model(data_folder, model_folder, demographics_file, feature_file=None, 
                       epochs=20, batch_size=16, lr=1e-3, lmbda=0.1, verbose=True):
    """
    Orchestrates the training of the Hybrid DNN.
    Conforms to the logic required for the Challenge.
    """
    # 1. Setup Data
    dataset = SleepDeepDataset(data_folder, demographics_file, feature_file)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # 2. Initialize Model
    # Determine input dims from a single sample
    sample = dataset[0]
    n_channels = sample['signal'].shape[0]
    n_handcrafted = sample['handcrafted'].shape[0]
    n_sites = dataset.n_sites
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridFusionClassifier(n_channels, n_handcrafted, n_sites).to(device)
    
    # 3. Optimizers & Loss
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion_ci = nn.BCEWithLogitsLoss()
    criterion_site = nn.CrossEntropyLoss()
    
    model.train()
    
    for epoch in range(epochs):
        epoch_ci_loss = 0
        epoch_site_loss = 0
        
        # DANN alpha scheduler (increasing from 0 to 1)
        p = epoch / epochs
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", disable=not verbose)
        for batch in pbar:
            signal = batch['signal'].to(device)
            handcrafted = batch['handcrafted'].to(device)
            label = batch['label'].to(device).float().unsqueeze(1)
            site = batch['site'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            ci_logit, site_logit = model(signal, handcrafted, alpha=alpha)
            
            # Dual Loss
            loss_ci = criterion_ci(ci_logit, label)
            loss_site = criterion_site(site_logit, site)
            
            total_loss = loss_ci + loss_site # GRL handles the reversal internally
            
            total_loss.backward()
            optimizer.step()
            
            epoch_ci_loss += loss_ci.item()
            epoch_site_loss += loss_site.item()
            
            pbar.set_postfix({'CI_Loss': f'{loss_ci.item():.4f}', 'Site_Loss': f'{loss_site.item():.4f}'})
            
        if verbose:
            print(f"Epoch {epoch+1} Summary - CI Loss: {epoch_ci_loss/len(loader):.4f}, Site Loss: {epoch_site_loss/len(loader):.4f}")
            
    # 4. Save Model
    os.makedirs(model_folder, exist_ok=True)
    save_path = os.path.join(model_folder, 'hybrid_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_channels': n_channels,
        'n_handcrafted': n_handcrafted,
        'n_sites': n_sites,
        'site_map': dataset.site_map
    }, save_path)
    
    if verbose:
        print(f"Hybrid model saved to {save_path}")

if __name__ == "__main__":
    # For local research testing
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--data_folder', required=True)
    parser.add_argument('-m', '--model_folder', required=True)
    parser.add_argument('-df', '--demographics_file', required=True)
    args = parser.parse_args()
    
    train_hybrid_model(args.data_folder, args.model_folder, args.demographics_file)
