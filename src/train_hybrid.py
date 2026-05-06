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
                       cache_folder=None, epochs=20, batch_size=16, lr=1e-4, verbose=True):
    dataset = SleepDeepDataset(data_folder, demographics_file, feature_file, cache_folder=cache_folder)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    sample = dataset[0]
    n_channels = sample['signal'].shape[0]
    n_handcrafted = sample['handcrafted'].shape[0]
    n_sites = dataset.n_sites
    
    if torch.backends.mps.is_available(): device = torch.device("mps")
    elif torch.cuda.is_available(): device = torch.device("cuda")
    else: device = torch.device("cpu")
    
    model = HybridFusionClassifier(n_channels, n_handcrafted, n_sites).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion_ci = nn.BCEWithLogitsLoss()
    criterion_site = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        p = epoch / max(1, epochs)
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", disable=not verbose)
        for batch in pbar:
            signal = batch['signal'].to(device)
            handcrafted = batch['handcrafted'].to(device)
            label = batch['label'].to(device).float().unsqueeze(1)
            site = batch['site'].to(device)
            
            optimizer.zero_grad()
            ci_logit, site_logit = model(signal, handcrafted, alpha=alpha)
            
            loss_ci = criterion_ci(ci_logit, label)
            loss_site = criterion_site(site_logit, site)
            total_loss = loss_ci + loss_site
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
    os.makedirs(model_folder, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_channels': n_channels,
        'n_handcrafted': n_handcrafted,
        'n_sites': n_sites,
        'site_map': dataset.site_map
    }, os.path.join(model_folder, 'hybrid_model.pt'))
