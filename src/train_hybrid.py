"""
MIT License
Copyright (c) 2026
Adversarial Training Loop for Deep Feature Mixer.
"""
import os, torch, torch.nn as nn, torch.optim as optim, sys, time, numpy as np
from torch.utils.data import DataLoader
from .deep_dataset import SleepTabularDataset
from .deep_models import DeepFeatureMixer

def train_hybrid_model(feature_file, model_folder, epochs=100, batch_size=32, lr=1e-3, verbose=True):
    # 1. Setup Data
    dataset = SleepTabularDataset(feature_file)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    sample = dataset[0]
    n_features = sample['features'].shape[0]
    
    if torch.backends.mps.is_available(): device = torch.device("mps")
    elif torch.cuda.is_available(): device = torch.device("cuda")
    else: device = torch.device("cpu")
    
    # 2. Initialize Mixer
    model = DeepFeatureMixer(n_features, n_sites=dataset.n_sites).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion_ci = nn.BCEWithLogitsLoss()
    criterion_site = nn.CrossEntropyLoss()
    
    model.train()
    if verbose: print(f"Starting Mixer training on {device} ({n_features} features)...")
    
    for epoch in range(epochs):
        epoch_loss = 0
        # Adversarial alpha scheduler
        p = epoch / max(1, epochs)
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        
        for batch in loader:
            X, label, site = batch['features'].to(device), batch['label'].to(device).float().unsqueeze(1), batch['site'].to(device)
            
            optimizer.zero_grad()
            ci_logit, site_logit = model(X, alpha=alpha)
            
            loss = criterion_ci(ci_logit, label) + criterion_site(site_logit, site)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [Heartbeat] Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(loader):.4f}")
            sys.stdout.flush()
            
    # 3. Save State
    os.makedirs(model_folder, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_features': n_features,
        'n_sites': dataset.n_sites,
        'feature_names': dataset.feature_names,
        'means': dataset.means.to_dict(),
        'stds': dataset.stds.to_dict(),
        'site_map': dataset.site_map
    }, os.path.join(model_folder, 'mixer_model.pt'))
    
    if verbose: print(f"Mixer saved to {os.path.join(model_folder, 'mixer_model.pt')}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--feature_file', required=True)
    parser.add_argument('-m', '--model_folder', required=True)
    args = parser.parse_args()
    train_hybrid_model(args.feature_file, args.model_folder)
