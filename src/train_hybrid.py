import os, torch, torch.nn as nn, torch.optim as optim, sys, time, numpy as np
from torch.utils.data import DataLoader
from .deep_dataset import SleepDeepDataset
from .deep_models import HybridFusionClassifier

def train_hybrid_model(data_folder, model_folder, demographics_file, feature_file=None, 
                       cache_folder=None, epochs=20, batch_size=16, lr=1e-4, verbose=True):
    dataset = SleepDeepDataset(data_folder, demographics_file, feature_file, cache_folder=cache_folder)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    sample = dataset[0]
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = HybridFusionClassifier(sample['signal'].shape[0], sample['handcrafted'].shape[0], dataset.n_sites).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion_ci, criterion_site = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    
    model.train()
    print(f"Starting training on {device}...")
    for epoch in range(epochs):
        p = epoch / max(1, epochs)
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        for i, batch in enumerate(loader):
            signal, handcrafted = batch['signal'].to(device), batch['handcrafted'].to(device)
            label, site = batch['label'].to(device).float().unsqueeze(1), batch['site'].to(device)
            optimizer.zero_grad()
            ci_logit, site_logit = model(signal, handcrafted, alpha=alpha)
            loss = criterion_ci(ci_logit, label) + criterion_site(site_logit, site)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # [HEARTBEAT] High-frequency updates for CLI stability
            if i % 5 == 0:
                print(f"  [Progress] Epoch {epoch+1}/{epochs} | Batch {i}/{len(loader)} | Loss: {loss.item():.4f}")
                sys.stdout.flush()
            
    os.makedirs(model_folder, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'n_channels': sample['signal'].shape[0],
                'n_handcrafted': sample['handcrafted'].shape[0], 'n_sites': dataset.n_sites, 
                'site_map': dataset.site_map}, os.path.join(model_folder, 'hybrid_model.pt'))
