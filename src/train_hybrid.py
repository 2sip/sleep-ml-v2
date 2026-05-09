import os, torch, torch.nn as nn, torch.optim as optim, sys, time, numpy as np, joblib
from torch.utils.data import DataLoader
from .deep_dataset import SleepTabularDataset
from .deep_models import DeepFeatureMixer

def train_hybrid_model(feature_file, model_folder, epochs=100, batch_size=32, lr=5e-4, verbose=True):
    dataset = SleepTabularDataset(feature_file)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    sample = dataset[0]
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model = DeepFeatureMixer(sample['features'].shape[0], n_sites=dataset.n_sites).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion_ci, criterion_site = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        p = epoch / max(1, epochs)
        alpha = 5.0 * (2. / (1. + np.exp(-10 * p)) - 1)
        for batch in loader:
            X, label, site = batch['features'].to(device), batch['label'].to(device).float().unsqueeze(1), batch['site'].to(device)
            optimizer.zero_grad()
            ci_logit, site_logit = model(X, alpha=alpha)
            loss = criterion_ci(ci_logit, label) + 1.2 * criterion_site(site_logit, site)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    os.makedirs(model_folder, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_features': sample['features'].shape[0],
        'n_sites': dataset.n_sites,
        'feature_names': dataset.feature_names,
        'banned_features': getattr(dataset, 'banned_features', []),
        'transformers': dataset.transformers,
        'means': dataset.means.to_dict() if hasattr(dataset, 'means') else {},
        'stds': dataset.stds.to_dict() if hasattr(dataset, 'stds') else {},
        'site_map': dataset.site_map
    }, os.path.join(model_folder, 'mixer_model.pt'))
