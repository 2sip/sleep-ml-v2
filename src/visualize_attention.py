import torch
import numpy as np
import pandas as pd
import os
from .deep_models import HybridFusionClassifier
from .deep_dataset import SleepDeepDataset
from torch.utils.data import DataLoader

def extract_channel_importance(data_folder, model_path, demographics_file):
    # 1. Load Model
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    model = HybridFusionClassifier(
        n_channels=checkpoint['n_channels'],
        n_handcrafted=checkpoint['n_handcrafted'],
        n_sites=checkpoint['n_sites']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 2. Setup Data
    dataset = SleepDeepDataset(data_folder, demographics_file)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 3. Capture Attention Weights
    # We hook into the input_attention.excitation block
    captured_weights = []
    
    def hook_fn(module, input, output):
        captured_weights.append(output.detach().cpu().squeeze())

    handle = model.signal_expert.input_attention.excitation.register_forward_hook(hook_fn)
    
    # Process a few batches
    print("Analyzing model attention across physiological channels...")
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 5: break # 40 samples is plenty
            model(batch["signal"].to(device), torch.zeros(batch["signal"].shape[0], checkpoint["n_handcrafted"]).to(device))
            
    handle.remove()
    
    # 4. Average and Rank
    all_weights = torch.cat(captured_weights, dim=0).numpy() # (N, 13)
    avg_weights = np.mean(all_weights, axis=0)
    
    # Map back to slot names
    slots = {v: k for k, v in SleepDeepDataset.CANONICAL_SLOTS.items()}
    importance_df = pd.DataFrame({
        'Channel': [slots[i] for i in range(13)],
        'Attention_Weight': avg_weights
    }).sort_values(by='Attention_Weight', ascending=False)
    
    print("\n--- Discovered Channel Importance (Attention Weights) ---")
    print("The model dynamically 'discovered' these sensors as most informative:")
    for idx, row in importance_df.iterrows():
        bar = "█" * int(row['Attention_Weight'] * 20)
        print(f"{row['Channel']:15} | {row['Attention_Weight']:.4f} {bar}")
    
    print("\nInterpretation:")
    top_channel = importance_df.iloc[0]['Channel']
    print(f"Primary Discovery: {top_channel} is being prioritized.")
    print("Low weights indicate channels the model is 'blinding' itself to (likely site-specific noise).")

if __name__ == "__main__":
    data_dir = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set/physiological_data"
    demo_file = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set/demographics.csv"
    model_pt = "/Users/tsp/sleep-ml-v2/model_v20_hybrid/hybrid_model.pt"
    
    if os.path.exists(model_pt):
        extract_channel_importance(data_dir, model_pt, demo_file)
    else:
        print(f"Model not found at {model_pt}. Please run training first.")
