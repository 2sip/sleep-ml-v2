import os, numpy as np, pandas as pd, torch, joblib, sys, time, shutil
from sklearn.metrics import roc_auc_score
from .train_hybrid import train_hybrid_model
from .deep_models import HybridFusionClassifier

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")
    sys.stdout.flush()

def evaluate_loso():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v20_hybrid"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    
    # 1. Load Data - Use BidsFolder as the unique string ID
    df = pd.read_csv(os.path.join(data_folder, "demographics.csv"))
    feat_df = pd.read_csv(os.path.join(base_model_folder, "temp_features.csv")).fillna(0)
    
    # Standardize Index to BidsFolder
    df = df.set_index('BidsFolder')
    feat_df = feat_df.set_index('BidsFolder')
    
    sites = df['SiteID'].unique()
    loso_results = {}
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    
    for held_out_site in sites:
        log(f"--- LOSO Fold: Holding out {held_out_site} ---")
        fold_model_dir = os.path.join(base_model_folder, f"fold_{held_out_site}")
        os.makedirs(fold_model_dir, exist_ok=True)
        
        train_df = df[df['SiteID'] != held_out_site]
        val_df = df[df['SiteID'] == held_out_site]
        
        fold_demo_path = os.path.join(fold_model_dir, "train_demographics.csv")
        train_df.to_csv(fold_demo_path) # BidsFolder is now the index
        
        # 2. Train
        train_hybrid_model(
            data_folder=os.path.join(data_folder, "physiological_data"),
            model_folder=fold_model_dir,
            demographics_file=fold_demo_path,
            feature_file=os.path.join(base_model_folder, "temp_features.csv"),
            cache_folder=cache_folder,
            epochs=50, 
            verbose=False
        )
        
        # 3. Evaluate
        meta = torch.load(os.path.join(fold_model_dir, 'hybrid_model.pt'), map_location=device, weights_only=False)
        model = HybridFusionClassifier(meta['n_channels'], meta['n_handcrafted'], meta['n_sites']).to(device)
        model.load_state_dict(meta['model_state_dict'])
        model.eval()
        
        y_true, y_pred = [], []
        for b_folder, row in val_df.iterrows():
            try:
                segments = np.load(os.path.join(cache_folder, f"{b_folder}.npy"))
                signal = torch.tensor(segments[0], dtype=torch.float32).unsqueeze(0).to(device)
                
                h_feats = feat_df.loc[b_folder]
                if isinstance(h_feats, pd.DataFrame): h_feats = h_feats.iloc[0]
                h_feats = h_feats.drop(["label", "Cognitive_Impairment", "SessionID", "SiteID", "BDSPPatientID", "CreationTime", "Time_to_Event", "Last_Known_Visit_Date", "Time_to_Last_Visit"], errors="ignore")
                h_tensor = torch.tensor(h_feats.values.astype(np.float32), dtype=torch.float32).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    logit, _ = model(signal, h_tensor)
                    y_true.append(1 if str(row['Cognitive_Impairment']).strip().lower() in ['true', '1'] else 0)
                    y_pred.append(torch.sigmoid(logit).item())
            except: continue
            
        if len(np.unique(y_true)) > 1:
            fold_auroc = roc_auc_score(y_true, y_pred)
            loso_results[held_out_site] = fold_auroc
            log(f"  Fold {held_out_site} AUROC: {fold_auroc:.4f}")
        
    avg_auroc = np.mean(list(loso_results.values()))
    log(f"Final LOSO Results:")
    for site, res in loso_results.items(): log(f"  {site}: {res:.4f}")
    log(f"Average LOSO AUROC: {avg_auroc:.4f}")

if __name__ == "__main__":
    evaluate_loso()
