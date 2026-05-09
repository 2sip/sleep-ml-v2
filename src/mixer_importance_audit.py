import os, torch, numpy as np, pandas as pd, joblib, sys
from .deep_models import DeepFeatureMixer
from .deep_dataset import SleepTabularDataset
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

def run_audit():
    model_folder = "/Users/tsp/sleep-ml-v2/model_v21_mixer"
    mixer_path = os.path.join(model_folder, 'mixer_model.pt')
    feature_file = os.path.join(model_folder, "all_patients_features.csv")
    
    if not os.path.exists(mixer_path):
        print("Model not found.")
        return

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    meta = torch.load(mixer_path, map_location=device, weights_only=False)
    
    model = DeepFeatureMixer(meta['n_features'], n_sites=meta['n_sites'])
    model.load_state_dict(meta['model_state_dict'])
    model.to(device)
    model.eval()
    
    dataset = SleepTabularDataset(feature_file)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    batch = next(iter(loader))
    X, y_true, s_true = batch['features'].to(device), batch['label'].numpy(), batch['site'].numpy()
    
    # 1. Check Site Blindness (Domain Head Accuracy)
    with torch.no_grad():
        ci_logit, site_logit = model(X)
        prob_ci = torch.sigmoid(ci_logit).cpu().numpy()
        pred_site = torch.argmax(site_logit, dim=1).cpu().numpy()
        
    site_acc = accuracy_score(s_true, pred_site)
    baseline_auroc = roc_auc_score(y_true, prob_ci)
    
    print(f"--- General Audit ---")
    print(f"Internal CI AUROC: {baseline_auroc:.4f}")
    print(f"Domain Head Site Accuracy: {site_acc:.4f} (Random Chance: {1/meta['n_sites']:.4f})")
    
    # 2. Permutation Importance
    print("\nCalculating Permutation Importance...")
    importances = []
    feature_names = meta['feature_names']
    
    for i in range(len(feature_names)):
        X_perm = X.clone()
        # Shuffle this feature
        idx = torch.randperm(X_perm.size(0))
        X_perm[:, i] = X_perm[idx, i]
        
        with torch.no_grad():
            ci_logit_perm, _ = model(X_perm)
            prob_perm = torch.sigmoid(ci_logit_perm).cpu().numpy()
            perm_auroc = roc_auc_score(y_true, prob_perm)
            
        drop = baseline_auroc - perm_auroc
        importances.append(drop)
        
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Drop': importances
    }).sort_values(by='Importance_Drop', ascending=False)
    
    print("\n--- TOP 10 INFLUENTIAL FEATURES ---")
    print(importance_df.head(10).to_string(index=False))
    
    # Check for leakage markers
    snitches = ['Age', 'BMI', 'SiteID', 'BidsFolder', 'SessionID']
    detected_snitches = [f for f in importance_df.head(10)['Feature'] if any(s in f for s in snitches)]
    
    if detected_snitches:
        print(f"\n[WARNING] Potential Leakage Detected: {detected_snitches}")
    else:
        print("\n[SUCCESS] No obvious metadata 'snitches' in top features.")

if __name__ == "__main__":
    run_audit()
