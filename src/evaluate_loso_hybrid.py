import os, numpy as np, pandas as pd, torch, joblib, sys, time, shutil
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from .train_hybrid import train_hybrid_model
from team_code import load_model, run_model, find_patients, HEADERS, DEMOGRAPHICS_FILE

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")
    sys.stdout.flush()

def evaluate_loso():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v21_mixer"
    persistent_feat_file = os.path.join(base_model_folder, "all_patients_features.csv")
    
    feat_df = pd.read_csv(persistent_feat_file).fillna(0).set_index('BidsFolder')
    sites = feat_df['SiteID'].unique()
    loso_results = {}
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    
    for held_out_site in sites:
        log(f"--- LOSO Fold: Holding out {held_out_site} ---")
        fold_dir = os.path.join(base_model_folder, f"fold_{held_out_site}")
        os.makedirs(fold_dir, exist_ok=True)
        
        train_feat_df = feat_df[feat_df['SiteID'] != held_out_site]
        val_feat_df = feat_df[feat_df['SiteID'] == held_out_site]
        train_feat_path = os.path.join(fold_dir, "train_features.csv")
        train_feat_df.to_csv(train_feat_path)
        
        # 1. Feature filtering for GBDT too
        feat_cols = [c for c in train_feat_df.columns if c not in ['SiteID', 'label', 'BDSPPatientID']]
        if os.environ.get("CLEAN_BIOLOGY") == "1":
            patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
            feat_cols = [c for c in feat_cols if any(p in c for p in patterns)]
            
        # 2. Train Fold GBDT
        log(f"  Training Fold GBDT ({len(feat_cols)} features)...")
        clf_gbdt = HistGradientBoostingClassifier(random_state=42).fit(train_feat_df[feat_cols], train_feat_df['label'])
        joblib.dump({'gbdt': clf_gbdt, 'feat_names': feat_cols}, os.path.join(fold_dir, "gbdt.sav"))
        
        # 3. Train Fold Mixer
        log("  Training Mixer (200 epochs)...")
        train_hybrid_model(train_feat_path, fold_dir, epochs=200, verbose=False)
        
        # 4. Evaluation
        model_dict = load_model(fold_dir, verbose=False)
        y_true, y_pred = [], []
        
        X_val_vec = val_feat_df[feat_cols].values.astype(np.float32)
        prob_gbdt = clf_gbdt.predict_proba(X_val_vec)[:, 1]
        
        meta = torch.load(os.path.join(fold_dir, 'mixer_model.pt'), map_location=device, weights_only=False)
        # DNN Inference logic matching team_code
        X_val_norm = []
        for i, name in enumerate(feat_cols):
            mean, std = meta['means'].get(name, 0), meta['stds'].get(name, 1)
            X_val_norm.append((X_val_vec[:, i] - mean) / std)
        X_tensor = torch.tensor(np.stack(X_val_norm, axis=1), dtype=torch.float32).to(device)
        
        with torch.no_grad():
            logit_dnn, _ = model_dict['mixer'](X_tensor)
            prob_dnn = torch.sigmoid(logit_dnn).cpu().numpy().flatten()
            
        y_pred = 0.5 * prob_dnn + 0.5 * prob_gbdt
        y_true = val_feat_df['label'].values
        
        if len(np.unique(y_true)) > 1:
            score = roc_auc_score(y_true, y_pred)
            loso_results[held_out_site] = score
            log(f"  Fold {held_out_site} AUROC: {score:.4f} (DNN: {roc_auc_score(y_true, prob_dnn):.4f}, GBDT: {roc_auc_score(y_true, prob_gbdt):.4f})")
            
    log("\nFinal Mixer LOSO Results (Clean Biology, 200 Epochs):")
    for site, res in loso_results.items(): log(f"  {site}: {res:.4f}")
    log(f"Average LOSO AUROC: {np.mean(list(loso_results.values())):.4f}")

if __name__ == "__main__":
    evaluate_loso()
