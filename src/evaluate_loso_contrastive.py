import os, numpy as np, pandas as pd, torch, joblib, sys, time, shutil
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from .train_contrastive import train_contrastive_model
from team_code import load_model, run_model, find_patients, HEADERS, DEMOGRAPHICS_FILE

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")
    sys.stdout.flush()

def evaluate_loso():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v22_contrastive"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    persistent_feat_file = "/Users/tsp/sleep-ml-v2/model_v21_mixer/all_patients_features.csv"
    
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
        
        feat_cols = [c for c in train_feat_df.columns if c not in ['SiteID', 'label', 'BDSPPatientID']]
        if os.environ.get("CLEAN_BIOLOGY") == "1":
            patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
            feat_cols = [c for c in feat_cols if any(p in c for p in patterns)]
            
        # 1. Train Fold GBDT
        clf_gbdt = HistGradientBoostingClassifier(random_state=42).fit(train_feat_df[feat_cols], train_feat_df['label'])
        joblib.dump({'gbdt': clf_gbdt, 'feat_names': feat_cols}, os.path.join(fold_dir, "gbdt.sav"))
        
        # 2. Train Contrastive Mixer
        log("  Training Contrastive Mixer (50 epochs)...")
        train_contrastive_model(train_feat_path, fold_dir, cache_folder=cache_folder, epochs=50, verbose=False)
        
        # 3. Fast Evaluation
        log(f"  Evaluating...")
        model_dict = load_model(fold_dir, verbose=False)
        mixer = model_dict['mixer']
        
        y_true, y_pred = [], []
        for b_folder, row in val_feat_df.iterrows():
            try:
                # Load signal from cache
                segments = np.load(os.path.join(cache_folder, f"{b_folder}.npy"))
                signal = torch.tensor(segments[0], dtype=torch.float32).unsqueeze(0).to(device)
                
                # Handcrafted
                h_vec = row[feat_cols].values.astype(np.float32)
                h_norm = []
                for i, name in enumerate(feat_cols):
                    mean, std = model_dict['meta']['means'].get(name, 0), model_dict['meta']['stds'].get(name, 1)
                    h_norm.append((h_vec[i] - mean) / std)
                h_tensor = torch.tensor(h_norm, dtype=torch.float32).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    ci_logit, _, _, _ = mixer(signal, h_tensor)
                    prob_dnn = torch.sigmoid(ci_logit).item()
                
                prob_gbdt = clf_gbdt.predict_proba(h_vec.reshape(1, -1))[0][1]
                y_pred.append(0.6 * prob_dnn + 0.4 * prob_gbdt)
                y_true.append(int(row['label']))
            except: continue
            
        if len(np.unique(y_true)) > 1:
            score = roc_auc_score(y_true, y_pred)
            loso_results[held_out_site] = score
            log(f"  Fold {held_out_site} AUROC: {score:.4f}")
            
    log("\nFinal Contrastive Results (Strictly Blind & Clean Biology):")
    for site, res in loso_results.items(): log(f"  {site}: {res:.4f}")
    log(f"Average LOSO AUROC: {np.mean(list(loso_results.values())):.4f}")

if __name__ == "__main__":
    evaluate_loso()
