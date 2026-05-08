import os, numpy as np, pandas as pd, torch, joblib, sys, time, shutil
from sklearn.metrics import roc_auc_score
from .train_hybrid import train_hybrid_model
from team_code import load_model, run_model, find_patients, HEADERS, DEMOGRAPHICS_FILE

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")
    sys.stdout.flush()

def evaluate_loso():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v21_mixer"
    
    # 1. Pre-extract features if not already cached
    persistent_feat_file = os.path.join(base_model_folder, "all_patients_features.csv")
    if not os.path.exists(persistent_feat_file):
        log("Extracting biomarkers for all patients...")
        from team_code import train_model
        # We'll temporarily hack train_model to save the file
        train_model(data_folder, base_model_folder, verbose=True)
        # Manually find the df and save it since train_model deletes it
        # Actually, let's just use the logic directly here to be safe
        
    feat_df = pd.read_csv(persistent_feat_file).fillna(0)
    feat_df = feat_df.set_index('BidsFolder')
    
    sites = feat_df['SiteID'].unique()
    loso_results = {}
    
    for held_out_site in sites:
        log(f"--- LOSO Fold: Holding out {held_out_site} ---")
        fold_dir = os.path.join(base_model_folder, f"fold_{held_out_site}")
        os.makedirs(fold_dir, exist_ok=True)
        
        train_feat_path = os.path.join(fold_dir, "train_features.csv")
        feat_df[feat_df['SiteID'] != held_out_site].to_csv(train_feat_path)
        
        # Train Mixer
        train_hybrid_model(train_feat_path, fold_dir, epochs=100, verbose=False)
        
        # Copy GBDT from base run
        shutil.copy(os.path.join(base_model_folder, "gbdt.sav"), os.path.join(fold_dir, "gbdt.sav"))
        
        # Evaluate
        model_dict = load_model(fold_dir, verbose=False)
        val_df = feat_df[feat_df['SiteID'] == held_out_site]
        
        y_true, y_pred = [], []
        patients = find_patients(os.path.join(data_folder, DEMOGRAPHICS_FILE))
        val_patients = [p for p in patients if p[HEADERS['site_id']] == held_out_site]
        
        for record in val_patients:
            try:
                b_folder = record[HEADERS['bids_folder']]
                label = val_df.loc[b_folder]['label']
                if isinstance(label, pd.Series): label = label.iloc[0]
                
                _, prob = run_model(model_dict, record, data_folder, verbose=False)
                y_true.append(int(label))
                y_pred.append(prob)
            except: continue
            
        if len(np.unique(y_true)) > 1:
            score = roc_auc_score(y_true, y_pred)
            loso_results[held_out_site] = score
            log(f"  Fold {held_out_site} AUROC: {score:.4f}")
            
    log("\nFinal Mixer LOSO Results:")
    for site, res in loso_results.items(): log(f"  {site}: {res:.4f}")
    log(f"Average LOSO AUROC: {np.mean(list(loso_results.values())):.4f}")

if __name__ == "__main__":
    evaluate_loso()
