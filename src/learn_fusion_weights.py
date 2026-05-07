import os, numpy as np, pandas as pd, torch, joblib, sys
from sklearn.linear_model import LogisticRegression
from .deep_models import HybridFusionClassifier

def learn_weights():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v20_hybrid"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    
    # 1. Load Data
    df = pd.read_csv(os.path.join(data_folder, "demographics.csv")).set_index('BidsFolder')
    feat_df = pd.read_csv(os.path.join(base_model_folder, "temp_features.csv")).set_index('BidsFolder').fillna(0)
    
    # 2. Get GBDT Baseline
    gbdt_data = joblib.load(os.path.join(base_model_folder, 'gbdt_baseline.sav'))
    gbdt = gbdt_data['gbdt']
    feat_names = gbdt_data['feature_names']
    
    sites = df['SiteID'].unique()
    oof_data = []
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    
    print("Generating OOF predictions for Stacking...")
    for held_out_site in sites:
        fold_dir = os.path.join(base_model_folder, f"fold_{held_out_site}")
        if not os.path.exists(os.path.join(fold_dir, 'hybrid_model.pt')):
            print(f"Skipping fold {held_out_site} - no model found.")
            continue
            
        # Load DNN for this fold
        meta = torch.load(os.path.join(fold_dir, 'hybrid_model.pt'), map_location=device, weights_only=False)
        model = HybridFusionClassifier(meta['n_channels'], meta['n_handcrafted'], meta['n_sites']).to(device)
        model.load_state_dict(meta['model_state_dict'])
        model.eval()
        
        val_df = df[df['SiteID'] == held_out_site]
        
        for b_folder, row in val_df.iterrows():
            try:
                # DNN Prediction
                segments = np.load(os.path.join(cache_folder, f"{b_folder}.npy"))
                signal = torch.tensor(segments[0], dtype=torch.float32).unsqueeze(0).to(device)
                
                h_row = feat_df.loc[b_folder]
                if isinstance(h_row, pd.DataFrame): h_row = h_row.iloc[0]
                
                # Cleanup handcrafted features for DNN (Deep Feature Expert input)
                # Note: This logic must match SleepDeepDataset._package_sample
                h_dnn = h_row.drop(["label", "Cognitive_Impairment", "SessionID", "SiteID", "BDSPPatientID", "CreationTime", "Time_to_Event", "Last_Known_Visit_Date", "Time_to_Last_Visit"], errors="ignore")
                h_dnn_tensor = torch.tensor(h_dnn.values.astype(np.float32), dtype=torch.float32).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    logit, _ = model(signal, h_dnn_tensor)
                    prob_dnn = torch.sigmoid(logit).item()
                
                # GBDT Prediction (using the shared global baseline or could use fold baseline)
                # v19 results showed GBDT is stable, so global baseline is fine for weight learning.
                h_gbdt = h_row.reindex(feat_names, fill_value=0).values.reshape(1, -1)
                prob_gbdt = gbdt.predict_proba(h_gbdt)[0][1]
                
                label = 1 if str(row['Cognitive_Impairment']).strip().lower() in ['true', '1'] else 0
                
                oof_data.append({'prob_dnn': prob_dnn, 'prob_gbdt': prob_gbdt, 'label': label})
            except Exception as e:
                continue
                
    if not oof_data:
        print("Error: No OOF data collected.")
        return

    oof_df = pd.DataFrame(oof_data)
    X = oof_df[['prob_dnn', 'prob_gbdt']].values
    y = oof_df['label'].values
    
    # Fit Meta-Model
    meta_clf = LogisticRegression(C=1.0)
    meta_clf.fit(X, y)
    
    coef = meta_clf.coef_[0]
    intercept = meta_clf.intercept_[0]
    
    print("\n--- OPTIMAL STACKING PARAMETERS ---")
    print(f"DNN Weight (coeff):  {coef[0]:.4f}")
    print(f"GBDT Weight (coeff): {coef[1]:.4f}")
    print(f"Bias (intercept):    {intercept:.4f}")
    
    # Save for team_code.py
    ensemble_meta = {
        'dnn_weight': coef[0],
        'gbdt_weight': coef[1],
        'bias': intercept,
        'is_learned': True
    }
    joblib.dump(ensemble_meta, os.path.join(base_model_folder, "learned_ensemble_weights.sav"))
    print(f"\nSaved learned weights to {os.path.join(base_model_folder, 'learned_ensemble_weights.sav')}")

if __name__ == "__main__":
    learn_weights()
