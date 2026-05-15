"""
MIT License
Copyright (c) 2026
Research Evaluation: Consensus LOSO Ensemble validation.
Verifies if an ensemble of site-blind experts generalizes better than a monolithic model.
"""
import os, pandas as pd, numpy as np, joblib, argparse
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import HistGradientBoostingClassifier

def evaluate_consensus_loso(feature_file):
    df = pd.read_csv(feature_file)
    label_col = "label" if "label" in df.columns else "Cognitive_Impairment"
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].map({'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0}).astype(int)
    y, sites = df[label_col], df['SiteID']
    
    # Use the gold biomarkers discovered earlier
    robust_features = ['Arousal_Index', 'Transitions_Per_Hour'] 
    # Add spectral features if they exist in this file
    spectral = [c for c in df.columns if 'slowing' in c or 'rel_power' in c]
    robust_features.extend(spectral[:5]) # Keep it small for robustness
    
    X = df[robust_features].select_dtypes(include=[np.number]).fillna(0).astype(float)
    
    logo = LeaveOneGroupOut()
    ensemble_scores = []
    
    print("\n" + "="*40)
    print("CONSENSUS LOSO ENSEMBLE EVALUATION")
    print("="*40)

    for train_idx, val_idx in logo.split(X, y, sites):
        X_train_full, X_test = X.iloc[train_idx], X.iloc[val_idx]
        y_train_full, y_test = y.iloc[train_idx], y.iloc[val_idx]
        sites_train_full = sites.iloc[train_idx]
        held_out_site = sites.iloc[val_idx].unique()[0]
        
        if len(np.unique(y_test)) < 2: continue

        # 1. Internal Site-Wise Normalization (Blind to Test Site)
        X_train_norm = X_train_full.copy()
        site_tfs = {}
        for s in sites_train_full.unique():
            mask = (sites_train_full == s)
            qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
            X_train_norm.loc[mask] = qt.fit_transform(X_train_full.loc[mask])
            site_tfs[s] = qt
        
        global_qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(X_train_full), 100), random_state=42).fit(X_train_full)

        # 2. Build the LOSO Ensemble for this fold
        ensemble = []
        inner_logo = LeaveOneGroupOut()
        for i_tr_idx, i_val_idx in inner_logo.split(X_train_norm, y_train_full, sites_train_full):
            expert = HistGradientBoostingClassifier(random_state=42).fit(X_train_norm.iloc[i_tr_idx], y_train_full.iloc[i_tr_idx])
            ensemble.append(expert)
        
        # 3. Inference on Test Site
        # Standardize test site using Global Transformer (since it's 'unseen' by site-specific ones)
        X_test_norm = global_qt.transform(X_test)
        
        # Consensus voting
        all_probs = []
        for expert in ensemble:
            all_probs.append(expert.predict_proba(X_test_norm)[:, 1])
        
        consensus_prob = np.mean(all_probs, axis=0)
        fold_auc = roc_auc_score(y_test, consensus_prob)
        
        print(f"Held out Site: {held_out_site:10} | Consensus AUROC: {fold_auc:.4f} ({len(ensemble)} experts)")
        ensemble_scores.append(fold_auc)

    print("-" * 40)
    print(f"Average Consensus LOSO AUROC: {np.mean(ensemble_scores):.4f} +/- {np.std(ensemble_scores):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--feature_file", required=True); args = parser.parse_args()
    evaluate_consensus_loso(args.feature_file)
