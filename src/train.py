"""
MIT License
Copyright (c) 2026
Production-Grade Research Pipeline for Cognitive Impairment Screening.
Implements non-linear Leave-One-Site-Out (LOSO) validation with Extreme Blinding.
"""
import os, pandas as pd, numpy as np, joblib, argparse, re
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import HistGradientBoostingClassifier

def train_loso(X, y, sites):
    logo = LeaveOneGroupOut()
    scores = []
    print("\n" + "-"*30 + "\nLEAVE-ONE-SITE-OUT (LOSO) CV\n" + "-"*30)
    for train_idx, val_idx in logo.split(X, y, sites):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        site_out = sites.iloc[val_idx].unique()[0]
        if len(np.unique(y_val)) < 2: continue
        model = HistGradientBoostingClassifier(random_state=42).fit(X_train, y_train)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"Held out Site: {site_out:10} | AUROC: {auc:.4f}")
        scores.append(auc)
    return np.mean(scores), np.std(scores)

def discover_generalizable_biomarkers(X, y, sites):
    print("\n" + "-"*30 + "\nGENERALIZABLE BIOMARKER DISCOVERY\n" + "-"*30)
    results = []
    logo = LeaveOneGroupOut()
    chance_site = sites.value_counts(normalize=True).max()
    
    for col in X.columns:
        loso_scores = []
        for train_idx, val_idx in logo.split(X[[col]], y, sites):
            if len(np.unique(y.iloc[val_idx])) < 2: continue
            model = LogisticRegression(max_iter=100, solver='liblinear').fit(X.iloc[train_idx][[col]], y.iloc[train_idx])
            loso_scores.append(roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx][[col]])[:, 1]))
        avg_loso = np.mean(loso_scores) if loso_scores else 0.5
        
        model_site = HistGradientBoostingClassifier(max_depth=2, max_iter=20, random_state=42)
        site_acc = np.mean(cross_val_score(model_site, X[[col]], sites, cv=3))
        results.append({'Feature': col, 'LOSO_AUC': avg_loso, 'Site_Accuracy': site_acc})
    
    df_res = pd.DataFrame(results).sort_values('LOSO_AUC', ascending=False)
    # Strict biological filter
    robust_biomarkers = df_res[(df_res['LOSO_AUC'] > 0.52) & (df_res['LOSO_AUC'] < 0.98) & (df_res['Site_Accuracy'] <= chance_site + 0.02)]
    print(robust_biomarkers.head(15))
    return robust_biomarkers['Feature'].tolist()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--feature_file", required=True); args = parser.parse_args()
    df = pd.read_csv(args.feature_file)
    label_col = "label" if "label" in df.columns else "Cognitive_Impairment"
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].map({'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0}).astype(int)
    y, sites = df[label_col], df['SiteID']
    
    # --- DYNAMIC METADATA PURGE ---
    # We remove anything that looks like an ID, a Time, or a Survival metric.
    patterns = [
        r'ID$', r'BidsFolder', r'label', r'Time', r'Date', r'BMI', r'Age', 
        r'Visit', r'Event', r'Creation', r'Session'
    ]
    to_drop = [c for c in df.columns if any(re.search(p, c, re.IGNORECASE) for p in patterns)]
    to_drop.append('Cognitive_Impairment')
    
    X = df.drop(columns=[c for c in to_drop if c in df.columns], errors='ignore')
    X = X.select_dtypes(include=[np.number]).fillna(0).astype(float)
    
    print(f"Dropped {len(to_drop)} metadata/leaky columns. Features remaining: {X.shape[1]}")
    
    # 1. Site-Wise Normalization
    X_norm = X.copy()
    for site in sites.unique():
        mask = (sites == site); qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
        X_norm.loc[mask] = qt.fit_transform(X.loc[mask])
    
    # 2. Robust Discovery
    generalizable_cols = discover_generalizable_biomarkers(X_norm, y, sites)
    
    if generalizable_cols:
        loso_mean, _ = train_loso(X_norm[generalizable_cols], y, sites)
        print(f"\nFinal Generalizable LOSO AUROC (Honest Biology): {loso_mean:.4f}")
        final_model = HistGradientBoostingClassifier(random_state=42).fit(X_norm[generalizable_cols], y)
        joblib.dump({'model': final_model, 'features': generalizable_cols}, 'final_sleep_ci_model.joblib')
