"""
MIT License

Copyright (c) 2026
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import argparse

def train_baseline(X, y, groups):
  """Trains Logistic Regression with L1 penalty and scaling."""
  cv = StratifiedGroupKFold(n_splits=5)
  scores = []

  for train_idx, val_idx in cv.split(X, y, groups):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = Pipeline([
      ('scaler', StandardScaler()),
      ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    scores.append(roc_auc_score(y_val, probs))

  final_model = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
  ])
  final_model.fit(X, y)
  coefs = pd.Series(final_model.named_steps['clf'].coef_[0], index=X.columns)
  print("\nTop 10 Positive Features (Predicting CI):")
  print(coefs.sort_values(ascending=False).head(10))
  print("\nTop 10 Negative Features (Predicting Healthy):")
  print(coefs.sort_values(ascending=True).head(10))
  return np.mean(scores), np.std(scores)

def train_gbdt(X, y, groups):
  """Trains Histogram-based Gradient Boosting."""
  cv = StratifiedGroupKFold(n_splits=5)
  scores = []
  for train_idx, val_idx in cv.split(X, y, groups):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    scores.append(roc_auc_score(y_val, probs))
  return np.mean(scores), np.std(scores)

def train_loso(X, y, sites):
  """Trains using Leave-One-Site-Out cross-validation."""
  logo = LeaveOneGroupOut()
  scores = []
  print("\n" + "-"*30 + "\nLEAVE-ONE-SITE-OUT (LOSO) CV\n" + "-"*30)
  for train_idx, val_idx in logo.split(X, y, sites):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    site_out = sites.iloc[val_idx].unique()[0]
    
    # Check if we have both classes in the val set
    if len(np.unique(y_val)) < 2:
        print(f"Skipping {site_out} - only one class in test set.")
        continue

    model = Pipeline([
      ('scaler', StandardScaler()),
      ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"Held out Site: {site_out:10} | AUROC: {auc:.4f}")
    scores.append(auc)
  return np.mean(scores), np.std(scores)

def check_site_leakage(X, sites):
  """Checks if features can predict the site and identifies top leakers."""
  print("\n" + "-"*30 + "\nSITE PREDICTABILITY CHECK\n" + "-"*30)
  model = HistGradientBoostingClassifier(random_state=42)
  scores = cross_val_score(model, X, sites, cv=3)
  print(f"Site Prediction Accuracy: {np.mean(scores):.4f} (Chance: {1/len(np.unique(sites)):.4f})")
  
  rf = RandomForestClassifier(n_estimators=100, random_state=42)
  rf.fit(X, sites)
  importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
  print("\nTop 10 Site-Leaking Features (Hospital Signatures):")
  print(importances.head(10))
  return importances.index[:20].tolist()

def normalize_within_sites(X, sites):
  """Performs Quantile Normalization independently for each site."""
  X_norm = X.copy().astype(float)
  for site in sites.unique():
    mask = (sites == site)
    if mask.sum() < 10: continue
    site_data = X.loc[mask].astype(float)
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(site_data), 100), random_state=42)
    X_norm.loc[mask] = qt.fit_transform(site_data)
  return X_norm.fillna(0)

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--feature_file", default="features.csv")
  args = parser.parse_args()
  
  if not os.path.exists(args.feature_file):
    print(f"Feature file {args.feature_file} not found.")
    exit(1)
    
  df = pd.read_csv(args.feature_file)
  df = df.dropna(subset=['Cognitive_Impairment'])
  df['Cognitive_Impairment'] = df['Cognitive_Impairment'].map({'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0})
  df = df.dropna(subset=['Cognitive_Impairment'])
  df['Cognitive_Impairment'] = df['Cognitive_Impairment'].astype(int)

  drop_cols = ['Cognitive_Impairment', 'PatientID', 'SiteID', 'BDSPPatientID', 'BidsFolder', 'CreationTime', 'Last_Known_Visit_Date', 'SessionID']
  y = df['Cognitive_Impairment']
  sites = df['SiteID']
  X = df.drop(columns=[c for c in drop_cols if c in df.columns])
  X = pd.get_dummies(X, columns=[c for c in ['Sex', 'Race', 'Ethnicity'] if c in X.columns], drop_first=True)
  X = X.select_dtypes(include=[np.number]).fillna(0).astype(float)
  
  X_norm = normalize_within_sites(X, sites)
  
  cols_to_drop = []
  for site in sites.unique():
    site_vars = X.loc[sites == site].std()
    cols_to_drop.extend(site_vars[site_vars == 0].index.tolist())
  
  X_norm = X_norm.drop(columns=list(set(cols_to_drop)))
  groups = df['PatientID']

  # Group Analysis
  psg_cols = [c for c in X_norm.columns if any(p in c for p in ['rel_power', 'slowing_ratio', 'SPO2_', 'RESP_', 'ECG_'])]
  demo_cols = [c for c in X_norm.columns if c not in psg_cols and 'caisr' not in c]
  
  # NEW: Robust Feature Selection (Include the new deep biomarkers)
  robust_eeg_cols = [c for c in X_norm.columns if any(p in c for p in ['rel_power', 'slowing_ratio', '_SWA', '_SO']) and 'SPO2' not in c and 'RESP' not in c]
  robust_hrv_cols = [c for c in X_norm.columns if 'ECG_RMSSD' in c]
  robust_cols = robust_eeg_cols + robust_hrv_cols + ([c for c in X_norm.columns if 'Age' in c])

  print("\n" + "="*30 + "\nFINAL ROBUST MODEL EVALUATION\n" + "="*30)
  feature_groups = {
    "Full Model": X_norm.columns.tolist(),
    "Robust EEG+Age+HRV": robust_cols,
    "CAISR Only": [c for c in X_norm.columns if 'caisr' in c or any(p in c for p in ['TST', 'Efficiency', 'Index', 'AHI', 'pct_'])]
  }

  for name, cols in feature_groups.items():
    if not cols: continue
    # 1. CI Prediction Performance
    mean_auc, std_auc = train_gbdt(X_norm[cols], y, groups)
    
    # 2. Site Leakage
    model_site = HistGradientBoostingClassifier(random_state=42)
    site_acc = np.mean(cross_val_score(model_site, X_norm[cols], sites, cv=3))
    
    print(f"{name:20} | CI AUROC: {mean_auc:.4f} | Site Accuracy: {site_acc:.4f} ({len(cols)} feats)")
    
    # Identify the 'snitch' in this specific group if accuracy is high
    if site_acc > 0.50:
      rf = RandomForestClassifier(n_estimators=50, random_state=42)
      rf.fit(X_norm[cols], sites)
      top_snitch = pd.Series(rf.feature_importances_, index=cols).idxmax()
      print(f"      -> Top Snitch: {top_snitch}")

  print("\nDetailed LOSO on Robust Model:")
  loso_mean, loso_std = train_loso(X_norm[robust_cols], y, sites)
  print(f"Robust Average LOSO AUROC: {loso_mean:.4f} +/- {loso_std:.4f}")

  check_site_leakage(X_norm, sites)
