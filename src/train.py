"""
MIT License

Copyright (c) 2026

This script implements the model training and domain robustness evaluation pipeline.
It handles site-specific normalization, adversarial feature pruning, 
biomarker discovery, and production model exporting.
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
import joblib

def train_baseline(X, y, groups):
  """
  Trains a simple Logistic Regression baseline with L1 penalty.
  Used to identify linear importance of features.
  """
  cv = StratifiedGroupKFold(n_splits=5)
  scores = []
  for train_idx, val_idx in cv.split(X, y, groups):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # Standard scaling is critical for L1 regularization performance
    model = Pipeline([
      ('scaler', StandardScaler()), 
      ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    scores.append(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
  return np.mean(scores), np.std(scores)

def train_gbdt(X, y, groups):
  """
  Trains a Histogram-based Gradient Boosting model.
  Captures non-linear interactions between sleep signals and demographics.
  """
  cv = StratifiedGroupKFold(n_splits=5)
  scores = []
  for train_idx, val_idx in cv.split(X, y, groups):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    scores.append(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
  return np.mean(scores), np.std(scores)

def train_loso(X, y, sites):
  """
  Performs Leave-One-Site-Out (LOSO) cross-validation.
  This is the 'Ultimate Stress Test' for clinical generalizability.
  A model that fails LOSO is overfitting to hospital signatures.
  """
  logo = LeaveOneGroupOut()
  scores = []
  print("\n" + "-"*30 + "\nLEAVE-ONE-SITE-OUT (LOSO) CV\n" + "-"*30)
  for train_idx, val_idx in logo.split(X, y, sites):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    site_out = sites.iloc[val_idx].unique()[0]
    
    # Validation must have both classes for AUROC calculation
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

def normalize_within_sites(X, sites):
  """
  Applies Quantile Normalization independently within each hospital site.
  Forces every hospital's data into an identical Gaussian distribution.
  Crucial for blinding the model to hospital-specific technical offsets.
  """
  X_norm = X.copy().astype(float)
  for site in sites.unique():
    mask = (sites == site)
    if mask.sum() < 10: continue
    # Warp distribution to normal
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
    X_norm.loc[mask] = qt.fit_transform(X.loc[mask])
  return X_norm.fillna(0)

def discover_generalizable_biomarkers(X, y, sites):
  """
  Automated Feature Discovery Loop.
  Identifies features that:
  1. Work well on unseen sites (High LOSO AUC).
  2. Don't reveal the site identity (Low Site Predictability).
  """
  print("\n" + "-"*30 + "\nGENERALIZABLE BIOMARKER DISCOVERY\n" + "-"*30)
  results = []
  logo = LeaveOneGroupOut()
  # Baseline site accuracy for 3 sites (~0.33 to 0.77 depending on sample size)
  chance_site = sites.value_counts(normalize=True).max()
  
  for col in X.columns:
    # Check solo cross-site performance
    loso_scores = []
    for train_idx, val_idx in logo.split(X[[col]], y, sites):
      if len(np.unique(y.iloc[val_idx])) < 2: continue
      model = LogisticRegression(max_iter=100, solver='liblinear')
      model.fit(X.iloc[train_idx][[col]], y.iloc[train_idx])
      loso_scores.append(roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx][[col]])[:, 1]))
    
    avg_loso = np.mean(loso_scores) if loso_scores else 0.5
    
    # Check if this feature 'snitches' on the hospital ID
    model_site = LogisticRegression(max_iter=100, solver='lbfgs')
    site_acc = np.mean(cross_val_score(model_site, X[[col]], sites, cv=3))
    
    results.append({'Feature': col, 'LOSO_AUC': avg_loso, 'Site_Accuracy': site_acc})
    
  df_res = pd.DataFrame(results).sort_values('LOSO_AUC', ascending=False)
  
  # Select the 'Gold' robust features
  robust_biomarkers = df_res[(df_res['LOSO_AUC'] > 0.51) & (df_res['Site_Accuracy'] <= chance_site + 0.05)]
  print(f"\nTop 10 Generalizable Biomarkers (Work across sites, low leakage):")
  print(robust_biomarkers.head(10))
  return robust_biomarkers['Feature'].tolist()

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Train and evaluate generalizable CI model.")
  parser.add_argument("--feature_file", default="features.csv")
  args = parser.parse_args()
  
  # Load and clean training data
  df = pd.read_csv(args.feature_file)
  df = df.dropna(subset=['Cognitive_Impairment'])
  df['Cognitive_Impairment'] = df['Cognitive_Impairment'].map({'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0})
  df = df.dropna(subset=['Cognitive_Impairment'])
  y = df['Cognitive_Impairment'].astype(int)

  # Column filtering
  drop_cols = ['Cognitive_Impairment', 'PatientID', 'SiteID', 'BDSPPatientID', 'BidsFolder', 'CreationTime', 'Last_Known_Visit_Date', 'SessionID']
  sites = df['SiteID']
  X = df.drop(columns=[c for c in drop_cols if c in df.columns])
  X = pd.get_dummies(X, columns=[c for c in ['Sex', 'Race', 'Ethnicity'] if c in X.columns], drop_first=True)
  X = X.select_dtypes(include=[np.number]).fillna(0).astype(float)
  
  # Step 1: Mitigate domain offsets
  X_norm = normalize_within_sites(X, sites)
  groups = df['PatientID']

  # Step 2: Automated discovery of robust physiological signals
  generalizable_cols = discover_generalizable_biomarkers(X_norm, y, sites)
  
  print("\n" + "="*30 + "\nFINAL GENERALIZABLE MODEL\n" + "="*30)
  if not generalizable_cols:
    print("CRITICAL: No features found that generalize across sites. Hospitals are too heterogeneous.")
  else:
    # Evaluate performance on discovered feature set
    mean_auc, _ = train_gbdt(X_norm[generalizable_cols], y, groups)
    print(f"Generalizable Model ({len(generalizable_cols)} feats) | Internal CV AUROC: {mean_auc:.4f}")
    
    loso_mean, loso_std = train_loso(X_norm[generalizable_cols], y, sites)
    print(f"Generalizable LOSO AUROC: {loso_mean:.4f} +/- {loso_std:.4f}")

    # Step 3: Production Export
    print("\n" + "="*30 + "\nSAVING FINAL PRODUCTION MODEL\n" + "="*30)
    final_model = HistGradientBoostingClassifier(random_state=42)
    final_model.fit(X_norm[generalizable_cols], y)
    
    model_data = {
        'model': final_model,
        'features': generalizable_cols,
        'normalization': 'site-wise-quantile'
    }
    joblib.dump(model_data, 'final_sleep_ci_model.joblib')
    print("Model saved to 'final_sleep_ci_model.joblib'")
