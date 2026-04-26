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
    scores.append(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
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
    scores.append(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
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
    if len(np.unique(y_val)) < 2: continue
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
  """Performs Quantile Normalization independently for each site."""
  X_norm = X.copy().astype(float)
  for site in sites.unique():
    mask = (sites == site)
    if mask.sum() < 10: continue
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
    X_norm.loc[mask] = qt.fit_transform(X.loc[mask])
  return X_norm.fillna(0)

def get_hospital_blind_features(X, sites, threshold=0.45):
  """Identifies features that are 'blind' to the hospital ID."""
  print(f"\nScanning for Site Snitches (Threshold Accuracy: {threshold})...")
  blind_cols = []
  for col in X.columns:
    # Use 'lbfgs' as it supports multiclass site prediction
    model = LogisticRegression(max_iter=200, solver='lbfgs')
    score = np.mean(cross_val_score(model, X[[col]], sites, cv=3))
    if score <= threshold:
      blind_cols.append(col)
  print(f"Fired {len(X.columns) - len(blind_cols)} snitches. {len(blind_cols)} features remain hospital-blind.")
  return blind_cols

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--feature_file", default="features.csv")
  args = parser.parse_args()
  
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
  groups = df['PatientID']

  # ADVERSARIAL PRUNING: Only keep features that can't predict the hospital
  blind_cols = get_hospital_blind_features(X_norm, sites)
  X_blind = X_norm[blind_cols]

  # Grouping for Evaluation
  robust_cols = [c for c in X_blind.columns if any(p in c for p in ['rel_power', 'slowing_ratio', '_SWA', '_SO', 'Age', 'RMSSD'])]

  print("\n" + "="*30 + "\nFINAL ROBUST MODEL EVALUATION\n" + "="*30)
  if not robust_cols:
    print("WARNING: All robust biomarkers were pruned as site-snitches! Relaxing threshold or check features.")
  
  for name, cols in {"Full Model (Original)": X_norm.columns.tolist(), "Blind Robust Model": robust_cols}.items():
    if not cols: 
      print(f"{name:25} | Skipping (No features remaining)")
      continue
    mean_auc, _ = train_gbdt(X_norm[cols], y, groups)
    site_acc = np.mean(cross_val_score(HistGradientBoostingClassifier(random_state=42), X_norm[cols], sites, cv=3))
    print(f"{name:25} | CI AUROC: {mean_auc:.4f} | Site Accuracy: {site_acc:.4f} ({len(cols)} feats)")

  if robust_cols:
    print("\nStress Testing Blind Robust Model (EEG + Age):")
    loso_mean, loso_std = train_loso(X_blind[robust_cols], y, sites)
    print(f"Blind LOSO AUROC: {loso_mean:.4f} +/- {loso_std:.4f}")
  else:
    print("\nCannot run LOSO: No features remain in the Blind Robust Model.")
