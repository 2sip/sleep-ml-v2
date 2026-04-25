"""
MIT License

Copyright (c) 2026
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
import argparse

def train_baseline(X, y, groups):
  """Trains Logistic Regression with L1 penalty and scaling."""
  cv = StratifiedGroupKFold(n_splits=5)
  scores = []

  for train_idx, val_idx in cv.split(X, y, groups):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # Pipeline handles scaling automatically during cross-validation
    model = Pipeline([
      ('scaler', StandardScaler()),
      ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
    ])
    
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_val)[:, 1]
    scores.append(roc_auc_score(y_val, probs))

  # Final fit on all data to show top features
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
  """Trains Histogram-based Gradient Boosting (LightGBM-like)."""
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

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, LeaveOneGroupOut

def train_loso(X, y, sites):
  """Trains using Leave-One-Site-Out cross-validation."""
  logo = LeaveOneGroupOut()
  scores = []
  
  print("\n" + "-"*30)
  print("LEAVE-ONE-SITE-OUT (LOSO) CV")
  print("-"*30)

  for train_idx, val_idx in logo.split(X, y, sites):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    site_out = sites.iloc[val_idx].unique()[0]
    
    model = Pipeline([
      ('scaler', StandardScaler()),
      ('clf', LogisticRegression(l1_ratio=1.0, solver='liblinear', max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, probs)
    print(f"Held out Site: {site_out:10} | AUROC: {auc:.4f}")
    scores.append(auc)
    
  return np.mean(scores), np.std(scores)

def check_site_leakage(X, sites):
  """Checks if features can predict the site (Domain Leakage)."""
  print("\n" + "-"*30)
  print("SITE PREDICTABILITY CHECK")
  print("-"*30)
  
  # Predict SiteID instead of CI
  model = HistGradientBoostingClassifier(random_state=42)
  cv = GroupKFold(n_splits=3)
  
  # Site prediction AUROC (multiclass handling simplified to accuracy here)
  from sklearn.model_selection import cross_val_score
  scores = cross_val_score(model, X, sites, cv=3)
  print(f"Site Prediction Accuracy: {np.mean(scores):.4f} (Chance: {1/len(np.unique(sites)):.4f})")
  print("High accuracy means features are site-dependent.")

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--feature_file", default="features.csv")
  args = parser.parse_args()
  
  if not os.path.exists(args.feature_file):
    print(f"Feature file {args.feature_file} not found. Please run feature extraction first.")
    exit(1)
    
  df = pd.read_csv(args.feature_file)
  
  # Filter rows with missing target
  df = df.dropna(subset=['Cognitive_Impairment'])
  
  # Ensure target is discrete (0/1) for classification
  df['Cognitive_Impairment'] = df['Cognitive_Impairment'].map({'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0})
  df = df.dropna(subset=['Cognitive_Impairment'])
  df['Cognitive_Impairment'] = df['Cognitive_Impairment'].astype(int)

  if len(df['Cognitive_Impairment'].unique()) < 2:
    print("Error: Only one class found in target variable. Training requires at least two classes.")
    exit(1)

  # Drop non-predictive/leaky/procedural columns
  drop_cols = [
    'Cognitive_Impairment', 'PatientID', 'SiteID', 'BDSPPatientID', 
    'BidsFolder', 'CreationTime', 'Last_Known_Visit_Date', 'SessionID'
  ]
  
  # Prepare Features
  y = df['Cognitive_Impairment']
  X = df.drop(columns=[c for c in drop_cols if c in df.columns])
  
  # Encode Categorical Features
  cat_cols = ['Sex', 'Race', 'Ethnicity']
  X = pd.get_dummies(X, columns=[c for c in cat_cols if c in X.columns], drop_first=True)
  
  # Filter to numeric features only and handle NaNs
  X = X.select_dtypes(include=[np.number]).fillna(0)
  
  groups = df['PatientID']
  
  print(f"Training on {len(df)} samples with {X.shape[1]} features.")
  print(f"Target distribution:\n{y.value_counts()}")
  
  # Sanity check Age correlation
  if 'Age' in X.columns:
    age_corr = np.corrcoef(X['Age'], y)[0, 1]
    print(f"Correlation between Age and CI: {age_corr:.4f}")

  # Define feature groups for ablation
  psg_cols = [c for c in X.columns if any(p in c for p in ['rel_power', 'slowing_ratio'])]
  caisr_cols = [c for c in X.columns if any(p in c for p in ['caisr', 'TST', 'Efficiency', 'Index', 'AHI', 'pct_'])]
  demo_cols = [c for c in X.columns if c not in psg_cols and c not in caisr_cols]
  
  # Fine-grained demographics
  age_cols = [c for c in demo_cols if 'Age' in c]
  bmi_cols = [c for c in demo_cols if 'BMI' in c]

  ablations = {
    "Full Model": X.columns.tolist(),
    "PSG Only": psg_cols,
    "CAISR Only": caisr_cols,
    "Demographics Only": demo_cols,
    "Age Only": age_cols,
    "BMI Only": bmi_cols,
    "PSG + Age (No BMI)": psg_cols + age_cols,
    "PSG + Demographics": psg_cols + demo_cols,
    "PSG + CAISR": psg_cols + caisr_cols,
  }

  print("\n" + "="*30)
  print("RUNNING ABLATION STUDY")
  print("="*30)

  results = []
  for name, cols in ablations.items():
    if not cols:
      continue
    X_sub = X[cols]
    mean, std = train_gbdt(X_sub, y, groups)
    print(f"{name:20} | AUROC: {mean:.4f} +/- {std:.4f} ({len(cols)} features)")
    results.append({"Model": name, "AUROC": mean})

  print("\n" + "="*30)
  print("Detailed Baseline (Logistic Regression) on Full Model:")
  lr_mean, lr_std = train_baseline(X, y, groups)
  print(f"Baseline AUROC: {lr_mean:.4f} +/- {lr_std:.4f}")

  # Site Robustness Checks
  sites = df['SiteID']
  loso_mean, loso_std = train_loso(X, y, sites)
  print(f"\nAverage LOSO AUROC: {loso_mean:.4f} +/- {loso_std:.4f}")
  
  check_site_leakage(X, sites)
