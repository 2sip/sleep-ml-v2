"""
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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

# def train_lgbm(X, y, groups):
#   ...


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

  print("Training Baseline (Logistic Regression L1)...")
  lr_mean, lr_std = train_baseline(X, y, groups)
  print(f"Baseline AUROC: {lr_mean:.4f} +/- {lr_std:.4f}")
  
  # print("\nTraining LightGBM...")
  # lgbm_mean, lgbm_std = train_lgbm(X, y, groups)
  # print(f"LightGBM AUROC: {lgbm_mean:.4f} +/- {lgbm_std:.4f}")
