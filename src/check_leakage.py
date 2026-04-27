import pandas as pd
import numpy as np

def check_leakage(file_path):
    df = pd.read_csv(file_path)
    df = df.dropna(subset=['Cognitive_Impairment'])
    
    # Convert target to int
    y = df['Cognitive_Impairment'].astype(int)
    
    # Select numeric features only (same as training)
    X = df.drop(columns=['Cognitive_Impairment', 'PatientID', 'SiteID'])
    X = X.select_dtypes(include=[np.number]).fillna(0)
    
    # Calculate correlation
    correlations = X.corrwith(y).sort_values(ascending=False)
    
    print("Top 10 features correlated with Cognitive_Impairment:")
    print(correlations.head(10))
    print("\nBottom 10 features correlated with Cognitive_Impairment:")
    print(correlations.tail(10))

if __name__ == "__main__":
    check_leakage("features.csv")
