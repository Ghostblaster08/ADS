import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, SVMSMOTE, ADASYN
import json
import warnings
warnings.filterwarnings('ignore')

def main():
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv("HAR_fused_normalized (1).csv")
    
    # Identify target column
    # Typically in HAR datasets, target column is 'Activity' or the last column
    if 'Activity' in df.columns:
        target_col = 'Activity'
    else:
        target_col = df.columns[-1]
    
    print(f"Target column detected as: {target_col}")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Class distribution before SMOTE
    unique, counts = np.unique(y, return_counts=True)
    dist = dict(zip(unique, counts))
    print("Class distribution before:", dist)
    
    # Train test split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Dictionary to store results
    results = {}
    
    # Define techniques
    techniques = {
        'Original': None,
        'SMOTE': SMOTE(random_state=42),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42),
        'SVMSMOTE': SVMSMOTE(random_state=42),
        'ADASYN': ADASYN(random_state=42)
    }
    
    # Standard Model
    model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    
    print("Starting experiments...")
    for name, sampler in techniques.items():
        print(f"\n--- {name} ---")
        start_time = time.time()
        
        if sampler is None:
            X_res, y_res = X_train, y_train
        else:
            print(f"Applying {name}...")
            # If the dataset is large, this might take time.
            try:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
            except Exception as e:
                print(f"Failed to apply {name}: {e}")
                continue
        
        uniq, cnts = np.unique(y_res, return_counts=True)
        print(f"Resampled distribution: {dict(zip(uniq, cnts))}")
        
        print("Training model...")
        model.fit(X_res, y_res)
        
        print("Evaluating model...")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}, Time: {elapsed:.2f}s")
        
        results[name] = {
            'Accuracy': acc,
            'F1_Score': f1,
            'Time_Seconds': elapsed,
            'Resampled_Size': int(len(y_res))
        }
        
    # Save results to JSON
    with open('smote_results.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    # Plot results
    plt.figure(figsize=(10, 6))
    names = list(results.keys())
    accuracies = [results[n]['Accuracy'] for n in names]
    
    sns.barplot(x=names, y=accuracies, palette='viridis')
    plt.title('Comparison of Accuracy across SMOTE Techniques')
    plt.ylabel('Accuracy')
    plt.ylim(min(accuracies) - 0.05, max(accuracies) + 0.05)
    plt.savefig('smote_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nExperiment completed successfully! Results saved.")

if __name__ == "__main__":
    main()
