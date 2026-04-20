# Experiment 5: Handling Imbalanced Datasets using SMOTE

**Aim:** To analyze a highly multi-dimensional dataset, understand the implications of class imbalance, and implement various Synthetic Minority Over-sampling Technique (SMOTE) algorithms to improve the classification performance of a machine learning model.

---

## 1. Theory

### What is Class Imbalance?
Class imbalance occurs when the number of instances belonging to one class significantly outnumbers the instances of other classes within a dataset. Machine learning algorithms, by default, are designed to maximize overall accuracy. In an imbalanced dataset, the model might become heavily biased toward the "Majority" class to minimize errors, effectively ignoring the "Minority" classes and resulting in poor predictive performance for the underrepresented data.

### What is SMOTE?
**SMOTE** (Synthetic Minority Over-sampling Technique) is a powerful statistical technique designed to overcome the class imbalance problem. Instead of simply duplicating existing minority observations (which leads to overfitting), SMOTE generates new, synthetic data points. It does this by randomly selecting a minority class observation, finding its *k*-nearest minority neighbors, and interpolating new data points along the line segments connecting them in the feature space.

### SMOTE Variations Compared
In this experiment, we evaluated the following data balancing variations:
1. **Original (No Resampling):** Baseline dataset with its natural class imbalance.
2. **Standard SMOTE:** The classic algorithm interpolating points between all minority neighbors.
3. **BorderlineSMOTE:** A variant that focuses selectively on minority samples that are located near the decision boundary (the "border" between different classes), as these are the hardest to classify correctly.
4. **SVMSMOTE:** Uses a Support Vector Machine (SVM) algorithm to identify the support vectors (decision boundaries) and generates synthetic points primarily around these vectors to solidify the classification boundaries.
5. **ADASYN (Adaptive Synthetic):** Similar to SMOTE, but dynamically shifts the focus of the data generation toward minority samples that are significantly harder for the classifier to learn.

### Dataset Overview
The dataset utilized is **`HAR_fused_normalized (1).csv`** (Human Activity Recognition). 
- **Features:** It contains **3,063** rows and **898** columns of Z-score standardized sensor features (like accelerometer and gyroscope readings over sliding time windows).
- **Target:** The variable `activity_id` acts as the target, distinguishing between 10 unique physical activities.
- **Why it needed SMOTE:** Upon analyzing the target class distribution, Activity 2 appeared 507 times, while Activity 5 appeared only 147 times. This roughly 3.4:1 ratio causes the Random Forest classifier to prioritize dominant activities, failing to consistently recognize underrepresented human motions.

---

## 2. Code Implementation

```python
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
    if 'activity_id' in df.columns:
        target_col = 'activity_id'
    else:
        target_col = df.columns[-1]
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Class distribution before SMOTE
    unique, counts = np.unique(y, return_counts=True)
    print("Class distribution before:", dict(zip(unique, counts)))
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    results = {}
    
    # Define techniques
    techniques = {
        'Original': None,
        'SMOTE': SMOTE(random_state=42),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42),
        'SVMSMOTE': SVMSMOTE(random_state=42),
        'ADASYN': ADASYN(random_state=42)
    }
    
    # Standard Model Evaluator
    model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    
    for name, sampler in techniques.items():
        print(f"\n--- {name} ---")
        start_time = time.time()
        
        if sampler is None:
            X_res, y_res = X_train, y_train
        else:
            try:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
            except Exception as e:
                print(f"Failed to apply {name}: {e}")
                continue
        
        # Train and Evaluate
        model.fit(X_res, y_res)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        elapsed = time.time() - start_time
        print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}, Time: {elapsed:.2f}s")
        
        results[name] = {'Accuracy': acc, 'F1_Score': f1, 'Time_Seconds': elapsed}

if __name__ == "__main__":
    main()
```

---

## 3. Results & Conclusion

### Inferences:
1. **ADASYN Exclusion:** In the given HAR dataset architecture, ADASYN failed during neighbor calculations because certain clusters in minority domains lacked nearest neighbors belonging to the majority class (generating zero-division NaN cases). Thus, highly localized/sparse distributions sometimes conflict with adaptive density algorithms.
2. **Original Imbalanced Data:** Utilizing the native dataset without synthetic interpolation yielded a baseline accuracy of **~82.26%**, constrained significantly by minority-class misclassification.
3. **Complex Boundaries:** **BorderlineSMOTE** showed extremely marginal improvements (~82.59%), suggesting that for this specific dataset, targeting only the decision borders wasn't sufficient for the Random Forest trees to robustly isolate complex features.
4. **Boundary Definitions:** Using Support Vector Machine boundaries via **SVMSMOTE** brought noticeable performance lifts (**~85.64%**), confirming that reinforcing sparse segments using SVM logic aids in generalized decision making.
5. **Standard SMOTE Dominance:** Standard **SMOTE** proved to be the most optimal resampling variant here, achieving an accuracy of **~88.90%**. By generating unified, synthetic features universally across all minority structures, the ensemble trees gained the generalized definitions necessary to classify highly complex sensor data equally, increasing the testing accuracy by heavily reinforcing under-represented human activities.
