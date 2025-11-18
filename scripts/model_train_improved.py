#!/usr/bin/env python3
"""
IMPROVED EEG CLASSIFICATION MODEL
- Class imbalance solution with SMOTE
- More reliable accuracy with cross-validation
- Optimized hyperparameters
- Feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from imblearn.over_sampling import SMOTE
import pickle
import time
import warnings
warnings.filterwarnings('ignore')

def load_and_parse_data(csv_file):
    """Load and parse data from CSV"""
    print("Loading data...")
    
    df = pd.read_csv(csv_file, header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    print(f"{len(df)} records loaded")
    
    # Label mapping
    unique_labels = df['label_str'].unique()
    label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    class_to_label = {idx: label for label, idx in label_to_class.items()}
    
    print(f"\nClass distribution:")
    for label, class_id in sorted(label_to_class.items(), key=lambda x: x[1]):
        count = (df['label_str'] == label).sum()
        percentage = (count / len(df)) * 100
        print(f"   Class {class_id}: {count:4} records ({percentage:5.1f}%)")
    
    # Parse data
    X = []
    y = []
    
    print("\nParsing data...")
    for idx, row in df.iterrows():
        # Parse EEG data
        eeg_data = str(row['eeg_data']).strip('"').strip()
        if eeg_data.startswith('['):
            eeg_data = eeg_data[1:]
        if eeg_data.endswith(']'):
            eeg_data = eeg_data[:-1]
        
        eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
        
        if len(eeg_values) == 512:
            X.append(eeg_values)
            y.append(label_to_class[row['label_str']])
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"{len(X)} records parsed")
    print(f"   Shape: {X.shape}")
    
    return X, y, label_to_class, class_to_label

def extract_features(X):
    """Extract advanced features from EEG signals"""
    print("\nFeature engineering...")
    
    features_list = []
    
    for eeg_signal in X:
        features = []
        
        # 1. Original values
        features.extend(eeg_signal)
        
        # 2. Statistical features
        features.append(np.mean(eeg_signal))
        features.append(np.std(eeg_signal))
        features.append(np.median(eeg_signal))
        features.append(np.min(eeg_signal))
        features.append(np.max(eeg_signal))
        features.append(np.percentile(eeg_signal, 25))
        features.append(np.percentile(eeg_signal, 75))
        
        # 3. Signal change
        diff = np.diff(eeg_signal)
        features.append(np.mean(diff))
        features.append(np.std(diff))
        features.append(np.max(np.abs(diff)))
        
        # 4. Zero crossings
        zero_crossings = np.sum(np.diff(np.sign(eeg_signal - np.mean(eeg_signal))) != 0)
        features.append(zero_crossings)
        
        features_list.append(features)
    
    X_features = np.array(features_list)
    print(f"Feature shape: {X_features.shape}")
    
    return X_features

def train_model_with_cv(X, y, label_to_class):
    """Train model with cross-validation"""
    
    print("\n" + "="*80)
    print("MODEL TRAINING (with Cross-Validation)")
    print("="*80)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    
    # Normalization
    print("\nNormalization...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE (only to training data)
    print("\nClass balancing with SMOTE...")
    print("   Before:")
    for class_id in np.unique(y_train):
        count = (y_train == class_id).sum()
        print(f"      Class {class_id}: {count}")
    
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    
    print("   After:")
    for class_id in np.unique(y_train_balanced):
        count = (y_train_balanced == class_id).sum()
        print(f"      Class {class_id}: {count}")
    
    # Create model (better hyperparameters)
    print("\nCreating Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,           # More trees
        max_depth=20,               # Deeper trees
        min_samples_split=10,       # Reduce overfitting
        min_samples_leaf=4,         # Reduce overfitting
        max_features='sqrt',        # Less features per split
        class_weight='balanced',    # Class weights
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    # Cross-validation
    print("\n5-Fold Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, X_train_balanced, y_train_balanced, 
        cv=cv, scoring='balanced_accuracy', n_jobs=-1
    )
    
    print(f"   CV Scores: {cv_scores}")
    print(f"   CV Mean: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # Train final model
    print("\nTraining final model...")
    start_time = time.time()
    model.fit(X_train_balanced, y_train_balanced)
    train_time = time.time() - start_time
    print(f"Training completed ({train_time:.1f} seconds)")
    
    # Train accuracy (on balanced data)
    train_pred = model.predict(X_train_balanced)
    train_acc = balanced_accuracy_score(y_train_balanced, train_pred)
    print(f"\nTrain Balanced Accuracy: {train_acc*100:.2f}%")
    
    # Test accuracy (on original imbalanced data)
    test_pred = model.predict(X_test_scaled)
    test_acc = balanced_accuracy_score(y_test, test_pred)
    regular_acc = (test_pred == y_test).mean()
    
    print(f"Test Balanced Accuracy: {test_acc*100:.2f}%")
    print(f"Test Regular Accuracy: {regular_acc*100:.2f}%")
    
    # Detailed report
    print("\n" + "="*80)
    print("CLASS-WISE PERFORMANCE (Test Set)")
    print("="*80)
    print(classification_report(
        y_test, test_pred,
        target_names=[f'Class {i}' for i in range(len(label_to_class))],
        digits=3
    ))
    
    # Confusion matrix
    print("\n" + "="*80)
    print("CONFUSION MATRIX")
    print("="*80)
    cm = confusion_matrix(y_test, test_pred)
    
    # Header
    print("\n          Predicted:")
    print("         ", end="")
    for i in range(len(label_to_class)):
        print(f"{i:5}", end="")
    print()
    
    # Rows
    for i, row in enumerate(cm):
        if i == 0:
            print(f"Actual {i}:", end="")
        else:
            print(f"       {i}:", end="")
        for val in row:
            print(f"{val:5}", end="")
        
        # Row accuracy
        row_acc = row[i] / row.sum() * 100 if row.sum() > 0 else 0
        print(f"  ({row_acc:.1f}%)")
    
    # Feature importance
    print("\n" + "="*80)
    print("TOP 20 MOST IMPORTANT FEATURES")
    print("="*80)
    
    feature_importance = model.feature_importances_
    indices = np.argsort(feature_importance)[-20:][::-1]
    
    for i, idx in enumerate(indices, 1):
        print(f"{i:2}. Feature {idx:3}: {feature_importance[idx]:.6f}")
    
    return model, scaler, X_test_scaled, y_test, test_pred

def save_model(model, scaler, label_to_class, class_to_label, filename='models/eeg_model_improved.pkl'):
    """Save model"""
    print(f"\nSaving model: {filename}")
    
    model_data = {
        'model': model,
        'scaler': scaler,
        'label_to_class': label_to_class,
        'class_to_label': class_to_label,
        'version': 'improved_v1.0'
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved")

def main():
    """Main function"""
    
    print("="*80)
    print("IMPROVED EEG CLASSIFICATION SYSTEM")
    print("="*80)
    
    # Load data
    csv_file = 'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv'
    X, y, label_to_class, class_to_label = load_and_parse_data(csv_file)
    
    # Feature engineering
    X_features = extract_features(X)
    
    # Train model
    model, scaler, X_test, y_test, y_pred = train_model_with_cv(
        X_features, y, label_to_class
    )
    
    # Save model
    save_model(model, scaler, label_to_class, class_to_label, 'models/eeg_model_improved.pkl')
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    
    print("\nImportant notes:")
    print("   1. Minority classes balanced with SMOTE")
    print("   2. 523 features extracted with feature engineering")
    print("   3. Model validated with cross-validation")
    print("   4. Balanced accuracy used (for imbalanced data)")
    print("   5. Model: eeg_model_improved.pkl")

if __name__ == '__main__':
    main()
