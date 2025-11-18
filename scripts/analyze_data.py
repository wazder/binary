#!/usr/bin/env python3
"""
EEG DATASET ANALYSIS TOOL
Analyzes dataset structure, class distribution and features
"""

import pandas as pd
import numpy as np

def main():
    """Main function"""
    
    print("="*80)
    print("EEG DATASET ANALYSIS")
    print("="*80)
    
    # Load dataset
    print("\nLoading dataset...")
    df = pd.read_csv('data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv', header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    print(f"{len(df)} records loaded")
    
    # Label analysis
    print("\n" + "="*80)
    print("CLASS DISTRIBUTION")
    print("="*80)
    
    unique_labels = df['label_str'].unique()
    label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    
    print(f"\nNumber of unique classes: {len(unique_labels)}")
    print(f"\nDetailed distribution:")
    
    total = len(df)
    for label, class_id in sorted(label_to_class.items(), key=lambda x: x[1]):
        count = (df['label_str'] == label).sum()
        percentage = (count / total) * 100
        bar = "█" * int(percentage / 2)
        print(f"  Class {class_id}: {count:4} records ({percentage:5.1f}%) {bar}")
    
    # EEG data analysis
    print("\n" + "="*80)
    print("EEG DATA FEATURES")
    print("="*80)
    
    # Parse first record
    first_eeg = str(df.iloc[0]['eeg_data']).strip('"').strip()
    if first_eeg.startswith('['):
        first_eeg = first_eeg[1:]
    if first_eeg.endswith(']'):
        first_eeg = first_eeg[:-1]
    
    eeg_values = [int(x) for x in first_eeg.split() if x.strip()]
    
    print(f"\nNumber of features: {len(eeg_values)}")
    print(f"Data type: Integer")
    print(f"First 20 values: {eeg_values[:20]}")
    
    # Statistics for all records
    print("\nGeneral statistics (all records):")
    
    all_values = []
    for idx, row in df.iterrows():
        eeg_data = str(row['eeg_data']).strip('"').strip()
        if eeg_data.startswith('['):
            eeg_data = eeg_data[1:]
        if eeg_data.endswith(']'):
            eeg_data = eeg_data[:-1]
        
        values = [int(x) for x in eeg_data.split() if x.strip()]
        if len(values) == 512:
            all_values.extend(values)
        
        if idx >= 99:  # First 100 records sufficient
            break
    
    all_values = np.array(all_values)
    
    print(f"  Min value: {all_values.min()}")
    print(f"  Max value: {all_values.max()}")
    print(f"  Mean: {all_values.mean():.2f}")
    print(f"  Std deviation: {all_values.std():.2f}")
    
    # Class-wise examples
    print("\n" + "="*80)
    print("CLASS-WISE EXAMPLES")
    print("="*80)
    
    for class_id in range(min(3, len(unique_labels))):
        label = sorted(unique_labels)[class_id]
        indices = df[df['label_str'] == label].index[:1]
        
        print(f"\nClass {class_id} example:")
        for idx in indices:
            eeg = df.iloc[idx]['eeg_data']
            eeg_str = str(eeg).strip('"').strip()
            if eeg_str.startswith('['):
                eeg_str = eeg_str[1:]
            if eeg_str.endswith(']'):
                eeg_str = eeg_str[:-1]
            values = [int(x) for x in eeg_str.split() if x.strip()]
            
            print(f"  Record {idx}:")
            print(f"    First 30 values: {values[:30]}")
            print(f"    Last 30 values: {values[-30:]}")
            print(f"    Mean: {np.mean(values):.2f}")
            print(f"    Std: {np.std(values):.2f}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    print(f"\nDataset: {total} records")
    print(f"Number of classes: {len(unique_labels)}")
    print(f"Number of features: 512")
    print(f"Data range: [{all_values.min()}, {all_values.max()}]")
    print(f"Imbalanced distribution: Min {min([len(df[df['label_str'] == l]) for l in unique_labels])} - Max {max([len(df[df['label_str'] == l]) for l in unique_labels])} records")
    
    print("\nRecommendations:")
    print("  - Use SMOTE for class imbalance")
    print("  - Add feature engineering (mean, std, etc.)")
    print("  - Validate with cross-validation")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    main()
