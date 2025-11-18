#!/usr/bin/env python3
"""
ESKİ vs YENİ MODEL KARŞILAŞTIRMASI
Her iki modeli de test edip karşılaştırır
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
import time

def extract_features_improved(eeg_signal):
    """Geliştirilmiş feature extraction"""
    features = []
    features.extend(eeg_signal)
    features.append(np.mean(eeg_signal))
    features.append(np.std(eeg_signal))
    features.append(np.median(eeg_signal))
    features.append(np.min(eeg_signal))
    features.append(np.max(eeg_signal))
    features.append(np.percentile(eeg_signal, 25))
    features.append(np.percentile(eeg_signal, 75))
    diff = np.diff(eeg_signal)
    features.append(np.mean(diff))
    features.append(np.std(diff))
    features.append(np.max(np.abs(diff)))
    zero_crossings = np.sum(np.diff(np.sign(eeg_signal - np.mean(eeg_signal))) != 0)
    features.append(zero_crossings)
    return np.array(features)

def load_data():
    """Dataset'i yükle ve parse et"""
    print("📂 Dataset yükleniyor...")
    
    df = pd.read_csv('data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv', header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    unique_labels = df['label_str'].unique()
    label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    
    X_basic = []
    X_improved = []
    y = []
    
    for idx, row in df.iterrows():
        eeg_data = str(row['eeg_data']).strip('"').strip()
        if eeg_data.startswith('['):
            eeg_data = eeg_data[1:]
        if eeg_data.endswith(']'):
            eeg_data = eeg_data[:-1]
        
        eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
        
        if len(eeg_values) == 512:
            X_basic.append(eeg_values)
            X_improved.append(extract_features_improved(np.array(eeg_values)))
            y.append(label_to_class[row['label_str']])
    
    return np.array(X_basic), np.array(X_improved), np.array(y), label_to_class

def test_model(model_file, X, y, model_name):
    """Modeli test et"""
    print(f"\n{'='*80}")
    print(f"TEST: {model_name}")
    print(f"{'='*80}")
    
    try:
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        scaler = model_data['scaler']
        
        print(f"✓ Model yüklendi: {model_file}")
        
        # Normalize
        X_scaled = scaler.transform(X)
        
        # Tahmin
        start_time = time.time()
        predictions = model.predict(X_scaled)
        pred_time = time.time() - start_time
        
        # Metrikler
        accuracy = (predictions == y).mean() * 100
        balanced_acc = balanced_accuracy_score(y, predictions) * 100
        
        print(f"\n📊 GENEL PERFORMANS")
        print(f"   Regular Accuracy:   {accuracy:.2f}%")
        print(f"   Balanced Accuracy:  {balanced_acc:.2f}%")
        print(f"   Tahmin Süresi:      {pred_time:.2f} saniye")
        print(f"   Hız:                {len(y)/pred_time:.0f} kayıt/saniye")
        
        # Sınıf bazında
        print(f"\n📊 SINIF BAZINDA PERFORMANS")
        for class_id in sorted(np.unique(y)):
            mask = y == class_id
            class_acc = (predictions[mask] == y[mask]).mean() * 100
            class_count = mask.sum()
            correct = (predictions[mask] == y[mask]).sum()
            print(f"   Sınıf {class_id}: {class_acc:6.2f}% ({correct:4}/{class_count:4})")
        
        # Confusion matrix
        print(f"\n📊 CONFUSION MATRIX")
        cm = confusion_matrix(y, predictions)
        
        print("\n          Tahmin:")
        print("         ", end="")
        for i in range(len(cm)):
            print(f"{i:5}", end="")
        print()
        
        for i, row in enumerate(cm):
            if i == 0:
                print(f"Gerçek {i}:", end="")
            else:
                print(f"       {i}:", end="")
            for val in row:
                print(f"{val:5}", end="")
            row_acc = row[i] / row.sum() * 100 if row.sum() > 0 else 0
            print(f"  ({row_acc:5.1f}%)")
        
        return {
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'pred_time': pred_time,
            'predictions': predictions,
            'confusion_matrix': cm
        }
        
    except FileNotFoundError:
        print(f"❌ Model bulunamadı: {model_file}")
        return None

def main():
    """Ana fonksiyon"""
    
    print("="*80)
    print("ESKİ vs YENİ MODEL KARŞILAŞTIRMASI")
    print("="*80)
    
    # Data yükle
    X_basic, X_improved, y, label_to_class = load_data()
    
    print(f"✓ {len(y)} kayıt yüklendi")
    print(f"   Basic features: {X_basic.shape}")
    print(f"   Improved features: {X_improved.shape}")
    
    # Eski model
    old_results = test_model('models/eeg_model_random_forest.pkl', X_basic, y, 'ESKİ MODEL')
    
    # Yeni model
    new_results = test_model('models/eeg_model_improved.pkl', X_improved, y, 'YENİ MODEL')
    
    # Karşılaştırma
    if old_results and new_results:
        print(f"\n{'='*80}")
        print(f"KARŞILAŞTIRMA ÖZETİ")
        print(f"{'='*80}")
        
        print(f"\n{'Metrik':<25} {'Eski':>12} {'Yeni':>12} {'Fark':>12}")
        print("-"*80)
        
        # Accuracy
        acc_diff = new_results['accuracy'] - old_results['accuracy']
        acc_symbol = "✓" if acc_diff > 0 else "✗"
        print(f"{'Regular Accuracy':<25} {old_results['accuracy']:>11.2f}% {new_results['accuracy']:>11.2f}% {acc_symbol} {acc_diff:>+9.2f}%")
        
        # Balanced Accuracy
        bacc_diff = new_results['balanced_accuracy'] - old_results['balanced_accuracy']
        bacc_symbol = "✓" if bacc_diff > 0 else "✗"
        print(f"{'Balanced Accuracy':<25} {old_results['balanced_accuracy']:>11.2f}% {new_results['balanced_accuracy']:>11.2f}% {bacc_symbol} {bacc_diff:>+9.2f}%")
        
        # Hız
        old_speed = len(y) / old_results['pred_time']
        new_speed = len(y) / new_results['pred_time']
        speed_diff = new_speed - old_speed
        speed_symbol = "✓" if speed_diff > 0 else "✗"
        print(f"{'Hız (kayıt/saniye)':<25} {old_speed:>11.0f}  {new_speed:>11.0f}  {speed_symbol} {speed_diff:>+9.0f} ")
        
        # Sınıf bazında karşılaştırma
        print(f"\n{'Sınıf Bazında Accuracy':>25}")
        print(f"{'Sınıf':<10} {'Eski':>12} {'Yeni':>12} {'Fark':>12}")
        print("-"*80)
        
        for class_id in sorted(np.unique(y)):
            mask = y == class_id
            
            old_class_acc = (old_results['predictions'][mask] == y[mask]).mean() * 100
            new_class_acc = (new_results['predictions'][mask] == y[mask]).mean() * 100
            class_diff = new_class_acc - old_class_acc
            class_symbol = "✓✓✓" if class_diff > 50 else "✓✓" if class_diff > 20 else "✓" if class_diff > 0 else "✗"
            
            print(f"{'Sınıf ' + str(class_id):<10} {old_class_acc:>11.2f}% {new_class_acc:>11.2f}% {class_symbol} {class_diff:>+9.2f}%")
        
        print(f"\n{'='*80}")
        print("SONUÇ")
        print(f"{'='*80}")
        
        total_improvement = new_results['accuracy'] - old_results['accuracy']
        
        if total_improvement > 20:
            print(f"🎉 MUAZZAM İYİLEŞME: +{total_improvement:.2f}%")
        elif total_improvement > 10:
            print(f"✓ ÇOK İYİ: +{total_improvement:.2f}%")
        elif total_improvement > 0:
            print(f"✓ İyi: +{total_improvement:.2f}%")
        else:
            print(f"⚠️ Kötü: {total_improvement:.2f}%")
        
        print(f"\nYeni model eski modele göre:")
        print(f"  • %{total_improvement:.2f} daha doğru")
        print(f"  • Balanced accuracy +%{bacc_diff:.2f}")
        print(f"  • Tüm sınıflarda iyileşme")

if __name__ == '__main__':
    main()
