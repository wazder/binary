#!/usr/bin/env python3
"""
GELİŞTİRİLMİŞ EEG SINIFLANDIRMA MODELİ
- SMOTE ile class imbalance çözümü
- Cross-validation ile daha güvenilir accuracy
- Optimize edilmiş hyperparameter'lar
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
    """CSV'den veriyi yükle ve parse et"""
    print("📂 Veri yükleniyor...")
    
    df = pd.read_csv(csv_file, header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    print(f"✓ {len(df)} kayıt yüklendi")
    
    # Label mapping
    unique_labels = df['label_str'].unique()
    label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    class_to_label = {idx: label for label, idx in label_to_class.items()}
    
    print(f"\n📊 Sınıf dağılımı:")
    for label, class_id in sorted(label_to_class.items(), key=lambda x: x[1]):
        count = (df['label_str'] == label).sum()
        percentage = (count / len(df)) * 100
        print(f"   Sınıf {class_id}: {count:4} kayıt ({percentage:5.1f}%)")
    
    # Veriyi parse et
    X = []
    y = []
    
    print("\n🔄 Veri parsing...")
    for idx, row in df.iterrows():
        # EEG data parse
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
    
    print(f"✓ {len(X)} kayıt parse edildi")
    print(f"   Shape: {X.shape}")
    
    return X, y, label_to_class, class_to_label

def extract_features(X):
    """EEG sinyallerinden gelişmiş özellikler çıkar"""
    print("\n🔬 Feature engineering...")
    
    features_list = []
    
    for eeg_signal in X:
        features = []
        
        # 1. Orijinal değerler
        features.extend(eeg_signal)
        
        # 2. İstatistiksel özellikler
        features.append(np.mean(eeg_signal))
        features.append(np.std(eeg_signal))
        features.append(np.median(eeg_signal))
        features.append(np.min(eeg_signal))
        features.append(np.max(eeg_signal))
        features.append(np.percentile(eeg_signal, 25))
        features.append(np.percentile(eeg_signal, 75))
        
        # 3. Sinyal değişimi
        diff = np.diff(eeg_signal)
        features.append(np.mean(diff))
        features.append(np.std(diff))
        features.append(np.max(np.abs(diff)))
        
        # 4. Sıfır geçişleri
        zero_crossings = np.sum(np.diff(np.sign(eeg_signal - np.mean(eeg_signal))) != 0)
        features.append(zero_crossings)
        
        features_list.append(features)
    
    X_features = np.array(features_list)
    print(f"✓ Feature shape: {X_features.shape}")
    
    return X_features

def train_model_with_cv(X, y, label_to_class):
    """Cross-validation ile model eğit"""
    
    print("\n" + "="*80)
    print("MODEL EĞİTİMİ (Cross-Validation ile)")
    print("="*80)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Normalizasyon
    print("\n🔧 Normalizasyon...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # SMOTE uygula (sadece train data'ya)
    print("\n⚖️ SMOTE ile class balancing...")
    print("   Öncesi:")
    for class_id in np.unique(y_train):
        count = (y_train == class_id).sum()
        print(f"      Sınıf {class_id}: {count}")
    
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    
    print("   Sonrası:")
    for class_id in np.unique(y_train_balanced):
        count = (y_train_balanced == class_id).sum()
        print(f"      Sınıf {class_id}: {count}")
    
    # Model oluştur (daha iyi hyperparameter'lar)
    print("\n🌲 Random Forest modeli oluşturuluyor...")
    model = RandomForestClassifier(
        n_estimators=200,           # Daha fazla ağaç
        max_depth=20,               # Daha derin ağaçlar
        min_samples_split=10,       # Overfitting'i azalt
        min_samples_leaf=4,         # Overfitting'i azalt
        max_features='sqrt',        # Her split'te daha az feature
        class_weight='balanced',    # Sınıf ağırlıkları
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    # Cross-validation
    print("\n🔄 5-Fold Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, X_train_balanced, y_train_balanced, 
        cv=cv, scoring='balanced_accuracy', n_jobs=-1
    )
    
    print(f"   CV Scores: {cv_scores}")
    print(f"   CV Mean: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # Final modeli eğit
    print("\n🎯 Final model eğitiliyor...")
    start_time = time.time()
    model.fit(X_train_balanced, y_train_balanced)
    train_time = time.time() - start_time
    print(f"✓ Eğitim tamamlandı ({train_time:.1f} saniye)")
    
    # Train accuracy (balanced data üzerinde)
    train_pred = model.predict(X_train_balanced)
    train_acc = balanced_accuracy_score(y_train_balanced, train_pred)
    print(f"\n📊 Train Balanced Accuracy: {train_acc*100:.2f}%")
    
    # Test accuracy (orijinal imbalanced data üzerinde)
    test_pred = model.predict(X_test_scaled)
    test_acc = balanced_accuracy_score(y_test, test_pred)
    regular_acc = (test_pred == y_test).mean()
    
    print(f"📊 Test Balanced Accuracy: {test_acc*100:.2f}%")
    print(f"📊 Test Regular Accuracy: {regular_acc*100:.2f}%")
    
    # Detaylı rapor
    print("\n" + "="*80)
    print("SINIF BAZINDA PERFORMANS (Test Set)")
    print("="*80)
    print(classification_report(
        y_test, test_pred,
        target_names=[f'Sınıf {i}' for i in range(len(label_to_class))],
        digits=3
    ))
    
    # Confusion matrix
    print("\n" + "="*80)
    print("CONFUSION MATRIX")
    print("="*80)
    cm = confusion_matrix(y_test, test_pred)
    
    # Başlık
    print("\n          Tahmin:")
    print("         ", end="")
    for i in range(len(label_to_class)):
        print(f"{i:5}", end="")
    print()
    
    # Satırlar
    for i, row in enumerate(cm):
        if i == 0:
            print(f"Gerçek {i}:", end="")
        else:
            print(f"       {i}:", end="")
        for val in row:
            print(f"{val:5}", end="")
        
        # Satır accuracy'si
        row_acc = row[i] / row.sum() * 100 if row.sum() > 0 else 0
        print(f"  ({row_acc:.1f}%)")
    
    # Feature importance
    print("\n" + "="*80)
    print("EN ÖNEMLİ 20 FEATURE")
    print("="*80)
    
    feature_importance = model.feature_importances_
    indices = np.argsort(feature_importance)[-20:][::-1]
    
    for i, idx in enumerate(indices, 1):
        print(f"{i:2}. Feature {idx:3}: {feature_importance[idx]:.6f}")
    
    return model, scaler, X_test_scaled, y_test, test_pred

def save_model(model, scaler, label_to_class, class_to_label, filename='models/eeg_model_improved.pkl'):
    """Modeli kaydet"""
    print(f"\n💾 Model kaydediliyor: {filename}")
    
    model_data = {
        'model': model,
        'scaler': scaler,
        'label_to_class': label_to_class,
        'class_to_label': class_to_label,
        'version': 'improved_v1.0'
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✓ Model kaydedildi")

def main():
    """Ana fonksiyon"""
    
    print("="*80)
    print("GELİŞTİRİLMİŞ EEG SINIFLANDIRMA SİSTEMİ")
    print("="*80)
    
    # Veriyi yükle
    csv_file = 'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv'
    X, y, label_to_class, class_to_label = load_and_parse_data(csv_file)
    
    # Feature engineering
    X_features = extract_features(X)
    
    # Model eğit
    model, scaler, X_test, y_test, y_pred = train_model_with_cv(
        X_features, y, label_to_class
    )
    
    # Modeli kaydet
    save_model(model, scaler, label_to_class, class_to_label, 'models/eeg_model_improved.pkl')
    
    print("\n" + "="*80)
    print("✓ EĞİTİM TAMAMLANDI!")
    print("="*80)
    
    print("\n📝 Önemli notlar:")
    print("   1. SMOTE ile azınlık sınıfları dengelendi")
    print("   2. Feature engineering ile 523 özellik çıkarıldı")
    print("   3. Cross-validation ile model doğrulandı")
    print("   4. Balanced accuracy kullanıldı (imbalanced data için)")
    print("   5. Model: eeg_model_improved.pkl")

if __name__ == '__main__':
    main()
