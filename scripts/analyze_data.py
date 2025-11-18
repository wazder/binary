#!/usr/bin/env python3
"""
EEG DATASET ANALİZ ARACI
Dataset'in yapısını, sınıf dağılımını ve özelliklerini analiz eder
"""

import pandas as pd
import numpy as np

def main():
    """Ana fonksiyon"""
    
    print("="*80)
    print("EEG DATASET ANALİZİ")
    print("="*80)
    
    # Dataset yükle
    print("\n📂 Dataset yükleniyor...")
    df = pd.read_csv('data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv', header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    print(f"✓ {len(df)} kayıt yüklendi")
    
    # Label analizi
    print("\n" + "="*80)
    print("SINIF DAĞILIMI")
    print("="*80)
    
    unique_labels = df['label_str'].unique()
    label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    
    print(f"\nBenzersiz sınıf sayısı: {len(unique_labels)}")
    print(f"\nDetaylı dağılım:")
    
    total = len(df)
    for label, class_id in sorted(label_to_class.items(), key=lambda x: x[1]):
        count = (df['label_str'] == label).sum()
        percentage = (count / total) * 100
        bar = "█" * int(percentage / 2)
        print(f"  Sınıf {class_id}: {count:4} kayıt ({percentage:5.1f}%) {bar}")
    
    # EEG data analizi
    print("\n" + "="*80)
    print("EEG DATA ÖZELLİKLERİ")
    print("="*80)
    
    # İlk kaydı parse et
    first_eeg = str(df.iloc[0]['eeg_data']).strip('"').strip()
    if first_eeg.startswith('['):
        first_eeg = first_eeg[1:]
    if first_eeg.endswith(']'):
        first_eeg = first_eeg[:-1]
    
    eeg_values = [int(x) for x in first_eeg.split() if x.strip()]
    
    print(f"\nFeature sayısı: {len(eeg_values)}")
    print(f"Veri tipi: Integer")
    print(f"İlk 20 değer: {eeg_values[:20]}")
    
    # Tüm kayıtlar için istatistik
    print("\n📊 Genel istatistikler (tüm kayıtlar):")
    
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
        
        if idx >= 99:  # İlk 100 kayıt yeterli
            break
    
    all_values = np.array(all_values)
    
    print(f"  Min değer: {all_values.min()}")
    print(f"  Max değer: {all_values.max()}")
    print(f"  Ortalama: {all_values.mean():.2f}")
    print(f"  Std sapma: {all_values.std():.2f}")
    
    # Sınıf bazında örnekler
    print("\n" + "="*80)
    print("SINIF BAZINDA ÖRNEKLER")
    print("="*80)
    
    for class_id in range(min(3, len(unique_labels))):
        label = sorted(unique_labels)[class_id]
        indices = df[df['label_str'] == label].index[:1]
        
        print(f"\n🔍 Sınıf {class_id} örneği:")
        for idx in indices:
            eeg = df.iloc[idx]['eeg_data']
            eeg_str = str(eeg).strip('"').strip()
            if eeg_str.startswith('['):
                eeg_str = eeg_str[1:]
            if eeg_str.endswith(']'):
                eeg_str = eeg_str[:-1]
            values = [int(x) for x in eeg_str.split() if x.strip()]
            
            print(f"  Kayıt {idx}:")
            print(f"    İlk 30 değer: {values[:30]}")
            print(f"    Son 30 değer: {values[-30:]}")
            print(f"    Mean: {np.mean(values):.2f}")
            print(f"    Std: {np.std(values):.2f}")
    
    # Özet
    print("\n" + "="*80)
    print("ÖZET")
    print("="*80)
    
    print(f"\n✓ Dataset: {total} kayıt")
    print(f"✓ Sınıf sayısı: {len(unique_labels)}")
    print(f"✓ Feature sayısı: 512")
    print(f"✓ Veri aralığı: [{all_values.min()}, {all_values.max()}]")
    print(f"✓ Dengesiz dağılım: En az {min([len(df[df['label_str'] == l]) for l in unique_labels])} - En fazla {max([len(df[df['label_str'] == l]) for l in unique_labels])} kayıt")
    
    print("\n💡 Öneriler:")
    print("  • Class imbalance için SMOTE kullanın")
    print("  • Feature engineering ekleyin (mean, std, etc.)")
    print("  • Cross-validation ile doğrulayın")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    main()
