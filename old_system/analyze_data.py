#!/usr/bin/env python3
"""
EEG Dataset Analiz Scripti
Post-stroke hasta EEG verilerini analiz eder ve sınıf dağılımını gösterir.
"""

import pandas as pd
import numpy as np
import ast
from collections import Counter

def load_and_analyze_dataset(csv_path):
    """CSV dosyasını yükler ve temel analizleri yapar"""
    
    print("📊 Dataset yükleniyor...")
    
    # CSV'yi küçük parçalar halinde oku (8GB RAM için optimize)
    chunks = []
    chunk_size = 10000
    
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, header=None, on_bad_lines='skip'):
        chunks.append(chunk)
        if len(chunks) * chunk_size % 50000 == 0:
            print(f"   {len(chunks) * chunk_size} satır yüklendi...")
    
    df = pd.concat(chunks, ignore_index=True)
    print(f"✅ Toplam {len(df)} satır yüklendi\n")
    
    # Sütun sayısını kontrol et ve adlandır
    if df.shape[1] == 3:
        df.columns = ['eeg_data', 'label_str', 'label_array']
    elif df.shape[1] == 2:
        df.columns = ['eeg_data', 'label_array']
    else:
        print(f"   ⚠️  Beklenmeyen sütun sayısı: {df.shape[1]}")
        return None, None
    
    print("🔍 Veri yapısı analizi:")
    print(f"   - Toplam örnek sayısı: {len(df)}")
    print(f"   - Sütun sayısı: {len(df.columns)}")
    
    # İlk satırı incele
    print("\n📝 İlk satır örneği:")
    sample_eeg = df.iloc[0]['eeg_data']
    sample_label = df.iloc[0]['label_array']
    
    # EEG verisini parse et
    try:
        # String ise tırnak işaretlerini kaldır
        if isinstance(sample_eeg, str):
            sample_eeg = sample_eeg.strip('"')
            eeg_values = ast.literal_eval(f"[{sample_eeg}]")
        else:
            eeg_values = sample_eeg
            
        eeg_array = np.array(eeg_values).flatten()
        print(f"   - EEG özellik sayısı: {len(eeg_array)}")
        print(f"   - EEG değer aralığı: [{eeg_array.min()}, {eeg_array.max()}]")
    except Exception as e:
        print(f"   - EEG verisi parse edilemedi: {e}")
    
    # Label'ları parse et
    print("\n🏷️  Sınıf etiketleri analizi:")
    labels_list = []
    
    for idx, row in df.iterrows():
        try:
            label_data = row['label_array']
            if isinstance(label_data, str):
                label_data = label_data.strip('"')
                label_array = np.array(ast.literal_eval(label_data))
            else:
                label_array = np.array(label_data)
            
            # Non-zero değerleri bul (aktif sınıflar)
            non_zero_indices = np.nonzero(label_array)[0]
            if len(non_zero_indices) > 0:
                # İlk non-zero index'i sınıf olarak kullan
                label = non_zero_indices[0]
            else:
                label = -1  # Etiket yok
            
            labels_list.append(label)
        except:
            labels_list.append(-1)
        
        if (idx + 1) % 30000 == 0:
            print(f"   {idx + 1} etiket işlendi...")
    
    # Sınıf dağılımı
    label_counts = Counter(labels_list)
    
    print(f"\n📈 Sınıf Dağılımı:")
    print(f"{'Sınıf':<10} {'Örnek Sayısı':<15} {'Yüzde':<10}")
    print("-" * 35)
    
    total = len(labels_list)
    class_names = {
        0: "Sınıf 0",
        1: "Sınıf 1", 
        2: "Sınıf 2",
        3: "Sınıf 3",
        4: "Sınıf 4"
    }
    
    for class_idx in sorted(label_counts.keys()):
        if class_idx >= 0 and class_idx < 5:
            count = label_counts[class_idx]
            percentage = (count / total) * 100
            print(f"{class_names[class_idx]:<10} {count:<15} {percentage:>6.2f}%")
    
    if -1 in label_counts:
        print(f"{'Hatalı':<10} {label_counts[-1]:<15} {(label_counts[-1]/total)*100:>6.2f}%")
    
    print(f"\n✨ Analiz tamamlandı!")
    
    return df, labels_list

if __name__ == "__main__":
    csv_path = "5 Essential Words For Post-Stroke Patient EEG Dataset.csv"
    
    print("=" * 50)
    print("  EEG Dataset Analiz Aracı")
    print("  Post-Stroke Patient EEG Classification")
    print("=" * 50)
    print()
    
    df, labels = load_and_analyze_dataset(csv_path)
    
    print("\n💡 Sonraki adım: model_train.py ile model eğitimi")
