#!/usr/bin/env python3
"""
GELİŞTİRİLMİŞ EEG TAHMİN SİSTEMİ
- SMOTE ile eğitilmiş model kullanır
- Feature engineering ile 523 özellik
- Daha yüksek accuracy
"""

import pandas as pd
import numpy as np
import pickle
import sys

def extract_features(eeg_signal):
    """Tek bir EEG sinyalinden özellik çıkar"""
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
    
    return np.array(features)

def load_model(model_file='models/eeg_model_improved.pkl'):
    """Eğitilmiş modeli yükle"""
    print(f"📂 Model yükleniyor: {model_file}")
    
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    label_to_class = model_data['label_to_class']
    class_to_label = model_data['class_to_label']
    
    print(f"✓ Model yüklendi (version: {model_data.get('version', 'unknown')})")
    print(f"   Sınıf sayısı: {len(label_to_class)}")
    
    return model, scaler, label_to_class, class_to_label

def parse_eeg_data(eeg_string):
    """EEG string'ini parse et"""
    eeg_data = str(eeg_string).strip('"').strip()
    
    if eeg_data.startswith('['):
        eeg_data = eeg_data[1:]
    if eeg_data.endswith(']'):
        eeg_data = eeg_data[:-1]
    
    eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
    
    return eeg_values

def predict_single(model, scaler, eeg_data, class_to_label):
    """Tek bir EEG kaydı için tahmin yap"""
    
    if len(eeg_data) != 512:
        raise ValueError(f"EEG verisi 512 değer içermeli (şu an: {len(eeg_data)})")
    
    # Feature extraction
    features = extract_features(np.array(eeg_data))
    features = features.reshape(1, -1)
    
    # Normalize
    features_scaled = scaler.transform(features)
    
    # Tahmin
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    return prediction, probabilities

def predict_batch(model, scaler, label_to_class, class_to_label, csv_file, limit=None):
    """CSV'deki tüm kayıtlar için tahmin yap"""
    
    print(f"\n📂 Veri yükleniyor: {csv_file}")
    
    df = pd.read_csv(csv_file, header=None)
    df.columns = ['eeg_data', 'label_str', 'label_array']
    
    if limit:
        df = df.head(limit)
    
    print(f"✓ {len(df)} kayıt yüklendi")
    
    results = []
    correct = 0
    total = 0
    
    print("\n🔄 Tahminler yapılıyor...")
    
    for idx, row in df.iterrows():
        try:
            # EEG parse
            eeg_values = parse_eeg_data(row['eeg_data'])
            
            if len(eeg_values) != 512:
                continue
            
            # Gerçek label
            actual_label = label_to_class[row['label_str']]
            
            # Tahmin
            predicted_label, probabilities = predict_single(
                model, scaler, eeg_values, class_to_label
            )
            
            # Sonuç
            is_correct = (predicted_label == actual_label)
            if is_correct:
                correct += 1
            total += 1
            
            results.append({
                'index': idx,
                'actual': actual_label,
                'predicted': predicted_label,
                'correct': is_correct,
                'confidence': probabilities[predicted_label] * 100,
                'probabilities': probabilities
            })
            
            # İlk 10 ve son 10 kaydı göster
            if idx < 10 or idx >= len(df) - 10:
                status = "✓" if is_correct else "✗"
                conf = probabilities[predicted_label] * 100
                print(f"   [{idx:4}] {status} Gerçek: {actual_label}, Tahmin: {predicted_label} (Güven: {conf:5.1f}%)")
            elif idx == 10:
                print("   ...")
        
        except Exception as e:
            print(f"   ⚠️ Satır {idx} hata: {e}")
            continue
    
    # Sonuçlar
    accuracy = (correct / total * 100) if total > 0 else 0
    
    print("\n" + "="*80)
    print("SONUÇLAR")
    print("="*80)
    print(f"Toplam test: {total}")
    print(f"Doğru: {correct}")
    print(f"Yanlış: {total - correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    # Sınıf bazında accuracy
    print("\n📊 Sınıf bazında performans:")
    for class_id in sorted(set([r['actual'] for r in results])):
        class_results = [r for r in results if r['actual'] == class_id]
        class_correct = sum(1 for r in class_results if r['correct'])
        class_total = len(class_results)
        class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
        print(f"   Sınıf {class_id}: {class_acc:5.1f}% ({class_correct}/{class_total})")
    
    # Ortalama güven
    avg_confidence = np.mean([r['confidence'] for r in results])
    print(f"\n🎯 Ortalama güven: {avg_confidence:.2f}%")
    
    return results

def interactive_mode(model, scaler, class_to_label):
    """İnteraktif mod: Kullanıcıdan EEG verisi al"""
    
    print("\n" + "="*80)
    print("İNTERAKTİF MOD")
    print("="*80)
    print("512 EEG değerini boşlukla ayırarak girin (veya 'q' ile çıkın)")
    print()
    
    while True:
        try:
            user_input = input("EEG verisi: ").strip()
            
            if user_input.lower() == 'q':
                print("Çıkılıyor...")
                break
            
            # Parse
            eeg_values = [int(x) for x in user_input.split() if x.strip()]
            
            if len(eeg_values) != 512:
                print(f"❌ Hata: {len(eeg_values)} değer var, 512 olmalı!")
                continue
            
            # Tahmin
            prediction, probabilities = predict_single(
                model, scaler, eeg_values, class_to_label
            )
            
            # Sonuç
            print(f"\n✓ Tahmin: Sınıf {prediction}")
            print(f"   Güven: {probabilities[prediction]*100:.2f}%")
            print(f"\n   Tüm olasılıklar:")
            for i, prob in enumerate(probabilities):
                bar = "█" * int(prob * 50)
                print(f"      Sınıf {i}: {prob*100:5.2f}% {bar}")
            print()
        
        except ValueError as e:
            print(f"❌ Hata: {e}")
        except Exception as e:
            print(f"❌ Beklenmeyen hata: {e}")

def main():
    """Ana fonksiyon"""
    
    print("="*80)
    print("GELİŞTİRİLMİŞ EEG TAHMİN SİSTEMİ")
    print("="*80)
    
    # Model yükle
    try:
        model, scaler, label_to_class, class_to_label = load_model('models/eeg_model_improved.pkl')
    except FileNotFoundError:
        print("❌ Hata: models/eeg_model_improved.pkl bulunamadı!")
        print("   Önce 'python3 scripts/model_train_improved.py' çalıştırın.")
        sys.exit(1)
    
    # Menü
    print("\n📋 Ne yapmak istersiniz?")
    print("   1. Tüm dataset'i test et")
    print("   2. İlk N kaydı test et")
    print("   3. İnteraktif mod (manuel EEG girişi)")
    print()
    
    choice = input("Seçiminiz (1-3): ").strip()
    
    if choice == '1':
        # Tüm dataset
        results = predict_batch(
            model, scaler, label_to_class, class_to_label,
            'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv'
        )
    
    elif choice == '2':
        # İlk N kayıt
        n = int(input("Kaç kayıt test edilsin? "))
        results = predict_batch(
            model, scaler, label_to_class, class_to_label,
            'data/5 Essential Words For Post-Stroke Patient EEG Dataset.csv',
            limit=n
        )
    
    elif choice == '3':
        # İnteraktif
        interactive_mode(model, scaler, class_to_label)
    
    else:
        print("❌ Geçersiz seçim!")
        sys.exit(1)

if __name__ == '__main__':
    main()
