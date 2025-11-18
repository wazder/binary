#!/usr/bin/env python3
"""
EEG Tahmin Scripti
Eğitilmiş model ile yeni EEG verilerini sınıflandırır
"""

import numpy as np
import ast
import pickle
import sys

class EEGPredictor:
    """Eğitilmiş model ile tahmin yapma"""
    
    def __init__(self, model_path='eeg_model_random_forest.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_dim = None
        self.model_type = None
        self.class_names = {
            0: "Kelime 1",
            1: "Kelime 2",
            2: "Kelime 3",
            3: "Kelime 4",
            4: "Kelime 5"
        }
        
    def load_model(self):
        """Modeli yükle"""
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_dim = model_data['feature_dim']
            self.model_type = model_data['model_type']
            
            print(f"✅ Model yüklendi: {self.model_path}")
            print(f"   Model tipi: {self.model_type}")
            print(f"   Özellik boyutu: {self.feature_dim}\n")
            return True
            
        except FileNotFoundError:
            print(f"❌ Hata: Model dosyası bulunamadı: {self.model_path}")
            print("   Önce model_train.py ile model eğitin!")
            return False
        except Exception as e:
            print(f"❌ Model yüklenirken hata: {e}")
            return False
    
    def predict_single(self, eeg_data):
        """Tek bir EEG verisi için tahmin"""
        
        # String ise parse et
        if isinstance(eeg_data, str):
            try:
                # Tırnak işaretlerini kaldır
                eeg_data = eeg_data.strip('"')
                # Eğer [ ile başlamıyorsa ekle
                if not eeg_data.startswith('['):
                    eeg_data = f"[{eeg_data}]"
                eeg_data = ast.literal_eval(eeg_data)
            except:
                print("❌ EEG verisi parse edilemedi")
                return None
        
        # Numpy array'e dönüştür ve flatten
        eeg_array = np.array(eeg_data).flatten().reshape(1, -1)
        
        # Boyut kontrolü
        if eeg_array.shape[1] != self.feature_dim:
            print(f"❌ Hata: Beklenen özellik boyutu {self.feature_dim}, gelen {eeg_array.shape[1]}")
            return None
        
        # Normalize et
        eeg_scaled = self.scaler.transform(eeg_array)
        
        # Tahmin yap
        prediction = self.model.predict(eeg_scaled)[0]
        probabilities = self.model.predict_proba(eeg_scaled)[0]
        
        return {
            'class': int(prediction),
            'class_name': self.class_names[prediction],
            'probabilities': probabilities,
            'confidence': float(probabilities[prediction] * 100)
        }
    
    def predict_batch(self, eeg_data_list):
        """Birden fazla EEG verisi için tahmin"""
        
        X_list = []
        for eeg_data in eeg_data_list:
            try:
                if isinstance(eeg_data, str):
                    # Model eğitimindeki gibi parse et
                    eeg_data = eeg_data.strip('"').strip()
                    if eeg_data.startswith('['):
                        eeg_data = eeg_data[1:]
                    if eeg_data.endswith(']'):
                        eeg_data = eeg_data[:-1]
                    # Sayıları ayır ve array yap
                    eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
                    X_list.append(np.array(eeg_values))
                else:
                    X_list.append(np.array(eeg_data).flatten())
            except Exception as e:
                continue
        
        if len(X_list) == 0:
            print("❌ Geçerli veri bulunamadı")
            return []
        
        X = np.array(X_list)
        
        # Normalize et
        X_scaled = self.scaler.transform(X)
        
        # Tahmin yap
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        results = []
        for i, pred in enumerate(predictions):
            results.append({
                'sample_index': i,
                'class': int(pred),
                'class_name': self.class_names[pred],
                'probabilities': probabilities[i],
                'confidence': float(probabilities[i][pred] * 100)
            })
        
        return results
    
    def display_result(self, result):
        """Tahmin sonucunu güzel formatta göster"""
        if result is None:
            return
        
        print("\n" + "="*60)
        print("🎯 TAHMİN SONUCU")
        print("="*60)
        print(f"\n🏆 Tahmin Edilen Sınıf: {result['class_name']} (Sınıf {result['class']})")
        print(f"📊 Güven Skoru: {result['confidence']:.2f}%")
        print("\n📈 Tüm Sınıflar İçin Olasılıklar:")
        print("-"*60)
        
        for class_idx, prob in enumerate(result['probabilities']):
            bar_length = int(prob * 40)
            bar = "█" * bar_length + "░" * (40 - bar_length)
            marker = " ← Tahmin" if class_idx == result['class'] else ""
            print(f"  {self.class_names[class_idx]:<12} │{bar}│ {prob*100:>6.2f}%{marker}")
        
        print("="*60 + "\n")


def interactive_mode():
    """Interaktif tahmin modu"""
    print("=" * 70)
    print("  EEG Sınıflandırma - Tahmin Sistemi")
    print("  Post-Stroke Patient EEG Classifier")
    print("=" * 70)
    print()
    
    # Model seçimi
    print("📂 Mevcut model dosyaları:")
    print("   1. eeg_model_random_forest.pkl")
    print("   2. eeg_model_logistic_regression.pkl")
    print()
    
    model_choice = input("Model seçin (1/2) [varsayılan: 1]: ").strip() or "1"
    model_path = 'eeg_model_random_forest.pkl' if model_choice == '1' else 'eeg_model_logistic_regression.pkl'
    
    print()
    
    # Model yükle
    predictor = EEGPredictor(model_path)
    if not predictor.load_model():
        return
    
    print("🎮 Tahmin Modu:")
    print("   1. CSV'den toplu tahmin")
    print("   2. Manuel EEG verisi gir")
    print()
    
    mode = input("Mod seçin (1/2) [varsayılan: 1]: ").strip() or "1"
    print()
    
    if mode == "1":
        # CSV'den tahmin
        import pandas as pd
        
        csv_path = input("CSV dosya yolu [varsayılan: dataset CSV'si]: ").strip()
        if not csv_path:
            csv_path = "5 Essential Words For Post-Stroke Patient EEG Dataset.csv"
        
        num_samples = int(input("Kaç örnek tahmin edilsin? [varsayılan: 10]: ").strip() or "10")
        
        print(f"\n📂 {csv_path} yükleniyor...")
        
        try:
            # İlk num_samples satırı oku
            df = pd.read_csv(csv_path, header=None, nrows=num_samples, on_bad_lines='skip')
            
            # Sütun sayısına göre adlandır
            if df.shape[1] == 3:
                df.columns = ['eeg_data', 'label_str', 'label_array']
            elif df.shape[1] == 2:
                df.columns = ['eeg_data', 'label_array']
            else:
                print(f"⚠️  Beklenmeyen sütun sayısı: {df.shape[1]}")
                return
            
            # Benzersiz label_str'leri bul ve sınıflara map et (model eğitimindeki gibi)
            unique_labels = df['label_str'].unique()
            label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
            
            eeg_data_list = []
            actual_labels_list = []
            
            # EEG verilerini ve gerçek label'ları al
            for idx, row in df.iterrows():
                try:
                    # EEG verisi
                    eeg_data = row['eeg_data']
                    if isinstance(eeg_data, str):
                        eeg_data = eeg_data.strip('"').strip()
                        if eeg_data.startswith('['):
                            eeg_data = eeg_data[1:]
                        if eeg_data.endswith(']'):
                            eeg_data = eeg_data[:-1]
                        eeg_values = ' '.join([str(int(x)) for x in eeg_data.split() if x.strip()])
                        eeg_data_list.append(eeg_values)
                    else:
                        eeg_data_list.append(str(eeg_data))
                    
                    # Gerçek label (label_str'den)
                    label_str = row['label_str']
                    actual_label = label_to_class.get(label_str, -1)
                    actual_labels_list.append(actual_label)
                except:
                    actual_labels_list.append(-1)
            
            print(f"✅ {len(eeg_data_list)} örnek yüklendi\n")
            print("🔮 Tahminler yapılıyor...\n")
            
            # Tahmin yap
            results = predictor.predict_batch(eeg_data_list)
            
            # Sonuçları göster
            print("\n" + "="*80)
            print("📊 TOPLU TAHMİN SONUÇLARI")
            print("="*80)
            print(f"{'#':<5} {'Tahmin':<15} {'Gerçek':<15} {'Doğru?':<10} {'Güven':<10}")
            print("-"*80)
            
            correct = 0
            for i, result in enumerate(results):
                actual = actual_labels_list[i]
                predicted = result['class']
                is_correct = "✓" if actual == predicted else "✗"
                
                if actual == predicted:
                    correct += 1
                
                actual_name = predictor.class_names.get(actual, f"Sınıf {actual}") if actual >= 0 else "Bilinmiyor"
                
                print(f"{i+1:<5} {result['class_name']:<15} {actual_name:<15} {is_correct:<10} {result['confidence']:.1f}%")
            
            accuracy = (correct / len(results)) * 100
            print("-"*80)
            print(f"✅ Doğruluk Oranı: {correct}/{len(results)} ({accuracy:.2f}%)")
            print("="*80 + "\n")
            
        except FileNotFoundError:
            print(f"❌ Dosya bulunamadı: {csv_path}")
        except Exception as e:
            print(f"❌ Hata: {e}")
    
    else:
        # Manuel giriş
        print("📝 EEG verisini girin (Python list formatında):")
        print("   Örnek: [3, 3, 2, 1, 3, 3, 1, 1, ...]")
        print()
        
        eeg_input = input("EEG verisi: ").strip()
        
        result = predictor.predict_single(eeg_input)
        predictor.display_result(result)


def main():
    if len(sys.argv) > 1:
        # Komut satırından kullanım
        print("Komut satırı modu henüz desteklenmiyor")
        print("Lütfen scripti parametresiz çalıştırın")
    else:
        # İnteraktif mod
        interactive_mode()


if __name__ == "__main__":
    main()
