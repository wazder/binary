#!/usr/bin/env python3
"""
EEG Sınıflandırma Model Eğitim Scripti
8GB RAM için optimize edilmiş hafif ML modeli
"""

import pandas as pd
import numpy as np
import ast
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class EEGClassifier:
    """EEG verileri için optimize edilmiş sınıflandırıcı"""
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = None
        self.feature_dim = None
        
    def load_data(self, csv_path, max_samples=None):
        """
        CSV'den veri yükler ve işler
        max_samples: RAM'i korumak için maksimum örnek sayısı
        """
        print("📂 Veri yükleniyor...")
        
        # CSV'yi büyük chunk'larla oku - multiline strings için
        try:
            df = pd.read_csv(csv_path, header=None, on_bad_lines='skip', 
                           quoting=1, nrows=max_samples)  # quoting=1 = QUOTE_ALL
        except Exception as e:
            print(f"   ⚠️  İlk deneme başarısız, alternatif yöntem deneniyor...")
            df = pd.read_csv(csv_path, header=None, on_bad_lines='skip', nrows=max_samples)
        
        print(f"✅ {len(df)} örnek yüklendi\n")
        
        # Sütun sayısını kontrol et
        if df.shape[1] == 3:
            df.columns = ['eeg_data', 'label_str', 'label_array']
        elif df.shape[1] == 2:
            df.columns = ['eeg_data', 'label_array']
        else:
            print(f"   ⚠️  Beklenmeyen sütun sayısı: {df.shape[1]}")
            df.columns = ['eeg_data', 'label_array'] + [f'col_{i}' for i in range(df.shape[1]-2)]
        
        return df
    
    def preprocess_data(self, df):
        """EEG verilerini ve etiketleri işler"""
        print("🔄 Veri ön işleme...")
        
        # Önce benzersiz label_str'leri bul ve sınıflara map et
        unique_labels = df['label_str'].unique()
        label_to_class = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        
        print(f"   📋 {len(unique_labels)} benzersiz sınıf bulundu")
        
        X_list = []
        y_list = []
        errors = 0
        
        for idx, row in df.iterrows():
            try:
                # EEG verisini parse et
                eeg_data = row['eeg_data']
                
                # String formatından array'e çevir
                # Format: "[ 3  3  2  1  3  3  1  1  3  2 ...]"
                if isinstance(eeg_data, str):
                    # Baştaki/sondaki tırnakları ve parantezleri temizle
                    eeg_data = eeg_data.strip('"').strip()
                    if eeg_data.startswith('['):
                        eeg_data = eeg_data[1:]
                    if eeg_data.endswith(']'):
                        eeg_data = eeg_data[:-1]
                    
                    # Sayıları ayır ve array yap
                    eeg_values = [int(x) for x in eeg_data.split() if x.strip()]
                    eeg_array = np.array(eeg_values)
                else:
                    eeg_array = np.array(eeg_data).flatten()
                
                # Label'ı al - label_str'den direk sınıf ID'si
                label_str = row['label_str']
                label = label_to_class.get(label_str, -1)
                
                if label >= 0 and len(eeg_array) > 0:
                    X_list.append(eeg_array)
                    y_list.append(label)
                        
            except Exception as e:
                errors += 1
                if errors < 5:  # İlk birkaç hatayı göster
                    print(f"   ⚠️  Satır {idx} parse hatası: {str(e)[:80]}")
                continue
            
            if (idx + 1) % 2000 == 0:
                print(f"   {idx + 1} örnek işlendi ({len(X_list)} geçerli)...")
        
        if len(X_list) == 0:
            print("❌ Hata: Hiç geçerli örnek bulunamadı!")
            print(f"   Toplam {errors} parse hatası")
            raise ValueError("Geçerli veri bulunamadı")
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        print(f"✅ İşleme tamamlandı: {len(X)} geçerli örnek")
        print(f"   - Özellik boyutu: {X.shape[1]}")
        print(f"   - Sınıf sayısı: {len(np.unique(y))}")
        
        # Sınıf dağılımını göster
        from collections import Counter
        class_dist = Counter(y)
        print(f"\n   📊 Sınıf dağılımı:")
        for class_id in sorted(class_dist.keys()):
            print(f"      Sınıf {class_id}: {class_dist[class_id]} örnek")
        
        if errors > 0:
            print(f"\n   - Parse hataları: {errors}")
        
        print()
        
        self.feature_dim = X.shape[1]
        return X, y
    
    def train(self, X, y, test_size=0.2):
        """Model eğitimi"""
        print(f"🎯 Model eğitimi başlıyor ({self.model_type})...")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"   - Eğitim seti: {len(X_train)} örnek")
        print(f"   - Test seti: {len(X_test)} örnek\n")
        
        # Normalizasyon
        print("   📏 Veri normalizasyonu...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Model seçimi (8GB RAM için optimize)
        if self.model_type == 'random_forest':
            print("   🌲 Random Forest modeli...")
            self.model = RandomForestClassifier(
                n_estimators=50,  # Hafif model için az ağaç
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                n_jobs=-1,  # Tüm CPU core'ları kullan (M2 için önemli)
                random_state=42,
                verbose=0
            )
        else:  # logistic_regression
            print("   📊 Logistic Regression modeli...")
            self.model = LogisticRegression(
                max_iter=500,
                multi_class='multinomial',
                solver='lbfgs',
                n_jobs=-1,
                random_state=42,
                verbose=0
            )
        
        # Eğitim
        print("   ⏳ Eğitim devam ediyor...")
        self.model.fit(X_train_scaled, y_train)
        print("   ✅ Eğitim tamamlandı!\n")
        
        # Değerlendirme
        print("📊 Model Performansı:")
        print("="*60)
        
        # Train accuracy
        y_train_pred = self.model.predict(X_train_scaled)
        train_acc = accuracy_score(y_train, y_train_pred)
        print(f"   Eğitim Doğruluğu: {train_acc*100:.2f}%")
        
        # Test accuracy
        y_test_pred = self.model.predict(X_test_scaled)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"   Test Doğruluğu: {test_acc*100:.2f}%\n")
        
        # Detaylı rapor
        print("📋 Sınıf Bazlı Performans:")
        unique_classes = sorted(np.unique(y_test))
        target_names = [f'Sınıf {i}' for i in unique_classes]
        print(classification_report(y_test, y_test_pred, 
                                   target_names=target_names,
                                   labels=unique_classes))
        
        print("\n🔢 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_test_pred)
        print(cm)
        print()
        
        return {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'X_test': X_test_scaled,
            'y_test': y_test,
            'y_pred': y_test_pred
        }
    
    def save_model(self, filepath='eeg_model.pkl'):
        """Modeli kaydet"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_dim': self.feature_dim,
            'model_type': self.model_type
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"💾 Model kaydedildi: {filepath}")
    
    def load_model(self, filepath='eeg_model.pkl'):
        """Modeli yükle"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_dim = model_data['feature_dim']
        self.model_type = model_data['model_type']
        
        print(f"📥 Model yüklendi: {filepath}")
    
    def predict(self, X):
        """Tahmin yap"""
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        return predictions, probabilities


def main():
    print("=" * 70)
    print("  EEG Sınıflandırma Model Eğitimi")
    print("  Post-Stroke Patient Classification System")
    print("=" * 70)
    print()
    
    csv_path = "5 Essential Words For Post-Stroke Patient EEG Dataset.csv"
    
    # Kullanıcı seçimi
    print("🤖 Model Seçimi:")
    print("   1. Random Forest (Daha yüksek doğruluk, biraz daha yavaş)")
    print("   2. Logistic Regression (Çok hızlı, hafif)")
    print()
    
    model_choice = input("Model seçin (1/2) [varsayılan: 1]: ").strip() or "1"
    model_type = 'random_forest' if model_choice == '1' else 'logistic_regression'
    
    print()
    print("💾 Veri Miktarı:")
    print("   M2 Air 8GB için önerilen: 50000-100000 örnek")
    max_samples = input("Maksimum örnek sayısı [varsayılan: 70000]: ").strip()
    max_samples = int(max_samples) if max_samples else 70000
    
    print("\n" + "="*70 + "\n")
    
    # Model oluştur
    classifier = EEGClassifier(model_type=model_type)
    
    # Veri yükle
    df = classifier.load_data(csv_path, max_samples=max_samples)
    
    # Ön işleme
    X, y = classifier.preprocess_data(df)
    
    # Eğitim
    results = classifier.train(X, y)
    
    # Modeli kaydet
    model_filename = f'eeg_model_{model_type}.pkl'
    classifier.save_model(model_filename)
    
    print("\n" + "="*70)
    print("✨ Eğitim başarıyla tamamlandı!")
    print(f"📊 Test Doğruluğu: {results['test_accuracy']*100:.2f}%")
    print(f"💾 Model dosyası: {model_filename}")
    print("\n💡 Sonraki adım: predict.py ile tahmin yapın")
    print("="*70)


if __name__ == "__main__":
    main()
